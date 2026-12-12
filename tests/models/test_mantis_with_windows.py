"""The Mantis recognizer on the windows of the shared preprocessing step (GES-87).

Synthetic sessions (gestura.processing.synthetic) are run through load_windows and, for one
case, the Normalizer, and the recognizer is fitted with and without validation windows. The
encoder has random weights (no download), two channels and runs on the CPU, so these tests
check that the pieces fit together, not how well the recognizer works; there is no accuracy
bar. Without validation the frozen mode uses the fixed C = 10 planned for Sprint 5.

Unlike the CNN, Mantis only centres each channel in time, so the Normalizer's per-channel
scale changes its input; predictions on relative and on z-scored windows are not compared.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

pytest.importorskip("torch", reason="torch not installed; install requirements-models.txt")
pytest.importorskip("mantis", reason="mantis-tsfm not installed; install requirements-models.txt")

from gestura.models.mantis import MantisRecognizer  # noqa: E402
from gestura.models.threshold import CLASS_LABELS  # noqa: E402
from gestura.processing import Normalizer, WindowConfig, load_session, load_windows  # noqa: E402
from gestura.processing.synthetic import make_synthetic_session  # noqa: E402

COUNTS = {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 2}
START = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
TINY = {"mode": "frozen", "n_channels": 2, "batch_size": 8, "num_threads": 4, "device": "cpu"}
SPRINT5_C = 10.0


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No test may reach the Hugging Face hub."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    """Three sessions (train, validation, test); each needs its own start time."""
    root = tmp_path_factory.mktemp("ds")
    folders = [make_synthetic_session(root, counts=COUNTS, seed=40 + k, gain_jitter=0.03,
                                      start_utc=START + timedelta(days=k))
               for k in range(3)]
    return folders, [load_session(f).session_id for f in folders]


@pytest.fixture(scope="module")
def split(sessions):
    """(train, validation, test) windows per setting, loaded once for the module."""
    cache = {}

    def get(cfg, normalize):
        if (cfg, normalize) not in cache:
            cache[cfg, normalize] = _split(sessions, cfg, normalize)
        return cache[cfg, normalize]
    return get


def _split(sessions, cfg, normalize):
    folders, ids = sessions
    windows = load_windows(folders, cfg)
    parts = [windows.of_sessions([i]) for i in ids]
    if normalize:
        norm = Normalizer.fit(windows, [ids[0]])  # statistics from the training session only
        parts = [norm.transform(p) for p in parts]
    return parts


SETTINGS = {
    "relative": (WindowConfig(), False),
    "relative, per-packet gain": (WindowConfig(per_packet_gain=True), False),
    "z-scored": (WindowConfig(), True),
}


@pytest.mark.parametrize("with_validation", [True, False], ids=["validation", "no-validation"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_fits_and_predicts_on_the_shared_windows(split, setting, with_validation):
    cfg, normalize = SETTINGS[setting]
    train, val, test = split(cfg, normalize)
    assert train.X.shape[1:] == (1, cfg.n_steps, 52) and len(test) == 8
    if normalize:
        assert train.X.min() < 0  # z-scores: the recognizer must not need positive values

    if with_validation:  # C chosen from the grid on the validation windows
        rec = MantisRecognizer(rate_hz=cfg.rate_hz, seed=0, **TINY)
        rec.fit(train.X, train.class_label, val.X, val.class_label)
    else:  # Sprint 5: one training session, no validation, a fixed C
        rec = MantisRecognizer(rate_hz=cfg.rate_hz, seed=0, C=SPRINT5_C, **TINY)
        rec.fit(train.X, train.class_label)
        assert rec.c_ == SPRINT5_C
    assert rec.settings["per_packet_gain"] is False  # its own gain step stays off
    assert rec.selected_on_ == ("validation" if with_validation else "training")
    assert (rec.n_receivers_, rec.n_time_samples_, rec.n_subcarriers_) == (1, cfg.n_steps, 52)

    predicted = rec.predict(test.X)
    assert predicted.shape == (len(test),)
    assert set(predicted) <= set(CLASS_LABELS)
    proba = rec.predict_proba(test.X)
    assert proba.shape == (len(test), len(CLASS_LABELS))
    assert np.all(np.isfinite(proba))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


def test_its_own_gain_step_refuses_z_scored_windows(split):
    # Why the per-packet step lives in WindowConfig: after the Normalizer the windows are
    # z-scores, and dividing a packet by its mean needs a positive mean.
    train, _, _ = split(WindowConfig(), True)
    rec = MantisRecognizer(rate_hz=WindowConfig().rate_hz, per_packet_gain=True, C=SPRINT5_C,
                           **TINY)
    with pytest.raises(ValueError, match="positive"):
        rec.fit(train.X, train.class_label)
