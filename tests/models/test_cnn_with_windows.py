"""The CNN recognizer on the windows of the shared preprocessing step (GES-87).

Synthetic sessions (gestura.processing.synthetic) are run through load_windows and, for one
case, the Normalizer, and the recognizer is fitted with and without validation windows. A tiny
network trains for a few epochs on the CPU, so these tests check that the pieces fit together,
not how well the recognizer works; there is no accuracy bar.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

pytest.importorskip("torch", reason="torch not installed; install requirements-models.txt")

from gestura.models.cnn import CnnRecognizer  # noqa: E402
from gestura.models.threshold import CLASS_LABELS  # noqa: E402
from gestura.processing import Normalizer, WindowConfig, load_session, load_windows  # noqa: E402
from gestura.processing.synthetic import make_synthetic_session  # noqa: E402

COUNTS = {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 2}
START = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
TINY = {"channels": 8, "n_blocks": 2, "max_epochs": 3, "patience": 3, "device": "cpu"}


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

    rec = CnnRecognizer(rate_hz=cfg.rate_hz, seed=0, **TINY)  # its own per_packet_gain stays off
    if with_validation:
        rec.fit(train.X, train.class_label, val.X, val.class_label)
    else:
        rec.fit(train.X, train.class_label)  # Sprint 5: one training session, no validation
    assert rec.selected_on_ == ("validation" if with_validation else "training")
    assert (rec.n_receivers_, rec.n_time_samples_, rec.n_subcarriers_) == (1, cfg.n_steps, 52)

    predicted = rec.predict(test.X)
    assert predicted.shape == (len(test),)
    assert set(predicted) <= set(CLASS_LABELS)
    proba = rec.predict_proba(test.X)
    assert proba.shape == (len(test), len(CLASS_LABELS))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


def test_the_normalizer_does_not_change_the_prediction(split):
    # The Normalizer is a fixed a * x + b per receiver and subcarrier (a > 0), and the network
    # input is z-scored per window and channel, which removes it.
    cfg = WindowConfig()
    train, _, test = split(cfg, False)
    _, _, z_test = split(cfg, True)
    rec = CnnRecognizer(rate_hz=cfg.rate_hz, seed=0, **TINY).fit(train.X, train.class_label)
    np.testing.assert_allclose(rec.predict_proba(z_test.X), rec.predict_proba(test.X),
                               rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(rec.predict(z_test.X), rec.predict(test.X))


def test_its_own_gain_step_refuses_z_scored_windows(split):
    # Why the per-packet step lives in WindowConfig: after the Normalizer the windows are
    # z-scores, and dividing a packet by its mean needs a positive mean.
    train, _, _ = split(WindowConfig(), True)
    rec = CnnRecognizer(rate_hz=WindowConfig().rate_hz, per_packet_gain=True, **TINY)
    with pytest.raises(ValueError, match="positive"):
        rec.fit(train.X, train.class_label)
