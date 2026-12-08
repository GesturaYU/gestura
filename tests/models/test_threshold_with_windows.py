"""The threshold recognizer on the windows of the shared preprocessing step (GES-87).

Synthetic sessions (gestura.processing.synthetic) are run through load_windows and, for one
case, the Normalizer, and the recognizer is fitted with and without validation windows. The
synthetic classes are far easier to tell apart than real gestures, so these tests check that
the pieces fit together, not how well the recognizer works.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from gestura.models.threshold import CLASS_LABELS, ThresholdRecognizer
from gestura.processing import Normalizer, WindowConfig, load_session, load_windows
from gestura.processing.synthetic import make_synthetic_session

COUNTS = {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 2}
START = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)

# A loose bar, only to catch a broken pipeline (labels not matching their windows, a feature
# on the wrong axis): chance is 0.25. On these synthetic sessions the test accuracy was at
# least 11/12 in every one of 8 seeds and all eight settings tested here; real sessions will
# be lower, and this number says nothing about them.
SANITY_ACCURACY = 0.5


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
    "per-packet gain, z-scored": (WindowConfig(per_packet_gain=True), True),
}


@pytest.mark.parametrize("with_validation", [True, False], ids=["validation", "no-validation"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_fits_and_predicts_on_the_shared_windows(split, setting, with_validation):
    cfg, normalize = SETTINGS[setting]
    train, val, test = split(cfg, normalize)
    assert train.X.shape[1:] == (1, cfg.n_steps, 52) and len(test) == 8
    if normalize:
        assert train.X.min() < 0  # z-scores: the recognizer must not need positive values

    rec = ThresholdRecognizer(rate_hz=cfg.rate_hz)  # its own per_packet_gain stays off
    if with_validation:
        rec.fit(train.X, train.class_label, val.X, val.class_label)
    else:
        rec.fit(train.X, train.class_label)  # Sprint 5: one training session, no validation
    assert rec.selected_on_ == ("validation" if with_validation else "training")

    predicted = rec.predict(test.X)
    assert predicted.shape == (len(test),)
    assert set(predicted) <= set(CLASS_LABELS)
    assert np.mean(predicted == test.class_label) >= SANITY_ACCURACY


def test_its_own_gain_step_refuses_z_scored_windows(split):
    # Why the per-packet step lives in WindowConfig: after the Normalizer the windows are
    # z-scores, and dividing a packet by its mean needs a positive mean.
    train, _, _ = split(WindowConfig(), True)
    rec = ThresholdRecognizer(rate_hz=WindowConfig().rate_hz, per_packet_gain=True)
    with pytest.raises(ValueError, match="positive"):
        rec.fit(train.X, train.class_label)
