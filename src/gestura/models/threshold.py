"""Threshold reference recognizer (GES-88).

Classifies each window as push, slow wave, fast wave or no gesture using only
thresholds on CSI fluctuation, so that the trained models can be compared with a
simple reference (NFR-03). Thresholds are chosen on validation windows when there are
any, otherwise on the training windows (see ThresholdRecognizer.fit).

Input: windows of CSI amplitude, shape (windows, receivers, time, subcarriers) as made by
the shared window step (GES-87), or (windows, time, subcarriers) for one receiver, sampled
at a fixed rate. The number of receivers and subcarriers, the rate and the window length
are not fixed.

Rule, applied in this order:
  1. many zero crossings of the main fluctuation      -> no_gesture (only noise)
  2. dominant fluctuation frequency above a threshold -> fast_wave
  3. strong fluctuation                               -> slow_wave, otherwise push

Features, computed per window without learned statistics:
  - optionally (per_packet_gain=True), each packet of each receiver is divided by its mean
    amplitude over that receiver's subcarriers, which removes the gain that each receiver
    applies to a whole packet (every ESP32 has its own AGC). This is off by default because
    the shared WindowConfig (GES-87) owns this step; doing it here as well would apply it
    twice, and it would fail on windows that its Normalizer has z-scored (negative values);
  - the subcarriers of all receivers are then taken together: the main fluctuation is
    the first principal component over them;
  - zero-crossing rate and dominant frequency are taken from that component, and the
    fluctuation strength is the mean over subcarriers of the standard deviation in time.
"""
import numpy as np

# Same labels as the recording flow (app.collection.session_files); models must not
# import from app, so they are repeated here and a test keeps the two in step.
CLASS_LABELS = ("push", "slow_wave", "fast_wave", "no_gesture")

FREQ_BAND_HZ = (0.3, 6.0)  # waves are about 1 Hz (slow) and 3 Hz (fast)
FREQ_STEP_HZ = 0.05  # grid on which the dominant frequency is read
REFINE_ROUNDS = 3
# Below this the window has no fluctuation. It is in input units: ratios near 1 with the gain
# step, raw amplitude or z-scores without it; all are far above it. A constant window gives
# exactly zero, as the time mean of equal values is exact.
FLAT_STRENGTH = 1e-9


def _check_windows(x):
    """Windows as float, shape (windows, receivers, time, subcarriers); 3-D is one receiver."""
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise ValueError("windows must hold CSI amplitude (real values), not complex CSI")
    x = x.astype(float)
    if x.ndim == 3:
        x = x[:, None]
    if x.ndim != 4:
        raise ValueError("windows must have shape (windows, receivers, time, subcarriers) or "
                         f"(windows, time, subcarriers), got {x.shape}")
    if x.shape[0] == 0:
        raise ValueError("no windows given")
    if x.shape[1] == 0:
        raise ValueError("windows have no receivers")
    if x.shape[3] < 2:
        raise ValueError(f"at least 2 subcarriers are needed, got {x.shape[3]}")
    if not np.all(np.isfinite(x)):
        raise ValueError("windows must be finite (no NaN or infinite values)")
    return x


def check_rate(rate_hz):
    """Sampling rate as a float; a clear error for anything but a positive finite number."""
    number = (int, float, np.integer, np.floating)
    if (isinstance(rate_hz, bool) or not isinstance(rate_hz, number)
            or not np.isfinite(rate_hz) or rate_hz <= 0):
        raise ValueError(f"rate_hz must be a positive number, got {rate_hz!r}")
    return float(rate_hz)


def check_gain_flag(per_packet_gain):
    """The per-packet gain switch must be a plain bool, so that 0, 1 or "no" are not guessed."""
    if not isinstance(per_packet_gain, bool):
        raise ValueError(f"per_packet_gain must be True or False, got {per_packet_gain!r}")
    return per_packet_gain


def packet_gain(x):
    """Mean amplitude of every packet of every receiver over its subcarriers.

    x has shape (windows, receivers, time, subcarriers); the result (windows, receivers,
    time, 1). Each receiver has its own AGC, so the gain is taken per receiver.
    """
    with np.errstate(over="ignore"):
        gain = x.mean(axis=3, keepdims=True)
    if not np.all(np.isfinite(gain)):
        raise ValueError("amplitude values are too large to average")
    if np.any(gain <= 0):
        raise ValueError("the mean amplitude of every packet must be positive")
    return gain


def _check_labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,):
        raise ValueError(f"expected {n} labels, got shape {y.shape}")
    unknown = sorted(set(y.tolist()) - set(CLASS_LABELS))
    if unknown:
        raise ValueError(f"unknown class labels: {unknown}")
    return y


def window_features(x, rate_hz, per_packet_gain=False):
    """Return zero-crossing rate (1/s), dominant frequency (Hz) and fluctuation strength.

    With per_packet_gain=True every packet is first divided by its mean over the subcarriers
    (positive amplitude needed); otherwise the values are used as given and may be negative.
    """
    check_gain_flag(per_packet_gain)
    x = _check_windows(x)
    n, n_receivers, length, n_subcarriers = x.shape
    freqs = np.fft.rfftfreq(length, d=1.0 / rate_hz) if length > 0 else np.empty(0)
    band = (freqs >= FREQ_BAND_HZ[0]) & (freqs <= FREQ_BAND_HZ[1])
    if not np.any(band):
        raise ValueError(f"window of {length / rate_hz:.2f} s is too short for the "
                         f"{FREQ_BAND_HZ[0]}-{FREQ_BAND_HZ[1]} Hz band")

    if per_packet_gain:
        x = x / packet_gain(x)  # gain removed per receiver
    # All subcarriers of all receivers side by side.
    z = x.transpose(0, 2, 1, 3).reshape(n, length, n_receivers * n_subcarriers)
    # Without the gain step the values are not bounded near 1, so the time mean and the
    # variance can overflow; that is an error, not an infinite (or NaN) strength.
    with np.errstate(over="ignore", invalid="ignore"):
        z = z - z.mean(axis=1, keepdims=True)
        strength = z.std(axis=1).mean(axis=1)
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(strength))):
        raise ValueError("amplitude values are too large to take their variance over time")

    # Zero crossings and frequency do not depend on scale. Each window is scaled to a largest
    # value of 1 before reading them, so that the spectrum power cannot overflow.
    peak = np.abs(z).max(axis=(1, 2))
    z = z / np.where(peak > 0, peak, 1.0)[:, None, None]
    pc1 = np.empty((n, length))
    for i in range(n):
        u, s, _ = np.linalg.svd(z[i], full_matrices=False)
        pc1[i] = u[:, 0] * s[0]

    duration_s = length / rate_hz
    crossings = np.count_nonzero(np.diff(np.signbit(pc1), axis=1), axis=1)
    zcr = crossings / duration_s

    # A plain FFT has 1/window bins (0.33 Hz for 3 s), too coarse between slow (~1 Hz) and fast
    # (~3 Hz) waves. A Hann window and zero padding read the peak on a FREQ_STEP_HZ grid.
    n_fft = int(2 ** np.ceil(np.log2(max(length, rate_hz / FREQ_STEP_HZ))))
    fine = np.fft.rfftfreq(n_fft, d=1.0 / rate_hz)
    fine_band = (fine >= FREQ_BAND_HZ[0]) & (fine <= FREQ_BAND_HZ[1])
    power = np.abs(np.fft.rfft(pc1 * np.hanning(length), n=n_fft, axis=1)) ** 2
    dominant = fine[fine_band][np.argmax(power[:, fine_band], axis=1)]
    return zcr, dominant, strength


def _apply(zcr, dominant, strength, t_zcr, t_dom, t_strength):
    out = np.where(strength > t_strength, "slow_wave", "push").astype(object)
    out[dominant > t_dom] = "fast_wave"
    out[zcr > t_zcr] = "no_gesture"
    # A window without any fluctuation has no zero crossings at all; it is still no motion.
    out[strength <= FLAT_STRENGTH] = "no_gesture"
    return out


def macro_f1(y_true, y_pred):
    scores = []
    for label in CLASS_LABELS:
        tp = np.sum((y_pred == label) & (y_true == label))
        fp = np.sum((y_pred == label) & (y_true != label))
        fn = np.sum((y_pred != label) & (y_true == label))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def _candidates(values):
    v = np.unique(values)
    return (v[:-1] + v[1:]) / 2 if v.size > 1 else v


def _best_split(values, positive):
    """Threshold on `values` (positive class above it) with the best balanced accuracy."""
    best_t, best_score = None, -1.0
    for t in _candidates(values):
        above = values > t
        score = (np.mean(above[positive]) + np.mean(~above[~positive])) / 2
        if score > best_score:
            best_t, best_score = t, score
    return float(best_t)


class ThresholdRecognizer:
    def __init__(self, rate_hz, *, per_packet_gain=False):
        self.rate_hz = check_rate(rate_hz)
        self.per_packet_gain = check_gain_flag(per_packet_gain)
        self.thresholds_ = None
        self.selected_on_ = None
        self.val_macro_f1_ = None
        self.fit_macro_f1_ = None

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        """Choose the three thresholds, on the validation windows if given, else on training.

        With validation windows (x_val and y_val), the thresholds are chosen on them and the
        training windows are only checked, so that every recognizer has the same call.

        Without validation windows (both None), the thresholds are chosen on the training
        windows with the same procedure. This is the Sprint 5 case: each evaluation fold
        trains on one session and tests on the other, and the split protocol does not allow
        a session to be divided, so there is no validation data. Choosing the thresholds on
        the training windows is part of fitting, like learning weights; it is not model
        selection, because the rule and its settings are fixed in advance, and it uses no
        test windows. Giving only one of x_val and y_val is an error.

        The windows that chose the thresholds must hold all four classes.

        After fitting:
          selected_on_   "validation" or "training": which windows chose the thresholds;
          fit_macro_f1_  macro-F1 on those windows (an optimistic number, not a test result);
          val_macro_f1_  the same number with validation windows, None without them.
        """
        if (x_val is None) != (y_val is None):
            raise ValueError("give both x_val and y_val, or neither of them")
        x_train = _check_windows(x_train)
        y_train = _check_labels(y_train, x_train.shape[0])
        if x_val is None:
            selected_on, x_sel, y_sel = "training", x_train, y_train
        else:
            x_val = _check_windows(x_val)
            y_val = _check_labels(y_val, x_val.shape[0])
            selected_on, x_sel, y_sel = "validation", x_val, y_val
        missing = [label for label in CLASS_LABELS if label not in set(y_sel.tolist())]
        if missing:
            raise ValueError(f"{selected_on} windows have no examples of: {missing}")

        zcr, dominant, strength = window_features(x_sel, self.rate_hz, self.per_packet_gain)

        # Start each threshold on its own decision, then refine all three for macro-F1.
        gesture = y_sel != "no_gesture"
        waves = np.isin(y_sel, ("push", "slow_wave", "fast_wave"))
        push_or_slow = np.isin(y_sel, ("push", "slow_wave"))
        t = [
            _best_split(zcr, ~gesture),
            _best_split(dominant[waves], y_sel[waves] == "fast_wave"),
            _best_split(strength[push_or_slow], y_sel[push_or_slow] == "slow_wave"),
        ]
        features = (zcr, dominant, strength)
        best = macro_f1(y_sel, _apply(*features, *t))
        for _ in range(REFINE_ROUNDS):
            improved = False
            for k in range(3):
                for c in _candidates(features[k]):
                    trial = list(t)
                    trial[k] = float(c)
                    score = macro_f1(y_sel, _apply(*features, *trial))
                    if score > best:
                        best, t, improved = score, trial, True
            if not improved:
                break

        self.thresholds_ = {"zero_crossing_hz": t[0], "dominant_hz": t[1], "strength": t[2]}
        self.selected_on_ = selected_on
        self.fit_macro_f1_ = best
        self.val_macro_f1_ = best if selected_on == "validation" else None
        return self

    def predict(self, x):
        """Return one class label per window."""
        if self.thresholds_ is None:
            raise RuntimeError("call fit before predict")
        zcr, dominant, strength = window_features(x, self.rate_hz, self.per_packet_gain)
        th = self.thresholds_
        return _apply(zcr, dominant, strength,
                      th["zero_crossing_hz"], th["dominant_hz"], th["strength"]).astype(str)
