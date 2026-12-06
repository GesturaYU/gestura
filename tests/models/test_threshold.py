import numpy as np
import pytest

from gestura.app.collection.session_files import CLASS_LABELS as RECORDED_LABELS
from gestura.models.threshold import CLASS_LABELS, ThresholdRecognizer, macro_f1, window_features

from synthetic import RATE_HZ, make_set, split_receivers


def fitted(rng, n_subcarriers=108):
    x_train, y_train = make_set(5, rng, n_subcarriers)
    x_val, y_val = make_set(15, rng, n_subcarriers)
    return ThresholdRecognizer(rate_hz=RATE_HZ).fit(x_train, y_train, x_val, y_val)


def test_labels_are_the_recorded_class_labels():
    assert set(CLASS_LABELS) == set(RECORDED_LABELS)


@pytest.mark.parametrize("n_subcarriers", [52, 108, 192])
def test_recognizes_the_four_synthetic_classes(n_subcarriers):
    rec = fitted(np.random.default_rng(1), n_subcarriers)
    x_test, y_test = make_set(20, np.random.default_rng(2), n_subcarriers)
    accuracy = np.mean(rec.predict(x_test) == y_test)
    assert accuracy >= 0.95


@pytest.mark.parametrize("rate_hz, window_s", [(25.0, 3.0), (100.0, 3.0), (50.0, 2.0), (50.0, 4.0)])
def test_sampling_rate_and_window_length_are_not_fixed(rate_hz, window_s):
    rng = np.random.default_rng(10)
    x_train, y_train = make_set(5, rng, rate_hz=rate_hz, window_s=window_s)
    x_val, y_val = make_set(15, rng, rate_hz=rate_hz, window_s=window_s)
    rec = ThresholdRecognizer(rate_hz=rate_hz).fit(x_train, y_train, x_val, y_val)
    x_test, y_test = make_set(20, np.random.default_rng(11), rate_hz=rate_hz, window_s=window_s)
    assert np.mean(rec.predict(x_test) == y_test) >= 0.95


@pytest.mark.parametrize("rate_hz", [25.0, 50.0, 100.0])
def test_frequency_threshold_is_reported_in_hertz(rate_hz):
    # Synthetic slow waves are at most 1.2 Hz and fast waves at least 2.8 Hz, so a
    # threshold in hertz lies between them at any sampling rate.
    rng = np.random.default_rng(15)
    x_train, y_train = make_set(5, rng, rate_hz=rate_hz)
    x_val, y_val = make_set(15, rng, rate_hz=rate_hz)
    rec = ThresholdRecognizer(rate_hz=rate_hz).fit(x_train, y_train, x_val, y_val)
    assert 1.2 < rec.thresholds_["dominant_hz"] < 2.8


def test_macro_f1_does_not_reward_predicting_the_majority_class():
    y_true = np.array(["no_gesture"] * 4 + ["push", "slow_wave", "fast_wave"])
    y_pred = np.array(["no_gesture"] * 7)
    # Accuracy would be 4/7; macro-F1 is F1(no_gesture) = 8/11 averaged with three zeros.
    assert macro_f1(y_true, y_pred) == pytest.approx(2 / 11)


def test_imbalanced_validation_like_the_trial_plan():
    # The trial plan records twice as many no-gesture trials as each gesture (10/10/10/20).
    counts = {"no_gesture": 30, "push": 15, "slow_wave": 15, "fast_wave": 15}
    rng = np.random.default_rng(12)
    x_train, y_train = make_set(5, rng)
    x_val, y_val = make_set(0, rng, counts=counts)
    rec = ThresholdRecognizer(rate_hz=RATE_HZ).fit(x_train, y_train, x_val, y_val)
    x_test, y_test = make_set(20, np.random.default_rng(13))
    predicted = rec.predict(x_test)
    for label in CLASS_LABELS:
        assert np.mean(predicted[y_test == label] == label) >= 0.9, label


def test_validation_without_every_class_is_an_error():
    counts = {"no_gesture": 10, "slow_wave": 10, "fast_wave": 10}  # no push windows
    rng = np.random.default_rng(14)
    x_train, y_train = make_set(5, rng)
    x_val, y_val = make_set(0, rng, counts=counts)
    with pytest.raises(ValueError, match="push"):
        ThresholdRecognizer(rate_hz=RATE_HZ).fit(x_train, y_train, x_val, y_val)


def test_thresholds_are_chosen_on_validation_windows_only():
    rng = np.random.default_rng(3)
    x_val, y_val = make_set(15, rng)
    x_train_a, y_train_a = make_set(5, rng)
    # A training set with shuffled labels: if fit learned anything from it, the result would change.
    x_train_b, y_train_b = make_set(5, rng)
    y_train_b = rng.permutation(y_train_b)

    a = ThresholdRecognizer(rate_hz=RATE_HZ).fit(x_train_a, y_train_a, x_val, y_val)
    b = ThresholdRecognizer(rate_hz=RATE_HZ).fit(x_train_b, y_train_b, x_val, y_val)

    assert a.thresholds_ == b.thresholds_


def test_a_gain_change_per_packet_does_not_change_the_prediction():
    rec = fitted(np.random.default_rng(4))
    x_test, _ = make_set(10, np.random.default_rng(5))
    # ESP32 AGC scales every subcarrier of a packet by the same factor.
    gain = np.random.default_rng(6).uniform(0.5, 2.0, (x_test.shape[0], x_test.shape[1], 1))

    np.testing.assert_array_equal(rec.predict(x_test * gain), rec.predict(x_test))


def test_predict_before_fit_is_an_error():
    x, _ = make_set(1, np.random.default_rng(7))
    with pytest.raises(RuntimeError, match="fit"):
        ThresholdRecognizer(rate_hz=RATE_HZ).predict(x)


def test_windows_must_be_three_dimensional():
    rng = np.random.default_rng(8)
    x, y = make_set(3, rng)
    with pytest.raises(ValueError):
        ThresholdRecognizer(rate_hz=RATE_HZ).fit(x, y, x[0], y[:1])


def test_unknown_class_label_is_an_error():
    rng = np.random.default_rng(9)
    x, y = make_set(3, rng)
    y = y.copy()
    y[0] = "double_push"
    with pytest.raises(ValueError):
        ThresholdRecognizer(rate_hz=RATE_HZ).fit(x, y, x, y)


def _fitted_and_test_windows():
    rec = fitted(np.random.default_rng(20))
    x, _ = make_set(2, np.random.default_rng(21))
    return rec, x


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_missing_or_infinite_values_give_a_clear_error(value):
    rec, x = _fitted_and_test_windows()
    x[0, 10, 5] = value
    with pytest.raises(ValueError, match="finite"):
        rec.predict(x)


def test_no_windows_gives_a_clear_error():
    rec, x = _fitted_and_test_windows()
    with pytest.raises(ValueError, match="no windows"):
        rec.predict(x[:0])


def test_a_window_too_short_for_the_frequency_band_gives_a_clear_error():
    # 0.1 s at 50 Hz has no frequency bin between 0.3 and 6 Hz.
    rec, x = _fitted_and_test_windows()
    with pytest.raises(ValueError, match="too short"):
        rec.predict(x[:, :5, :])


def test_a_window_with_one_subcarrier_gives_a_clear_error():
    rec, x = _fitted_and_test_windows()
    with pytest.raises(ValueError, match="subcarrier"):
        rec.predict(x[:, :, :1])


def test_a_packet_with_zero_amplitude_gives_a_clear_error():
    rec, x = _fitted_and_test_windows()
    x[0, 10, :] = 0.0
    with pytest.raises(ValueError, match="positive"):
        rec.predict(x)


def test_a_window_without_any_motion_is_no_gesture_not_a_crash():
    # A perfectly flat window has no fluctuation at all; it must still get a label.
    rec, x = _fitted_and_test_windows()
    flat = np.full((1, x.shape[1], x.shape[2]), 10.0)
    assert rec.predict(flat)[0] == "no_gesture"


def test_labels_given_as_a_list_are_accepted():
    rng = np.random.default_rng(22)
    x_train, y_train = make_set(5, rng)
    x_val, y_val = make_set(15, rng)
    rec = ThresholdRecognizer(rate_hz=RATE_HZ).fit(x_train, list(y_train), x_val, list(y_val))
    assert rec.thresholds_ is not None


@pytest.mark.parametrize("rate_hz", [0, "50", None])
def test_a_rate_that_is_not_a_positive_number_is_an_error(rate_hz):
    with pytest.raises(ValueError, match="rate"):
        ThresholdRecognizer(rate_hz=rate_hz)


def test_a_window_without_time_samples_gives_a_clear_error():
    rec, x = _fitted_and_test_windows()
    with pytest.raises(ValueError, match="too short"):
        rec.predict(x[:, :0, :])


def test_complex_csi_instead_of_amplitude_gives_a_clear_error():
    # Raw CSI is complex; passing it instead of amplitude must not silently drop a part.
    rec, x = _fitted_and_test_windows()
    with pytest.raises(ValueError, match="amplitude"):
        rec.predict(x.astype(complex))


@pytest.mark.parametrize("freq_hz, rate_hz, window_s", [(1.17, 50.0, 3.0), (2.83, 50.0, 3.0), (1.25, 100.0, 2.0)])
def test_dominant_frequency_is_measured_to_a_tenth_of_a_hertz(freq_hz, rate_hz, window_s):
    # A plain FFT has 1/window_s bins (0.33 Hz for 3 s); these frequencies lie between two bins.
    rng = np.random.default_rng(30)
    t = np.arange(int(rate_hz * window_s)) / rate_hz
    weights = rng.uniform(0.5, 1.5, 60)
    x = 10.0 + np.outer(2.0 * np.sin(2 * np.pi * freq_hz * t), weights) + rng.normal(0, 0.05, (t.size, 60))
    _, dominant, _ = window_features(x[None], rate_hz)
    assert abs(dominant[0] - freq_hz) <= 0.1


def test_values_too_large_to_average_give_a_clear_error():
    # Finite but so large that the packet mean overflows; must not silently look like a flat window.
    rec, x = _fitted_and_test_windows()
    x[0, 10, :] = 1e307
    with pytest.raises(ValueError, match="too large"):
        rec.predict(x)


# Shared windows (GES-87) are (windows, receivers, time, subcarriers); 3-D input is one receiver.

def test_one_receiver_in_four_dimensions_gives_the_same_prediction_as_three():
    rec = fitted(np.random.default_rng(40))
    x_test, _ = make_set(5, np.random.default_rng(41))
    np.testing.assert_array_equal(rec.predict(x_test[:, None]), rec.predict(x_test))


def test_recognizes_the_four_synthetic_classes_with_two_receivers():
    rng = np.random.default_rng(42)
    x_train, y_train = make_set(5, rng, 104)
    x_val, y_val = make_set(15, rng, 104)
    rec = ThresholdRecognizer(rate_hz=RATE_HZ).fit(split_receivers(x_train, 2), y_train,
                                                   split_receivers(x_val, 2), y_val)
    x_test, y_test = make_set(20, np.random.default_rng(43), 104)
    assert np.mean(rec.predict(split_receivers(x_test, 2)) == y_test) >= 0.95


def test_a_gain_change_on_one_receiver_does_not_change_the_prediction():
    # Each receiver has its own AGC, so its packets are scaled independently of the other's.
    rng = np.random.default_rng(44)
    x_train, y_train = make_set(5, rng, 104)
    x_val, y_val = make_set(15, rng, 104)
    rec = ThresholdRecognizer(rate_hz=RATE_HZ).fit(split_receivers(x_train, 2), y_train,
                                                   split_receivers(x_val, 2), y_val)
    x_test = split_receivers(make_set(10, np.random.default_rng(45), 104)[0], 2)
    changed = x_test.copy()
    changed[:, 1] *= np.random.default_rng(46).uniform(0.2, 5.0, (len(x_test), 150, 1))
    _, _, strength = window_features(x_test, RATE_HZ)
    _, _, strength_changed = window_features(changed, RATE_HZ)
    np.testing.assert_allclose(strength_changed, strength, rtol=1e-9)
    np.testing.assert_array_equal(rec.predict(changed), rec.predict(x_test))


def test_float32_windows_are_accepted():
    # GES-87 stores windows as float32.
    rec = fitted(np.random.default_rng(47))
    x_test, _ = make_set(5, np.random.default_rng(48))
    np.testing.assert_array_equal(rec.predict(x_test[:, None].astype(np.float32)),
                                  rec.predict(x_test))


def test_windows_with_five_dimensions_are_an_error():
    rec = fitted(np.random.default_rng(49))
    x_test, _ = make_set(1, np.random.default_rng(50))
    with pytest.raises(ValueError, match="shape"):
        rec.predict(x_test[:, None, None])
