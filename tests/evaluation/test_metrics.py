"""GES-90: classification metrics, on small hand-computed examples (synthetic labels only)."""
import numpy as np
import pytest

from gestura.evaluation.metrics import (check_labels, confusion, difference, per_class,
                                        seed_summary, spread, summed_confusion)

PUSH, SLOW, FAST, NO = "push", "slow_wave", "fast_wave", "no_gesture"


def test_perfect_prediction():
    y = [PUSH, SLOW, FAST, NO, NO]
    assert confusion(y, y).tolist() == [[1, 0, 0, 0],
                                        [0, 1, 0, 0],
                                        [0, 0, 1, 0],
                                        [0, 0, 0, 2]]
    result = per_class(y, y)
    assert result.precision == {PUSH: 1.0, SLOW: 1.0, FAST: 1.0, NO: 1.0}
    assert result.recall == {PUSH: 1.0, SLOW: 1.0, FAST: 1.0, NO: 1.0}
    assert result.f1 == {PUSH: 1.0, SLOW: 1.0, FAST: 1.0, NO: 1.0}
    assert result.macro_f1 == 1.0
    assert result.lowest_f1 == 1.0


def test_known_confusion_and_f1():
    # One push predicted as slow_wave, one fast_wave predicted as no_gesture.
    y_true = [PUSH, PUSH, SLOW, SLOW, FAST, FAST, NO, NO]
    y_pred = [PUSH, SLOW, SLOW, SLOW, FAST, NO, NO, NO]
    matrix = confusion(y_true, y_pred)
    assert matrix.dtype.kind == "i"
    assert matrix.tolist() == [[1, 1, 0, 0],
                               [0, 2, 0, 0],
                               [0, 0, 1, 1],
                               [0, 0, 0, 2]]
    result = per_class(y_true, y_pred)
    assert result.precision == pytest.approx({PUSH: 1.0, SLOW: 2 / 3, FAST: 1.0, NO: 2 / 3})
    assert result.recall == pytest.approx({PUSH: 0.5, SLOW: 1.0, FAST: 0.5, NO: 1.0})
    # F1 = 2PR / (P + R): push and fast_wave 2/3, slow_wave and no_gesture 0.8.
    assert result.f1 == pytest.approx({PUSH: 2 / 3, SLOW: 0.8, FAST: 2 / 3, NO: 0.8})
    assert result.macro_f1 == pytest.approx(11 / 15)          # (2/3 + 0.8 + 2/3 + 0.8) / 4
    assert result.lowest_f1 == pytest.approx(2 / 3)
    assert result.lowest_class == PUSH                         # first of the tie in class order


def test_class_that_never_occurs_counts_as_zero():
    # fast_wave is neither true nor predicted.
    y_true = [PUSH, PUSH, SLOW, NO]
    y_pred = [PUSH, SLOW, SLOW, NO]
    assert confusion(y_true, y_pred).tolist() == [[1, 1, 0, 0],
                                                  [0, 1, 0, 0],
                                                  [0, 0, 0, 0],
                                                  [0, 0, 0, 1]]
    result = per_class(y_true, y_pred)
    assert result.precision[FAST] == 0.0
    assert result.recall[FAST] == 0.0
    assert result.f1 == pytest.approx({PUSH: 2 / 3, SLOW: 2 / 3, FAST: 0.0, NO: 1.0})
    assert result.macro_f1 == pytest.approx(7 / 12)           # (2/3 + 2/3 + 0 + 1) / 4
    assert result.lowest_f1 == 0.0
    assert result.lowest_class == FAST


def test_unknown_labels_raise():
    with pytest.raises(ValueError, match="unknown labels.*wave"):
        confusion([PUSH, "wave"], [PUSH, PUSH])
    with pytest.raises(ValueError, match="unknown labels"):
        per_class([PUSH, SLOW], [PUSH, "Push"])


def test_different_lengths_raise():
    with pytest.raises(ValueError, match="3 labels.*2"):
        confusion([PUSH, SLOW, NO], [PUSH, SLOW])
    with pytest.raises(ValueError, match="1 labels.*2"):
        per_class([PUSH], [PUSH, SLOW])


def test_no_labels_raise():
    with pytest.raises(ValueError, match="no labels"):
        check_labels([], [])


def test_one_seed_has_no_sd():
    result = seed_summary([0.62])
    assert result.mean == 0.62
    assert result.sd is None
    assert result.n == 1


def test_five_seeds_mean_and_sample_sd():
    result = seed_summary([0.5, 0.6, 0.7, 0.8, 0.9])
    assert result.mean == pytest.approx(0.7)
    # Squared deviations 0.04 + 0.01 + 0 + 0.01 + 0.04 = 0.1; / (5 - 1) = 0.025.
    assert result.sd == pytest.approx(0.1581139, abs=1e-7)
    assert result.n == 5


def test_no_seeds_raise():
    with pytest.raises(ValueError):
        seed_summary([])


def test_summed_confusion():
    a = np.array([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1], [0, 0, 0, 2]])
    b = np.array([[0, 1, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 0, 0, 1]])
    assert summed_confusion([a, b]).tolist() == [[1, 1, 0, 0],
                                                 [0, 4, 0, 0],
                                                 [0, 0, 3, 1],
                                                 [1, 0, 0, 3]]
    with pytest.raises(ValueError, match="shape"):
        summed_confusion([np.zeros((3, 3), dtype=int)])
    with pytest.raises(ValueError):
        summed_confusion([])


def test_difference_from_reference():
    assert difference(0.75, 0.5) == pytest.approx(0.25)
    assert difference(0.4, 0.5) == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        difference(float("nan"), 0.5)


def test_spread_with_two_sessions():
    result = spread({"S2": 0.55, "S1": 0.80})
    assert result.lowest == 0.55
    assert result.lowest_session == "S2"
    assert result.highest == 0.80
    assert result.highest_session == "S1"
    assert result.spread == pytest.approx(0.25)


def test_spread_of_no_sessions_raises():
    with pytest.raises(ValueError):
        spread({})
