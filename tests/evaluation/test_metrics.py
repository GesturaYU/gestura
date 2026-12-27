"""GES-90, GES-105: classification metrics, on small hand-computed examples (synthetic labels only)."""
import numpy as np
import pytest

from gestura.evaluation.metrics import (N_RESAMPLES, ONE_SESSION, check_labels, confusion,
                                        difference, per_class, per_class_from_confusion,
                                        percentile_interval, pooled_difference, pooled_scores,
                                        resampled_macro_f1, seed_summary, session_resamples,
                                        spread, summed_confusion)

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


# -- pooled test predictions of all folds (GES-105) -----------------------------------------
# Two test sessions: the example of test_known_confusion_and_f1, cut in half.
FIRST = confusion([PUSH, PUSH, SLOW, SLOW], [PUSH, SLOW, SLOW, SLOW])
SECOND = confusion([FAST, FAST, NO, NO], [FAST, NO, NO, NO])
ALL_NO = [confusion([PUSH, PUSH, SLOW, SLOW], [NO] * 4), confusion([FAST, FAST, NO, NO], [NO] * 4)]


def random_sessions(n_seeds, n_sessions, seed=1):
    """Random confusion matrices with 5 windows per class in every session."""
    rng = np.random.default_rng(seed)
    p = np.full((4, 4), 0.15) + 0.4 * np.eye(4)
    return np.array([[[rng.multinomial(5, row) for row in p] for _ in range(n_sessions)]
                     for _ in range(n_seeds)])


def test_scores_from_a_confusion_matrix_equal_those_from_the_labels():
    for y_true, y_pred in (([PUSH, PUSH, SLOW, SLOW, FAST, FAST, NO, NO],
                            [PUSH, SLOW, SLOW, SLOW, FAST, NO, NO, NO]),
                           ([PUSH, PUSH, SLOW, NO], [PUSH, SLOW, SLOW, NO])):  # no fast_wave
        a, b = per_class_from_confusion(confusion(y_true, y_pred)), per_class(y_true, y_pred)
        for field in ("precision", "recall", "f1", "macro_f1", "lowest_f1"):
            assert getattr(a, field) == pytest.approx(getattr(b, field))
        assert a.lowest_class == b.lowest_class


def test_pooled_scores_by_hand():
    result = pooled_scores([[FIRST, SECOND]])
    # Pooled F1: push and fast_wave 2/3, slow_wave and no_gesture 0.8. Not the mean of the
    # macro-F1 of the two sessions, which is 11/30.
    assert result.macro_f1.mean == pytest.approx(11 / 15)
    assert result.per_class.f1 == pytest.approx({PUSH: 2 / 3, SLOW: 0.8, FAST: 2 / 3, NO: 0.8})
    assert result.per_class.precision == pytest.approx({PUSH: 1, SLOW: 2 / 3, FAST: 1, NO: 2 / 3})
    assert result.per_class.lowest_f1 == pytest.approx(2 / 3)
    assert result.confusion == ((1, 1, 0, 0), (0, 2, 0, 0), (0, 0, 1, 1), (0, 0, 0, 2))
    assert result.n_sessions == 2
    # A resample holds both sessions (11/15) or one of them twice (11/30, half of the time).
    assert result.interval.available
    assert (result.interval.low, result.interval.high) == pytest.approx((11 / 30, 11 / 15))


def test_pooled_value_of_several_seeds_is_the_mean_of_the_pooled_seeds():
    result = pooled_scores([[FIRST, SECOND], ALL_NO])
    # Seed 1: 11/15. Seed 2: no_gesture precision 2/8, recall 1, F1 0.4; macro-F1 0.1.
    assert [s.macro_f1 for s in result.seeds] == pytest.approx([11 / 15, 0.1])
    assert result.macro_f1.mean == pytest.approx((11 / 15 + 0.1) / 2)
    assert result.macro_f1.n == 2
    assert result.per_class.f1 == pytest.approx({PUSH: 1 / 3, SLOW: 0.4, FAST: 1 / 3, NO: 0.6})
    assert result.per_class.macro_f1 == pytest.approx(result.macro_f1.mean)
    assert result.confusion == ((1, 1, 0, 2), (0, 2, 0, 2), (0, 0, 1, 3), (0, 0, 0, 4))
    # In a resample too: the first session twice gives 11/30 and 0 (no true no_gesture).
    assert resampled_macro_f1([[FIRST, SECOND], ALL_NO], np.array([[2, 0]])) == pytest.approx(
        [11 / 60])


def test_bootstrap_is_reproducible_and_its_interval_contains_the_pooled_value():
    matrices = random_sessions(n_seeds=5, n_sessions=11)
    first, again = pooled_scores(matrices), pooled_scores(matrices)
    assert first == again
    assert first.interval.low < first.macro_f1.mean < first.interval.high
    resamples = session_resamples(11)
    assert resamples.shape == (N_RESAMPLES, 11) == (2000, 11)
    assert (resamples.sum(axis=1) == 11).all()  # complete sessions, as many as there are
    assert np.array_equal(resamples, session_resamples(11))
    assert not np.array_equal(resamples, session_resamples(11, seed=1))


def test_one_test_session_has_no_interval():
    result = pooled_scores([[FIRST]])
    assert result.macro_f1.mean == pytest.approx(11 / 30)
    assert not result.interval.available
    assert (result.interval.low, result.interval.high) == (None, None)
    assert result.interval.reason == ONE_SESSION and "one test session" in ONE_SESSION
    paired = pooled_difference([[FIRST]], [[FIRST]])
    assert paired.value == 0.0 and paired.interval == result.interval


def test_paired_difference_uses_the_same_resamples_for_both():
    model, reference = random_sessions(5, 11), random_sessions(1, 11, seed=2)
    result = pooled_difference(model, reference)
    assert result.value == pytest.approx(
        pooled_scores(model).macro_f1.mean - pooled_scores(reference).macro_f1.mean)
    resamples = session_resamples(11)
    by_hand = resampled_macro_f1(model, resamples) - resampled_macro_f1(reference, resamples)
    assert result.interval == percentile_interval(by_hand)
    # Against itself every resample gives 0; separate resamples would give a wide interval.
    same = pooled_difference(reference, reference)
    assert (same.value, same.interval.low, same.interval.high) == (0.0, 0.0, 0.0)


def test_paired_difference_by_hand():
    result = pooled_difference([[FIRST, SECOND]], [ALL_NO])
    assert result.value == pytest.approx(11 / 15 - 0.1)
    # First session twice: 11/30 - 0. Second twice: 11/30 - (no_gesture F1 2/3) / 4 = 0.2.
    assert (result.interval.low, result.interval.high) == pytest.approx((0.2, 11 / 15 - 0.1))


def test_pooled_functions_refuse_other_shapes_and_other_test_sessions():
    with pytest.raises(ValueError, match="shape"):
        pooled_scores([FIRST])
    with pytest.raises(ValueError, match="same test sessions"):
        pooled_difference([[FIRST, SECOND]], [[SECOND, FIRST]])
