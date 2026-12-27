"""Classification metrics for comparing the recognizers (GES-90, GES-105).

Implements the metric definition of docs/evaluation-splits-v1.md, Section 6: the confusion
matrix, per-class precision, recall and F1, macro-averaged F1 over the four classes (NFR-01),
the lowest per-class F1 (NFR-02) and the difference in macro-F1 from the threshold reference on
the same test sessions (NFR-03). For a whole comparison these come from the pooled test
predictions of all folds, with 95 % confidence intervals that resample complete test sessions
(Section 9, question 5; FR-32). It also summarizes the CNN seeds and the spread of the result
over test sessions.

The unit is one window per trial (the GES-87 default), so every label is the class of one
trial. Classes are always in the order of CLASS_LABELS. This module is independent of the model
code: it takes true and predicted labels, whatever recognizer produced them.

The pooled functions take the confusion matrix of every seed and test session, because the sum of
these matrices holds the same counts as the pooled predictions. The values are not compared with
the targets here; gestura.evaluation.report does that.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from gestura.app.collection.session_files import CLASS_LABELS

N_CLASSES = len(CLASS_LABELS)
# The 95 % interval: percentiles over resamples of complete test sessions, with a fixed seed.
N_RESAMPLES = 2000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95
ONE_SESSION = ("one test session: complete test sessions cannot be resampled, so there is no "
               "confidence interval")


@dataclass(frozen=True)
class PerClass:
    """Per-class precision, recall and F1, keyed by class label in CLASS_LABELS order.

    `macro_f1` is the unweighted mean of the F1 of all four classes (protocol Section 6,
    NFR-01). A class with no true and no predicted window has F1 0 and still counts in the
    mean. `lowest_f1` is the lowest per-class F1 and `lowest_class` its class (the first in
    CLASS_LABELS order on a tie); it is reported, not claimed as NFR-02.
    """
    precision: dict[str, float]
    recall: dict[str, float]
    f1: dict[str, float]
    macro_f1: float
    lowest_f1: float
    lowest_class: str


@dataclass(frozen=True)
class SeedSummary:
    """Mean and sample standard deviation (ddof=1) of a score over the CNN seeds.

    `sd` is None for a single seed.
    """
    mean: float
    sd: float | None
    n: int


@dataclass(frozen=True)
class Spread:
    """Lowest and highest macro-F1 over test sessions, and the spread between them.

    `spread` is highest minus lowest. On a tie, the session id that sorts first is named.
    """
    lowest: float
    lowest_session: str
    highest: float
    highest_session: str
    spread: float


@dataclass(frozen=True)
class Interval:
    """A confidence interval, or why there is none: `low` and `high` are None and `reason` says
    why when it is not available."""
    low: float | None
    high: float | None
    reason: str | None = None

    @property
    def available(self) -> bool:
        return self.reason is None


@dataclass(frozen=True)
class PooledScores:
    """The scores of one recognizer from the pooled test predictions of all folds.

    `seeds` holds the PerClass scores of the pooled predictions of each seed and `macro_f1`
    their macro-F1 as mean and SD; the mean is the reported value and `interval` its confidence
    interval. `per_class` is the seed mean of the precision, recall and F1 of each class, and its
    `lowest_f1` the lowest of these mean F1 values. `confusion` adds up all folds and seeds.
    """
    seeds: tuple
    macro_f1: SeedSummary
    interval: Interval
    per_class: PerClass
    confusion: tuple
    n_sessions: int


@dataclass(frozen=True)
class PooledDifference:
    """The pooled macro-F1 of a recognizer minus that of the threshold reference (NFR-03), each
    the seed mean, with the confidence interval of the paired difference."""
    value: float
    interval: Interval


def check_labels(y_true: Sequence[str], y_pred: Sequence[str]) -> None:
    """Raise ValueError unless both sequences have the same, non-zero length and every label
    is one of CLASS_LABELS."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} labels and y_pred has {len(y_pred)}")
    if len(y_true) == 0:
        raise ValueError("no labels: at least one window is needed")
    unknown = {label for label in list(y_true) + list(y_pred) if label not in CLASS_LABELS}
    if unknown:
        raise ValueError(f"unknown labels {sorted(map(str, unknown))}; "
                         f"expected one of {list(CLASS_LABELS)}")


def confusion(y_true: Sequence[str], y_pred: Sequence[str]) -> np.ndarray:
    """Return the 4x4 integer confusion matrix: rows are the true class, columns the predicted
    class, both in CLASS_LABELS order."""
    check_labels(y_true, y_pred)
    return confusion_matrix(list(y_true), list(y_pred), labels=list(CLASS_LABELS)).astype(int)


def per_class(y_true: Sequence[str], y_pred: Sequence[str]) -> PerClass:
    """Return per-class precision, recall and F1 (zero_division=0), macro-F1 over all four
    classes and the lowest per-class F1."""
    check_labels(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        list(y_true), list(y_pred), labels=list(CLASS_LABELS), average=None, zero_division=0)
    return _per_class(precision, recall, f1)


def summed_confusion(matrices: Sequence[np.ndarray]) -> np.ndarray:
    """Return the element-wise sum of 4x4 confusion matrices (for example over CNN seeds)."""
    if len(matrices) == 0:
        raise ValueError("no confusion matrices to sum")
    total = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for matrix in matrices:
        matrix = np.asarray(matrix)
        if matrix.shape != (N_CLASSES, N_CLASSES):
            raise ValueError(f"confusion matrix has shape {matrix.shape}, "
                             f"expected {(N_CLASSES, N_CLASSES)}")
        total += matrix.astype(int)
    return total


def seed_summary(scores: Sequence[float]) -> SeedSummary:
    """Return the mean and sample standard deviation (ddof=1) of a score over the CNN seeds
    (seeds 0-4); the standard deviation is None for one seed."""
    if len(scores) == 0:
        raise ValueError("no seed scores")
    values = [float(score) for score in scores]
    sd = statistics.stdev(values) if len(values) > 1 else None
    return SeedSummary(mean=statistics.fmean(values), sd=sd, n=len(values))


def difference(model_f1: float, reference_f1: float) -> float:
    """Return the macro-F1 of a recognizer minus that of the threshold reference (NFR-03).

    Both values must come from the same test sessions. For the CNN, pass the mean over the seeds
    (SeedSummary.mean). A positive value means the recognizer is better; pooled_difference
    gives the pooled value with its confidence interval.
    """
    for name, value in (("model_f1", model_f1), ("reference_f1", reference_f1)):
        if not math.isfinite(value):
            raise ValueError(f"{name} is not a finite number: {value}")
    return float(model_f1) - float(reference_f1)


def spread(per_session: Mapping[str, float]) -> Spread:
    """Return the lowest and highest macro-F1 of a mapping session_id -> macro-F1, the session
    ids of both, and the spread (highest minus lowest)."""
    if not per_session:
        raise ValueError("no sessions")
    ordered = sorted(per_session.items())
    lowest_session, lowest = min(ordered, key=lambda item: item[1])
    highest_session, highest = max(ordered, key=lambda item: item[1])
    return Spread(lowest=float(lowest), lowest_session=lowest_session,
                  highest=float(highest), highest_session=highest_session,
                  spread=float(highest) - float(lowest))


# -- pooled test predictions of all folds (Section 9, question 5) ---------------------------
def _f1(matrices: np.ndarray) -> np.ndarray:
    """Per-class F1 of an array of confusion matrices (..., 4, 4): 2 TP / (true + predicted),
    0 for a class with no true and no predicted window, as in per_class."""
    true_positive = np.diagonal(matrices, axis1=-2, axis2=-1)
    total = matrices.sum(axis=-1) + matrices.sum(axis=-2)
    return np.divide(2.0 * true_positive, total, out=np.zeros(total.shape), where=total > 0)


def per_class_from_confusion(matrix) -> PerClass:
    """The scores of per_class(y_true, y_pred), from the confusion matrix."""
    matrix = summed_confusion([matrix])
    if matrix.sum() == 0:
        raise ValueError("no labels: at least one window is needed")
    true, predicted, right = matrix.sum(axis=1), matrix.sum(axis=0), np.diagonal(matrix)
    return _per_class(
        np.divide(right, predicted, out=np.zeros(N_CLASSES), where=predicted > 0),
        np.divide(right, true, out=np.zeros(N_CLASSES), where=true > 0), _f1(matrix))


def _per_class(precision, recall, f1) -> PerClass:
    f1_by_class = {label: float(value) for label, value in zip(CLASS_LABELS, f1)}
    lowest_class = min(CLASS_LABELS, key=lambda label: f1_by_class[label])
    return PerClass(
        precision={label: float(value) for label, value in zip(CLASS_LABELS, precision)},
        recall={label: float(value) for label, value in zip(CLASS_LABELS, recall)},
        f1=f1_by_class, macro_f1=float(np.mean(f1)), lowest_f1=f1_by_class[lowest_class],
        lowest_class=lowest_class)


def _by_seed_and_session(matrices) -> np.ndarray:
    """Check and return an integer array (seeds, test sessions, 4, 4)."""
    matrices = np.asarray(matrices)
    if matrices.ndim != 4 or matrices.shape[2:] != (N_CLASSES, N_CLASSES) or 0 in matrices.shape:
        raise ValueError(f"expected confusion matrices of shape (seeds, test sessions, "
                         f"{N_CLASSES}, {N_CLASSES}), got {matrices.shape}")
    return matrices.astype(int)


def session_resamples(n_sessions: int, n_resamples: int = N_RESAMPLES,
                      seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """How often each test session is drawn in each resample, as (n_resamples, n_sessions):
    n_sessions draws with replacement per resample. The same arguments give the same resamples,
    so recognizers scored on the same sessions are resampled together."""
    draws = np.random.default_rng(seed).integers(n_sessions, size=(n_resamples, n_sessions))
    return np.stack([np.bincount(row, minlength=n_sessions) for row in draws])


def resampled_macro_f1(matrices, resamples: np.ndarray) -> np.ndarray:
    """The pooled macro-F1 in each resample, the mean over the seeds. `matrices` holds the
    confusion matrices as (seeds, test sessions, 4, 4)."""
    pooled = np.einsum("rn,sncd->rscd", resamples, _by_seed_and_session(matrices))
    return _f1(pooled).mean(axis=(1, 2))


def percentile_interval(values: np.ndarray) -> Interval:
    """The central CONFIDENCE interval of the resampled values, by percentiles."""
    tail = 100 * (1 - CONFIDENCE) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return Interval(float(low), float(high))


def pooled_scores(matrices) -> PooledScores:
    """The scores of one recognizer from the pooled test predictions of all folds.

    `matrices` holds a confusion matrix per seed and test session, (seeds, test sessions, 4, 4);
    each test session is there once. With one test session the interval is not available.
    """
    matrices = _by_seed_and_session(matrices)
    seeds = tuple(per_class_from_confusion(m) for m in matrices.sum(axis=1))
    n_sessions = matrices.shape[1]
    interval = Interval(None, None, ONE_SESSION) if n_sessions < 2 else percentile_interval(
        resampled_macro_f1(matrices, session_resamples(n_sessions)))

    def mean(field):
        return [statistics.fmean(getattr(s, field)[c] for s in seeds) for c in CLASS_LABELS]

    return PooledScores(
        seeds=seeds, macro_f1=seed_summary([s.macro_f1 for s in seeds]), interval=interval,
        per_class=_per_class(mean("precision"), mean("recall"), mean("f1")),
        confusion=tuple(tuple(int(v) for v in row) for row in matrices.sum(axis=(0, 1))),
        n_sessions=n_sessions)


def pooled_difference(model, reference) -> PooledDifference:
    """The paired difference in pooled macro-F1 (NFR-03) between a recognizer and the threshold
    reference, both as (seeds, test sessions, 4, 4) with the test sessions in the same order.
    Every resample takes the same sessions for both."""
    model, reference = _by_seed_and_session(model), _by_seed_and_session(reference)
    if not np.array_equal(model[0].sum(axis=2), reference[0].sum(axis=2)):
        raise ValueError("the recognizer and the reference are not scored on the same test "
                         "sessions, in the same order")
    n_sessions = model.shape[1]
    everything = np.ones((1, n_sessions), dtype=int)
    value = difference(resampled_macro_f1(model, everything)[0],
                       resampled_macro_f1(reference, everything)[0])
    if n_sessions < 2:
        return PooledDifference(value, Interval(None, None, ONE_SESSION))
    resamples = session_resamples(n_sessions)
    return PooledDifference(value, percentile_interval(
        resampled_macro_f1(model, resamples) - resampled_macro_f1(reference, resamples)))
