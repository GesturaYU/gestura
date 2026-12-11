"""Classification metrics for comparing the recognizers (GES-90).

Implements the metric definition of docs/evaluation-splits-v1.md, Section 6: the confusion
matrix, per-class precision, recall and F1, macro-averaged F1 over the four classes (NFR-01),
the lowest per-class F1 (NFR-02) and the difference in macro-F1 from the threshold reference on
the same test sessions (NFR-03). It also summarizes the CNN seeds and the spread of the result
over test sessions.

The unit is one window per trial (the GES-87 default), so every label is the class of one
trial. Classes are always in the order of CLASS_LABELS. This module is independent of the model
code: it takes true and predicted labels, whatever recognizer produced them.

The values are reported, not compared with the targets: in Sprint 5 the result checks the
pipeline and is not a measurement against NFR-01 or NFR-02 (protocol Section 8). How folds are
combined is open question 5, so these functions work on one fold (or one test session) at a
time; confidence intervals (FR-32) are later work.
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
    f1_by_class = {label: float(value) for label, value in zip(CLASS_LABELS, f1)}
    lowest_class = min(CLASS_LABELS, key=lambda label: f1_by_class[label])
    return PerClass(
        precision={label: float(value) for label, value in zip(CLASS_LABELS, precision)},
        recall={label: float(value) for label, value in zip(CLASS_LABELS, recall)},
        f1=f1_by_class,
        macro_f1=float(np.mean(f1)),
        lowest_f1=f1_by_class[lowest_class],
        lowest_class=lowest_class,
    )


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

    Both values must come from the same fold, on the same test sessions. For the CNN, pass the
    mean over the seeds (SeedSummary.mean). A positive value means the recognizer is better;
    no confidence interval is computed here (FR-32, later work).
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
