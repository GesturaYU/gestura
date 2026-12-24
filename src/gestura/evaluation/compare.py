"""Run the recognizers on the held-out participant folds and score them (GES-90).

Implements the comparison of docs/evaluation-splits-v1.md for the held-out participant split
(Section 2.2) on a named dataset version (GES-85, FR-30): gestura.dataset.version.load_version
first checks the files of the version against versions/<name>.json and gives its session
folders; sessions under the root that are not in the version are not used. The folds come
from gestura.evaluation.splits and pass the leakage checks of Section 5 twice, on the
accepted trials before any window is made and on the trials of the windows actually used,
before any recognizer is trained; the second time check 7 also verifies that the recognizers
are fitted on training sessions only. A fold that fails gives no result and is kept with its
failures.

Sprint 5 settings (Section 8 and the Confluence page "Sprint 5 Fixed Model Settings"): the
windows use WindowConfig defaults and no Normalizer; the recognizers have fixed settings
(gestura.models.fixed.make_recognizer); there is no validation and no model selection, so a
fold with validation sessions stops with an error (FR-25 is Sprint 6 work); the CNN runs with
seeds 0-4. Each recognizer is fitted on the training windows of the fold only and predicts the
same test windows, in window order.

The scores (gestura.evaluation.metrics) are per fold and per test session; how folds are
combined is open question 5, and confidence intervals (FR-32) are later work. In Sprint 5 the
result checks the pipeline; it is not a measurement against the targets of Section 2.

    from gestura.evaluation.compare import compare
    result = compare("<private folder>/Gestura CSI Recordings", "csi-v1",
                     mantis_weights="<folder of the Mantis-8M weights>")

    python -m gestura.evaluation.compare <dataset root> --dataset-version <version name>
        [--models threshold,cnn,mantis] [--mantis-weights <folder>] [--out <file.json>]

Prints a Markdown summary (gestura.evaluation.report); --out writes the full result as JSON and
must be outside the repository, because the session ids of real sessions stay in the private
folder. Exit code 0: every fold gave a result; 1: a fold was rejected, no fold gave a result,
or a fold has validation sessions (FR-25); 2: no session under the path, the dataset version
does not match the files (VersionError), a session cannot be loaded, or mantis is run without
--mantis-weights.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from gestura.app.collection.session_files import CLASS_LABELS
from gestura.evaluation import metrics, report, splits
from gestura.processing import SKIP_REASONS, load_windows, session_dirs
from gestura.processing.__main__ import REPO_ROOT, _inside

MODELS = ("threshold", "cnn", "mantis")
REFERENCE = "threshold"
# Seeds per model (settings page): the threshold rule ignores its seed; Mantis runs once.
DEFAULT_SEEDS = {"threshold": (0,), "cnn": (0, 1, 2, 3, 4), "mantis": (0,)}
NOTE_NO_REFERENCE = (f"no NFR-03 differences: {REFERENCE!r} is not among the models, so there is "
                     "no threshold reference")
VALIDATION_ERROR = ("fold {held_out} has validation sessions {ids}: model selection on "
                    "validation (FR-25) is Sprint 6 work and not implemented; Sprint 5 folds "
                    "have no validation sessions (docs/evaluation-splits-v1.md, Section 8)")
MANTIS_WEIGHTS_ERROR = ("mantis needs the folder of the pre-trained Mantis-8M weights: set "
                        "mantis_weights (--mantis-weights on the command line), or leave "
                        "mantis out of the models")


class SessionLoadError(ValueError):
    """A session of the dataset version cannot be read (session.json or trials.csv)."""


@dataclass(frozen=True)
class Scores:
    """The scores of one set of predictions: the 4x4 confusion matrix (rows true class,
    columns predicted class, CLASS_LABELS order) as nested tuples, and per-class precision,
    recall and F1 with macro-F1 and the lowest per-class F1."""
    confusion: tuple
    per_class: metrics.PerClass

    @property
    def macro_f1(self) -> float:
        return self.per_class.macro_f1

    @property
    def n_windows(self) -> int:
        return sum(map(sum, self.confusion))


@dataclass(frozen=True)
class SeedResult:
    """One recognizer with one seed on one fold: scores on all test windows of the fold
    (`test`) and per test session (`sessions`, session_id -> Scores, in test_ids order)."""
    seed: int
    test: Scores
    sessions: dict


@dataclass(frozen=True)
class ModelResult:
    """One recognizer on one fold, over its seeds.

    `macro_f1` is the seed summary of the fold macro-F1 (mean and sample SD; SD None for one
    seed), `summed_confusion` the confusion matrices of all seeds added up, and
    `session_macro_f1` the seed summary of the macro-F1 per test session.
    """
    model: str
    seeds: tuple
    macro_f1: metrics.SeedSummary
    summed_confusion: tuple
    session_macro_f1: dict


@dataclass(frozen=True)
class FoldResult:
    """The result of one fold that passed the leakage checks.

    `differences` maps each other model to its macro-F1 minus that of the threshold reference
    on the same test windows (NFR-03; the seed mean for a model with several seeds); empty
    when the threshold is not run. `skipped` counts the windows of the test sessions that
    gestura.processing left out, per reason of SKIP_REASONS, and `test_windows` the test
    windows used per class.
    """
    held_out: str
    train_ids: tuple
    test_ids: tuple
    models: dict
    differences: dict
    skipped: dict
    test_windows: dict


@dataclass(frozen=True)
class RejectedFold:
    """A fold that gives no result, with the checks it failed (Section 5; check 0: not
    usable)."""
    fold: splits.Fold
    failures: tuple


@dataclass(frozen=True)
class Comparison:
    """The comparison on one dataset: a result per passed fold, the rejected folds, the
    models and seeds run, notes, the schema_version values of the sessions, and the dataset
    version with its content_sha256 (GES-85; protocol Section 6, "Versions")."""
    folds: tuple
    rejected: tuple
    models: tuple
    seeds: dict
    notes: tuple = ()
    schema_versions: tuple = ()
    dataset_version: str = ""
    content_sha256: str = ""


def _scores(y_true, y_pred) -> Scores:
    matrix = metrics.confusion(y_true, y_pred)
    return Scores(tuple(tuple(int(v) for v in row) for row in matrix),
                  metrics.per_class(y_true, y_pred))


def _nested(matrix) -> tuple:
    return tuple(tuple(int(v) for v in row) for row in np.asarray(matrix))


def _resolve_seeds(models, seeds):
    resolved = {**DEFAULT_SEEDS, **(seeds or {})}
    out = {}
    for model in models:
        if model not in resolved:
            raise ValueError(f"no seeds for model {model!r}")
        values = tuple(resolved[model])
        if not values:
            raise ValueError(f"model {model!r} has no seeds")
        out[model] = values
    return out


def _run_model(model, seeds, make, rate_hz, train, test, mantis_weights):
    y_true = [str(label) for label in test.class_label]
    session_ids = [str(sid) for sid in test.session_id]
    test_sessions = list(dict.fromkeys(session_ids))
    results = []
    for seed in seeds:
        extra = {"mantis_weights": mantis_weights} if model == "mantis" else {}
        rec = make(model, rate_hz, seed, **extra)
        rec.fit(train.X, train.class_label)
        y_pred = [str(label) for label in rec.predict(test.X)]
        if len(y_pred) != len(y_true):
            raise ValueError(f"{model} (seed {seed}) gave {len(y_pred)} predictions for "
                             f"{len(y_true)} test windows")
        sessions = {}
        for sid in test_sessions:
            idx = [i for i, s in enumerate(session_ids) if s == sid]
            sessions[sid] = _scores([y_true[i] for i in idx], [y_pred[i] for i in idx])
        results.append(SeedResult(seed, _scores(y_true, y_pred), sessions))
    return ModelResult(
        model=model,
        seeds=tuple(results),
        macro_f1=metrics.seed_summary([r.test.macro_f1 for r in results]),
        summed_confusion=_nested(metrics.summed_confusion([r.test.confusion for r in results])),
        session_macro_f1={sid: metrics.seed_summary([r.sessions[sid].macro_f1 for r in results])
                          for sid in test_sessions},
    )


def _skipped(windows, test_ids):
    """Windows of the test sessions left out by gestura.processing, per reason.

    Windows.of_sessions keeps the whole skipped list, so the entries are filtered here.
    """
    ids = set(test_ids)
    counts = Counter(s["reason"] for s in windows.skipped if s["session_id"] in ids)
    return {reason: counts.get(reason, 0) for reason in SKIP_REASONS}


def _window_failures(fold, sessions, sides):
    """The leakage checks on the trials of the windows of each side, before any training.

    Check 7 records what the recognizers are fitted on: the sessions of the training windows
    (there is no Normalizer). A fold without training or test windows is not usable (check 0).
    """
    empty = tuple(splits.CheckFailure(0, f"the fold is not usable: no {side} windows")
                  for side in ("train", "test") if len(sides[side]) == 0)
    fitted = {"recognizer": tuple(dict.fromkeys(str(s) for s in sides["train"].session_id))}
    return splits.leakage_failures(
        fold, sessions, {side: splits.window_trials(w) for side, w in sides.items()},
        fitted=None if empty else fitted) + empty


def compare(root, dataset_version: str, make: Callable | None = None,
            models: Sequence[str] = MODELS, seeds: Mapping[str, Sequence[int]] | None = None,
            mantis_weights=None) -> Comparison:
    """Run `models` on every held-out participant fold of the sessions of `dataset_version`.

    The sessions come from gestura.dataset.version.load_version(root, dataset_version), which
    checks their files against the version first and raises VersionError if a file differs,
    is missing or is extra; only the sessions of the version are used, also when the root holds
    others. It is imported here, so that this module works before GES-85 is on main.

    make(model, rate_hz, seed[, mantis_weights=...]) returns a new, unfitted recognizer with
    fit(X, labels) and predict(X); mantis_weights is passed for "mantis" only. By default it is
    gestura.models.fixed.make_recognizer, imported here only when needed, so that this module
    works without torch. `seeds` maps a model to its seeds (DEFAULT_SEEDS otherwise).

    Raises ValueError if "mantis" is among the models with the default make and no
    mantis_weights, before any session is loaded; a `make` passed in decides for itself.
    Raises VersionError (from gestura.dataset.version) and SessionLoadError before any window
    is made or any model is trained.
    Raises NotImplementedError if a fold that passed the checks has validation sessions
    (FR-25, Sprint 6), before any window is made or any model is trained.
    """
    models = tuple(models)
    if not models:
        raise ValueError("no models to compare")
    seeds = _resolve_seeds(models, seeds)
    if make is None:
        if "mantis" in models and mantis_weights is None:
            raise ValueError(MANTIS_WEIGHTS_ERROR)
        from gestura.models.fixed import make_recognizer as make

    from gestura.dataset.version import load_version, read_version
    paths = load_version(root, dataset_version)
    content_sha256 = read_version(root, dataset_version)["content_sha256"]
    try:
        sessions = [splits.load_session_info(p) for p in paths]
    except (ValueError, FileNotFoundError) as err:
        raise SessionLoadError(str(err)) from err
    folds = splits.held_out_participant_folds(sessions)
    passed, rejected = splits.checked_folds(folds, sessions)
    rejected = [RejectedFold(fold, tuple(failures)) for fold, failures in rejected]
    for fold in passed:
        if fold.validation_ids:
            raise NotImplementedError(VALIDATION_ERROR.format(
                held_out=fold.held_out, ids=", ".join(fold.validation_ids)))

    notes = () if REFERENCE in models else (NOTE_NO_REFERENCE,)
    results = []
    if passed:
        windows = load_windows(paths)  # the version's sessions only; WindowConfig defaults,
                                       # no Normalizer (Sprint 5)
    for fold in passed:
        sides = {"train": windows.of_sessions(fold.train_ids),
                 "validation": windows.of_sessions(fold.validation_ids),
                 "test": windows.of_sessions(fold.test_ids)}
        failures = _window_failures(fold, sessions, sides)
        if failures:
            rejected.append(RejectedFold(fold, tuple(failures)))
            continue
        train, test = sides["train"], sides["test"]
        by_model = {model: _run_model(model, seeds[model], make, windows.rate_hz, train, test,
                                      mantis_weights)
                    for model in models}
        differences = {}
        if REFERENCE in by_model:
            reference = by_model[REFERENCE].macro_f1.mean
            differences = {model: metrics.difference(result.macro_f1.mean, reference)
                           for model, result in by_model.items() if model != REFERENCE}
        labels = Counter(str(label) for label in test.class_label)
        results.append(FoldResult(
            held_out=fold.held_out,
            train_ids=fold.train_ids,
            test_ids=fold.test_ids,
            models=by_model,
            differences=differences,
            skipped=_skipped(windows, fold.test_ids),
            test_windows={label: labels.get(label, 0) for label in CLASS_LABELS},
        ))
    return Comparison(folds=tuple(results), rejected=tuple(rejected), models=models,
                      seeds=seeds, notes=notes,
                      schema_versions=tuple(sorted({s.schema_version for s in sessions})),
                      dataset_version=dataset_version, content_sha256=content_sha256)


# -- command line ---------------------------------------------------------------------------
def _models(text):
    models = tuple(m.strip() for m in text.split(",") if m.strip())
    unknown = [m for m in models if m not in MODELS]
    if not models or unknown or len(set(models)) != len(models):
        raise argparse.ArgumentTypeError(
            f"expected a comma-separated list of distinct models from {', '.join(MODELS)}, "
            f"got {text!r}")
    return models


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="the dataset root (or a sessions folder)")
    p.add_argument("--dataset-version", required=True,
                   help="name of the dataset version (versions/<name>.json under the root)")
    p.add_argument("--models", type=_models, default=MODELS,
                   help=f"comma-separated, default {','.join(MODELS)}")
    p.add_argument("--mantis-weights", help="folder of the pre-trained Mantis-8M weights")
    p.add_argument("--out", help=".json file outside the repository")
    args = p.parse_args(argv)
    if not args.dataset_version.strip():
        p.error("--dataset-version is empty")
    if args.out and _inside(args.out, REPO_ROOT):
        p.error("--out is inside the repository; session ids of real sessions stay in private "
                "storage")
    if "mantis" in args.models and args.mantis_weights is None:
        print(MANTIS_WEIGHTS_ERROR)
        return 2
    if not os.path.isdir(args.root) or not session_dirs(args.root):
        print(f"no session found under {args.root}")
        return 2
    from gestura.dataset.version import VersionError

    try:
        result = compare(args.root, args.dataset_version, models=args.models,
                         mantis_weights=args.mantis_weights)
    except VersionError as err:  # raised before any window is made or model trained
        print(f"dataset version {args.dataset_version}: {err}")
        return 2
    except SessionLoadError as err:
        print(f"cannot load the sessions: {err}")
        return 2
    except NotImplementedError as err:
        print(err)
        return 1
    data = report.report_dict(result)
    print(report.summary_markdown(data), end="")
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(f"\nsaved {args.out}")
    return 0 if result.folds and not result.rejected else 1


if __name__ == "__main__":
    raise SystemExit(main())
