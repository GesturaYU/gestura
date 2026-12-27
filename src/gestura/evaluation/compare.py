"""Run the recognizers on the held-out participant, day and room folds and score them (GES-90,
GES-105).

Implements the three comparisons of docs/evaluation-splits-v1.md (Section 2) on a named dataset
version (GES-85, FR-30): gestura.dataset.version.load_version first checks the files of the
version against versions/<name>.json and gives its session folders; sessions under the root
that are not in the version are not used. The folds come from gestura.evaluation.splits and pass
the leakage checks of Section 5 twice, on the accepted trials before any window is made and on
the trials of the windows actually used, before any recognizer is trained; the second time
check 7 also verifies that the recognizers are fitted on sessions of the training side only
(training and validation). A fold that fails gives no result and is kept with its failures.

Sprint 6 settings (Section 9): the three splits, each reported separately (Section 2.4). No
recognizer is selected, so the validation sessions of a fold are added to its training sessions,
a recorded deviation from Section 3 (GES-98); every fold result records its validation sessions
and how they were used. The FR-25 selection is made in Sprint 7. The model settings are still
those of the Confluence page "Sprint 5 Fixed Model Settings": the windows use WindowConfig
defaults and no Normalizer; the recognizers have fixed settings
(gestura.models.fixed.make_recognizer); the CNN runs with seeds 0-4. Each recognizer is fitted
on the training and validation windows of the fold only and predicts the same test windows, in
window order.

The reported value of each comparison comes from the pooled test predictions of all folds, with
95 % confidence intervals that resample complete test sessions (GES-98, question 5; FR-32); the
scores per fold and per test session are kept too (gestura.evaluation.metrics).

    from gestura.evaluation.compare import compare
    result = compare("<private folder>/Gestura CSI Recordings", "csi-v1",
                     mantis_weights="<folder of the Mantis-8M weights>", comparison="room")

    python -m gestura.evaluation.compare <dataset root> --dataset-version <version name>
        [--comparison participant|day|room|all] [--models threshold,cnn,mantis]
        [--mantis-weights <folder>] [--out <file.json>]

Prints a Markdown summary with one section per comparison (gestura.evaluation.report), without
session ids, dates or participant and room codes, so that it can be committed; --out writes the
full result as JSON, one key per comparison, and must be outside the repository, because the
session ids and codes of real sessions stay in the private folder. Exit code 0: every fold gave
a result; 1: a fold was rejected, or a comparison that was asked for has no fold with a result;
2: no session under the path, the dataset version does not match the files (VersionError), a
session cannot be loaded, or mantis is run without --mantis-weights.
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
# The comparisons by their short names (as in splits.CLI_COMPARISONS), in the order they are run.
COMPARISONS = {"participant": splits.HELD_OUT_PARTICIPANT, "day": splits.HELD_OUT_DAY,
               "room": splits.HELD_OUT_ROOM}
# How the validation sessions of a fold were used (FoldResult.validation_use).
VALIDATION_ADDED = "added to training (GES-98, recorded deviation from Section 3)"
VALIDATION_NONE = "none"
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

    `comparison` is the name of the fold's comparison (splits.COMPARISONS) and `held_out` its
    held-out group. The recognizers were fitted on the windows of `train_ids` and
    `validation_ids`; `validation_use` says so: VALIDATION_ADDED, or VALIDATION_NONE for a fold
    without validation sessions.

    `differences` maps each other model to its macro-F1 minus that of the threshold reference
    on the same test windows (NFR-03; the seed mean for a model with several seeds); empty
    when the threshold is not run. `skipped` counts the windows of the test sessions that
    gestura.processing left out, per reason of SKIP_REASONS, and `test_windows` the test
    windows used per class.
    """
    comparison: str
    held_out: str
    train_ids: tuple
    validation_ids: tuple
    validation_use: str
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
class PooledModel:
    """One recognizer over the pooled test predictions of all folds with a result: its scores,
    and the paired difference from the threshold reference (None for the reference itself, or
    when it is not run)."""
    scores: metrics.PooledScores
    difference: metrics.PooledDifference | None


@dataclass(frozen=True)
class SessionFacts:
    """What the sessions of the folds with a result say about the comparison: counts only, no
    codes.

    `rooms`, `participants` and `pairs` (participant, room) are the distinct values over the
    training, validation and test sessions. `test_sessions` is the number of test sessions per
    fold. `shared` counts the test sessions whose room (held-out participant) or participant
    (held-out room) is also on the training side of their fold, training and validation; None
    for held-out day.
    """
    folds: int
    folds_with_validation: int
    rooms: int
    participants: int
    pairs: int
    test_sessions: tuple
    shared: int | None


@dataclass(frozen=True)
class Comparison:
    """One comparison (`comparison`, a name of splits.COMPARISONS) on one dataset: a result per
    passed fold, the rejected folds, the models and seeds run, notes, the schema_version values
    of the sessions, and the dataset version with its content_sha256 (GES-85; protocol Section
    6, "Versions"). `pooled` holds a PooledModel per model over all folds (empty when no fold
    gave a result), `facts` the SessionFacts and `session_ids` every session of the version, in
    order of start time. `left_out` counts the sessions that are in no fold, per reason of
    splits.EXCLUDED_REASONS."""
    comparison: str
    folds: tuple
    rejected: tuple
    models: tuple
    seeds: dict
    pooled: dict
    facts: SessionFacts
    session_ids: tuple
    left_out: dict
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


def _run_model(model, seeds, make, rate_hz, fit, test, mantis_weights):
    y_true = [str(label) for label in test.class_label]
    session_ids = [str(sid) for sid in test.session_id]
    test_sessions = list(dict.fromkeys(session_ids))
    results = []
    for seed in seeds:
        extra = {"mantis_weights": mantis_weights} if model == "mantis" else {}
        rec = make(model, rate_hz, seed, **extra)
        rec.fit(fit.X, fit.class_label)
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


def pool(folds, models) -> dict:
    """The models on the pooled test predictions of all `folds` (FoldResults): a PooledModel per
    model, empty without folds. Each test session is in exactly one fold."""
    if not folds:
        return {}
    session_ids = [sid for f in folds for sid in f.models[models[0]].session_macro_f1]
    twice = [sid for sid, n in Counter(session_ids).items() if n > 1]
    if twice:
        raise ValueError(f"test sessions in more than one fold: {', '.join(twice)}")
    matrices = {}
    for model in models:
        n_seeds = len(folds[0].models[model].seeds)
        matrices[model] = np.array(  # (seeds, test sessions, 4, 4), sessions in the same order
            [[s.confusion for f in folds for s in f.models[model].seeds[i].sessions.values()]
             for i in range(n_seeds)])
    return {model: PooledModel(
                metrics.pooled_scores(m),
                metrics.pooled_difference(m, matrices[REFERENCE])
                if REFERENCE in matrices and model != REFERENCE else None)
            for model, m in matrices.items()}


def session_facts(comparison, folds, sessions) -> SessionFacts:
    """SessionFacts of `folds` (anything with train_ids, validation_ids and test_ids) of
    `comparison`, a name of splits.COMPARISONS."""
    by_id = {s.session_id: s for s in sessions}
    shared_field = {splits.HELD_OUT_PARTICIPANT: "room_id",
                    splits.HELD_OUT_ROOM: "participant_code"}.get(comparison)
    shared = None if shared_field is None else 0
    used = set()
    for fold in folds:
        side = tuple(fold.train_ids) + tuple(fold.validation_ids)
        used.update(side, fold.test_ids)
        if shared_field:
            known = {getattr(by_id[sid], shared_field) for sid in side}
            shared += sum(getattr(by_id[sid], shared_field) in known for sid in fold.test_ids)
    infos = [by_id[sid] for sid in used]
    return SessionFacts(
        folds=len(folds),
        folds_with_validation=sum(bool(f.validation_ids) for f in folds),
        rooms=len({s.room_id for s in infos}),
        participants=len({s.participant_code for s in infos}),
        pairs=len({(s.participant_code, s.room_id) for s in infos}),
        test_sessions=tuple(len(f.test_ids) for f in folds),
        shared=shared)


def left_out(folds) -> dict:
    """How many sessions are on no side of any of `folds` (splits.Fold), per reason. A session
    that is left out of some folds only, by the recorder rule, is not counted."""
    used = {sid for f in folds for sid in f.train_ids + f.validation_ids + f.test_ids}
    reasons = {sid: reason for f in folds for sid, reason in f.excluded if sid not in used}
    return dict(Counter(reasons.values()))


def _skipped(windows, test_ids):
    """Windows of the test sessions left out by gestura.processing, per reason.

    Windows.of_sessions keeps the whole skipped list, so the entries are filtered here.
    """
    ids = set(test_ids)
    counts = Counter(s["reason"] for s in windows.skipped if s["session_id"] in ids)
    return {reason: counts.get(reason, 0) for reason in SKIP_REASONS}


def _window_failures(fold, sessions, sides, fit):
    """The leakage checks on the trials of the windows of each side, before any training.

    Check 7 records what the recognizers are fitted on: the sessions of the `fit` windows
    (training and validation; there is no Normalizer). A fold without training or test windows
    is not usable (check 0).
    """
    empty = tuple(splits.CheckFailure(0, f"the fold is not usable: no {side} windows")
                  for side in ("train", "test") if len(sides[side]) == 0)
    fitted = {"recognizer": tuple(dict.fromkeys(str(s) for s in fit.session_id))}
    return splits.leakage_failures(
        fold, sessions, {side: splits.window_trials(w) for side, w in sides.items()},
        fitted=None if empty else fitted) + empty


def compare(root, dataset_version: str, make: Callable | None = None,
            models: Sequence[str] = MODELS, seeds: Mapping[str, Sequence[int]] | None = None,
            mantis_weights=None, comparison: str = "participant") -> Comparison:
    """Run `models` on every fold of one comparison of the sessions of `dataset_version`.

    `comparison` is "participant", "day" or "room" (COMPARISONS); the folds come from the
    matching builder of gestura.evaluation.splits. The other arguments and the errors are those
    of compare_all, which runs several comparisons on sessions and windows loaded once.
    """
    return compare_all(root, dataset_version, make, models, seeds, mantis_weights,
                       comparisons=(comparison,))[0]


def compare_all(root, dataset_version: str, make: Callable | None = None,
                models: Sequence[str] = MODELS,
                seeds: Mapping[str, Sequence[int]] | None = None, mantis_weights=None,
                comparisons: Sequence[str] = tuple(COMPARISONS)) -> tuple[Comparison, ...]:
    """Run `models` on every fold of each of `comparisons`; one Comparison each, in that order.

    The sessions come from gestura.dataset.version.load_version(root, dataset_version), which
    checks their files against the version first and raises VersionError if a file differs,
    is missing or is extra; only the sessions of the version are used, also when the root holds
    others. It is imported here, so that this module works before GES-85 is on main.

    make(model, rate_hz, seed[, mantis_weights=...]) returns a new, unfitted recognizer with
    fit(X, labels) and predict(X); mantis_weights is passed for "mantis" only. By default it is
    gestura.models.fixed.make_recognizer, imported here only when needed, so that this module
    works without torch. `seeds` maps a model to its seeds (DEFAULT_SEEDS otherwise).

    The recognizers are fitted on the windows of the training and the validation sessions of a
    fold (GES-98: no selection in Sprint 6).

    Raises ValueError for an unknown comparison, and if "mantis" is among the models with the
    default make and no mantis_weights, before any session is loaded; a `make` passed in
    decides for itself.
    Raises VersionError (from gestura.dataset.version) and SessionLoadError before any window
    is made or any model is trained.
    """
    comparisons = tuple(comparisons)
    unknown = [c for c in comparisons if c not in COMPARISONS]
    if not comparisons or unknown:
        raise ValueError(f"expected comparisons from {', '.join(COMPARISONS)}, "
                         f"got {comparisons!r}")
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
    checked = {}
    for short in comparisons:
        name = COMPARISONS[short]
        folds = splits.FOLD_BUILDERS[name](sessions)
        checked[name] = (folds, *splits.checked_folds(folds, sessions))
    windows = None
    if any(passed for _, passed, _ in checked.values()):
        windows = load_windows(paths)  # the version's sessions only; WindowConfig defaults,
                                       # no Normalizer (fixed settings)
    out = []
    for name, (folds, passed, failed) in checked.items():
        notes = () if REFERENCE in models else (NOTE_NO_REFERENCE,)
        if not folds:
            notes += (f"no fold: {splits.NO_FOLD[name]}",)
        results, rejected = _run_folds(passed, sessions, windows, make, models, seeds,
                                       mantis_weights)
        rejected = [RejectedFold(fold, tuple(failures)) for fold, failures in failed] + rejected
        out.append(Comparison(
            comparison=name, folds=tuple(results), rejected=tuple(rejected), models=models,
            seeds=seeds, pooled=pool(results, models),
            facts=session_facts(name, results, sessions),
            # The session id holds the UTC start time, so it sorts by start time.
            session_ids=tuple(sorted(s.session_id for s in sessions)),
            left_out=left_out(folds), notes=notes,
            schema_versions=tuple(sorted({s.schema_version for s in sessions})),
            dataset_version=dataset_version, content_sha256=content_sha256))
    return tuple(out)


def _run_folds(folds, sessions, windows, make, models, seeds, mantis_weights):
    """Run the models on the folds that passed the first leakage pass. Returns the results and
    the folds that the second pass, on the windows, rejects."""
    results, rejected = [], []
    for fold in folds:
        sides = {"train": windows.of_sessions(fold.train_ids),
                 "validation": windows.of_sessions(fold.validation_ids),
                 "test": windows.of_sessions(fold.test_ids)}
        # Validation is added to training (GES-98, recorded deviation from Section 3).
        fit = windows.of_sessions(fold.train_ids + fold.validation_ids)
        failures = _window_failures(fold, sessions, sides, fit)
        if failures:
            rejected.append(RejectedFold(fold, tuple(failures)))
            continue
        test = sides["test"]
        by_model = {model: _run_model(model, seeds[model], make, windows.rate_hz, fit, test,
                                      mantis_weights)
                    for model in models}
        differences = {}
        if REFERENCE in by_model:
            reference = by_model[REFERENCE].macro_f1.mean
            differences = {model: metrics.difference(result.macro_f1.mean, reference)
                           for model, result in by_model.items() if model != REFERENCE}
        labels = Counter(str(label) for label in test.class_label)
        results.append(FoldResult(
            comparison=fold.comparison,
            held_out=fold.held_out,
            train_ids=fold.train_ids,
            validation_ids=fold.validation_ids,
            validation_use=VALIDATION_ADDED if fold.validation_ids else VALIDATION_NONE,
            test_ids=fold.test_ids,
            models=by_model,
            differences=differences,
            skipped=_skipped(windows, fold.test_ids),
            test_windows={label: labels.get(label, 0) for label in CLASS_LABELS},
        ))
    return results, rejected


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
    p.add_argument("--comparison", choices=[*COMPARISONS, "all"], default="all",
                   help="held-out participant, day or room, or all three (default)")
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
        results = compare_all(
            args.root, args.dataset_version, models=args.models,
            mantis_weights=args.mantis_weights,
            comparisons=tuple(COMPARISONS) if args.comparison == "all" else (args.comparison,))
    except VersionError as err:  # raised before any window is made or model trained
        print(f"dataset version {args.dataset_version}: {err}")
        return 2
    except SessionLoadError as err:
        print(f"cannot load the sessions: {err}")
        return 2
    data = report.report_dict(results)
    print(report.summary_markdown(data), end="")
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(f"\nsaved {args.out}")
    return 0 if all(r.folds and not r.rejected for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
