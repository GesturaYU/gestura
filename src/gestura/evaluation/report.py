"""Report of the recognizer comparison (GES-90): JSON-ready dict and Markdown summary.

Turns a gestura.evaluation.compare.Comparison into what docs/evaluation-splits-v1.md, Section 6
asks to report with each result: the metric definition, the sessions, the versions (the
dataset version and its content_sha256 (GES-85), schema_version, code commit, libraries,
Python and platform) and, per fold, the scores of every model. It adds two views over all folds:

- the per-test-session table: the macro-F1 of every test session (the seed mean for a model
  with several seeds), with the lowest, the highest and the spread between them;
- a pooled confusion matrix per model, an overview only: how folds are combined is open
  question 5, so it is not the official result.

The fixed notes (FIXED_NOTES) are always written: the Sprint 5 result checks the pipeline and is
not a measurement against the targets (Section 8).
"""
from __future__ import annotations

import platform
from importlib import metadata

from gestura.app.collection.session_files import CLASS_LABELS
from gestura.evaluation import metrics, splits

SETTINGS_PAGE = "Sprint 5 Fixed Model Settings"
# Distribution names; torch and mantis-tsfm are listed only where they are installed.
LIBRARIES = ("numpy", "scikit-learn")
OPTIONAL_LIBRARIES = ("torch", "mantis-tsfm")
POOLED_LABEL = ("Overview only, not the official result: the test predictions of all folds (and "
                "of all seeds of a model) added up. How folds are combined is open question 5.")
FIXED_NOTES = (
    "Sprint 5 has no validation and no model selection: model selection on validation (FR-25) "
    "moves to Sprint 6.",
    f"The settings of every recognizer were fixed in advance (Confluence page "
    f"\"{SETTINGS_PAGE}\").",
    "The result checks the pipeline from recording to report; it is not a measurement against "
    "NFR-01 or NFR-02 (docs/evaluation-splits-v1.md, Section 8).",
    "With one participant per room, each held-out participant fold also changes the room: a "
    "fold result and a per-session result include the room difference as well as the "
    "participant difference.",
    "Later work: confidence intervals (FR-32), the selection by validation macro-F1 (FR-25), "
    "the held-out day and held-out room comparisons, and how folds are combined (open question "
    "5).",
)
METRIC_DEFINITION = (
    "Unit: one window per trial (GES-87 default). Per-class precision, recall and F1 from the "
    "confusion matrix (zero_division=0). Macro-F1: unweighted mean of the per-class F1 over "
    "push, slow_wave, fast_wave and no_gesture; a class with no true and no predicted window "
    "counts as 0 (NFR-01). Lowest per-class F1 reported, not claimed (NFR-02). Difference: "
    "macro-F1 of the model minus that of the threshold reference on the same test windows, the "
    "seed mean for a model with several seeds (NFR-03). Several seeds: mean and sample SD "
    "(ddof=1).")


def library_versions():
    """Installed versions of the libraries the result depends on; torch and mantis-tsfm only
    when installed."""
    versions = {}
    for name in LIBRARIES + OPTIONAL_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            if name in LIBRARIES:
                versions[name] = "not installed"
    return versions


def _summary(s):
    return {"mean": s.mean, "sd": s.sd, "n": s.n}


def _matrix(m):
    return [[int(v) for v in row] for row in m]


def _seed(r):
    pc = r.test.per_class
    return {"seed": r.seed, "macro_f1": pc.macro_f1, "precision": pc.precision,
            "recall": pc.recall, "f1": pc.f1, "lowest_f1": pc.lowest_f1,
            "lowest_class": pc.lowest_class, "confusion": _matrix(r.test.confusion)}


def _fold(f):
    return {
        "held_out": f.held_out,
        "train_ids": list(f.train_ids),
        "test_ids": list(f.test_ids),
        "models": {name: {"macro_f1": _summary(m.macro_f1),
                          "seeds": [_seed(r) for r in m.seeds],
                          "summed_confusion": _matrix(m.summed_confusion),
                          "sessions": {sid: _summary(s)
                                       for sid, s in m.session_macro_f1.items()}}
                   for name, m in f.models.items()},
        "differences": dict(f.differences),
        "skipped": dict(f.skipped),
        "test_windows": dict(f.test_windows),
    }


def _rejected(r):
    fold = r.fold
    return {"held_out": fold.held_out, "train_ids": list(fold.train_ids),
            "validation_ids": list(fold.validation_ids), "test_ids": list(fold.test_ids),
            "excluded": [{"session_id": sid, "reason": reason} for sid, reason in fold.excluded],
            "notes": list(fold.notes),
            "failures": [{"check": c.check, "message": c.message} for c in r.failures]}


def session_table(comparison):
    """Per model: the macro-F1 of every test session over all folds, and the spread.

    Returns {model: {"sessions": [{"session_id", "held_out", "macro_f1", "sd", "n"}],
    "spread": {...} or None}}; macro_f1 is the seed mean, sd the seed SD (None for one seed).
    """
    table = {}
    for model in comparison.models:
        rows = [{"session_id": sid, "held_out": fold.held_out, "macro_f1": s.mean, "sd": s.sd,
                 "n": s.n}
                for fold in comparison.folds
                for sid, s in fold.models[model].session_macro_f1.items()]
        spread = None
        if rows:
            sp = metrics.spread({r["session_id"]: r["macro_f1"] for r in rows})
            spread = {"lowest": sp.lowest, "lowest_session": sp.lowest_session,
                      "highest": sp.highest, "highest_session": sp.highest_session,
                      "spread": sp.spread}
        table[model] = {"sessions": rows, "spread": spread}
    return table


def pooled_confusion(comparison):
    """Per model, the summed confusion matrices of all folds (all seeds), with POOLED_LABEL.

    An overview only, not the official combination of folds (open question 5). None for a
    model when no fold gave a result.
    """
    matrices = {}
    for model in comparison.models:
        parts = [fold.models[model].summed_confusion for fold in comparison.folds]
        matrices[model] = _matrix(metrics.summed_confusion(parts)) if parts else None
    return {"label": POOLED_LABEL, "models": matrices}


def report_dict(comparison):
    """The whole comparison as a JSON-ready dict (Section 6)."""
    return {
        "issue": "GES-90",
        "comparison": splits.HELD_OUT_PARTICIPANT,
        "dataset_version": comparison.dataset_version,
        "content_sha256": comparison.content_sha256,
        "code_commit": splits.code_commit(),
        "settings_page": SETTINGS_PAGE,
        "schema_versions": list(comparison.schema_versions),
        "models": list(comparison.models),
        "seeds": {m: list(s) for m, s in comparison.seeds.items()},
        "libraries": library_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "class_labels": list(CLASS_LABELS),
        "metric_definition": METRIC_DEFINITION,
        "folds": [_fold(f) for f in comparison.folds],
        "rejected": [_rejected(r) for r in comparison.rejected],
        "session_table": session_table(comparison),
        "pooled_confusion": pooled_confusion(comparison),
        "notes": list(FIXED_NOTES) + list(comparison.notes),
    }


# -- Markdown summary -----------------------------------------------------------------------
def _num(x, signed=False):
    if x is None:
        return "-"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _confusion_lines(matrix):
    return _table(["true \\ predicted", *CLASS_LABELS],
                  [[label, *row] for label, row in zip(CLASS_LABELS, matrix)])


def _mean_f1(seeds, label):
    return sum(s["f1"][label] for s in seeds) / len(seeds)


def summary_markdown(report):
    """A Markdown summary of report_dict(...), for pasting into a Confluence page."""
    out = ["# Recognizer comparison, held-out participant (GES-90)", "",
           f"- Dataset version: {report['dataset_version']}",
           f"- Content SHA-256: {report['content_sha256']}",
           f"- Code commit: {report['code_commit']}",
           f"- Settings: Confluence page \"{report['settings_page']}\"",
           f"- schema_version: {', '.join(report['schema_versions']) or '-'}",
           "- Models and seeds: " + "; ".join(
               f"{m} {', '.join(map(str, report['seeds'][m]))}" for m in report["models"]),
           "- Libraries: " + ", ".join(
               [f"{k} {v}" for k, v in report["libraries"].items()]
               + [f"Python {report['python']}", f"platform {report['platform']}"]),
           "", "## Notes", ""]
    out += [f"- {note}" for note in report["notes"]]
    out += ["", "## Metric definition", "", report["metric_definition"]]

    for fold in report["folds"]:
        out += ["", f"## Fold: {fold['held_out']} held out", "",
                f"- Training sessions: {', '.join(fold['train_ids'])}",
                f"- Test sessions: {', '.join(fold['test_ids'])}",
                "- Test windows per class: " + ", ".join(
                    f"{c} {n}" for c, n in fold["test_windows"].items()),
                "- Test windows left out: " + (", ".join(
                    f"{r} {n}" for r, n in fold["skipped"].items() if n) or "none"), ""]
        rows = []
        for name, m in fold["models"].items():
            lowest = min(m["seeds"], key=lambda s: s["lowest_f1"])
            rows.append([name, m["macro_f1"]["n"], _num(m["macro_f1"]["mean"]),
                         _num(m["macro_f1"]["sd"]),
                         f"{_num(lowest['lowest_f1'])} ({lowest['lowest_class']})",
                         _num(fold["differences"].get(name), signed=True)])
        out += _table(["Model", "Seeds", "Macro-F1 (seed mean)", "SD",
                       "Lowest per-class F1 (lowest seed)", "Difference from threshold"], rows)
        out += [""]
        out += _table(["Model", *(f"F1 {c}" for c in CLASS_LABELS)],
                      [[name, *(_num(_mean_f1(m["seeds"], c)) for c in CLASS_LABELS)]
                       for name, m in fold["models"].items()])
        for name, m in fold["models"].items():
            seeds = "all seeds added up" if m["macro_f1"]["n"] > 1 else "one seed"
            out += ["", f"Confusion matrix, {name} ({seeds}):", ""]
            out += _confusion_lines(m["summed_confusion"])

    out += ["", "## Per test session", ""]
    for name, entry in report["session_table"].items():
        out += [f"### {name}", ""]
        out += _table(["Test session", "Held out", "Macro-F1 (seed mean)", "SD"],
                      [[r["session_id"], r["held_out"], _num(r["macro_f1"]), _num(r["sd"])]
                       for r in entry["sessions"]])
        sp = entry["spread"]
        out += ["", "No test session." if sp is None else
                f"Lowest {_num(sp['lowest'])} ({sp['lowest_session']}), highest "
                f"{_num(sp['highest'])} ({sp['highest_session']}), spread {_num(sp['spread'])}.",
                ""]

    pooled = report["pooled_confusion"]
    out += ["## Pooled confusion matrices (overview)", "", pooled["label"]]
    for name, matrix in pooled["models"].items():
        out += ["", f"{name}:", ""]
        out += ["No fold gave a result."] if matrix is None else _confusion_lines(matrix)

    out += ["", "## Rejected folds", ""]
    if not report["rejected"]:
        out += ["None."]
    for r in report["rejected"]:
        out += [f"- {r['held_out']} held out: no result"]
        out += [f"  - check {f['check']}: {f['message']}" for f in r["failures"]]
    return "\n".join(out) + "\n"
