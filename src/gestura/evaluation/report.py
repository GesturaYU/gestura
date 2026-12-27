"""Report of the recognizer comparison (GES-90, GES-105): JSON-ready dict and Markdown summary.

Turns the gestura.evaluation.compare.Comparison of each split into what
docs/evaluation-splits-v1.md, Section 6 asks to report with each result: the metric definition,
the sessions, the versions (the dataset version and its content_sha256 (GES-85), schema_version,
code commit, libraries, Python and platform) and, per fold, the scores of every model and how the
validation sessions were used. The comparisons are kept apart (Section 2.4): one key per
comparison in the dict, one section per comparison in the summary. Each comparison has:

- the pooled scores (Section 9, question 5): macro-F1 from the pooled test predictions of all
  folds with its 95 % confidence interval, the lowest per-class F1, the paired difference from
  the threshold reference with its interval, and the pooled confusion matrices;
- the targets of Section 2 next to these values, each "reached", "below target" or "not
  measured" (target_rows);
- notes derived from its sessions (derived_notes): validation, rooms and folds, and how far
  participants and rooms overlap between the sides;
- the scores of every fold, and the per-test-session table: the macro-F1 of every test session
  (the seed mean for a model with several seeds), with the lowest, the highest and the spread.

The dict holds session ids and codes, so it stays in the private folder. The summary can be
committed: like the summary of a dataset version, it numbers the sessions by start time and has
no session ids, dates or participant and room codes; the folds are numbered in the order of the
dict.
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
REFERENCE = "threshold"  # the reference of NFR-03, as in compare.py
POOLED_LABEL = ("The test predictions of all folds added up, each test session once. For a model "
                "with several seeds the matrices of all seeds are added up, so the counts are "
                "windows x seeds.")
FIXED_NOTES = (
    "No recognizer is selected in Sprint 6 (GES-98); the selection on validation (FR-25) is made "
    "in Sprint 7.",
    f"The settings of every recognizer were fixed in advance (Confluence page "
    f"\"{SETTINGS_PAGE}\").",
    "The targets are those of docs/evaluation-splits-v1.md, Section 2, for the selected "
    "recognizer. Because none is selected yet, a target status describes the values of one "
    "recognizer; it does not accept NFR-01, NFR-02 or NFR-03.",
)
# Provisional acceptance targets of docs/evaluation-splits-v1.md, Section 2 (SoW Table 12):
# macro-F1 per comparison (NFR-01) and the lowest per-class F1, given for held-out day only
# (NFR-02). NFR-03 asks for a positive difference from the threshold on each comparison.
MACRO_F1_TARGETS = {splits.HELD_OUT_DAY: 0.70, splits.HELD_OUT_PARTICIPANT: 0.60,
                    splits.HELD_OUT_ROOM: 0.50}
LOWEST_F1_TARGETS = {splits.HELD_OUT_DAY: 0.40}
# Why sessions are in no fold (splits.EXCLUDED_REASONS), as the notes say it.
LEFT_OUT = {"continuous_no_gesture": "continuous recordings",
            "final_demo": "in the final demonstration room",
            "one_recording_day": "in a room with one recording day"}
LOWEST_F1_NOTE = ("Lowest per-class F1 of a recognizer with several seeds: the pooled table first "
                  "averages the F1 of each class over the seeds and then takes the lowest class "
                  "(seed-averaged); the fold tables take the lowest class F1 of any single seed "
                  "(worst seed), so they can be lower for the same predictions.")
REACHED, BELOW, NOT_MEASURED = "reached", "below target", "not measured"
METRIC_DEFINITION = (
    "Unit: one window per trial (GES-87 default). Per-class precision, recall and F1 from the "
    "confusion matrix (zero_division=0). Macro-F1: unweighted mean of the per-class F1 over "
    "push, slow_wave, fast_wave and no_gesture; a class with no true and no predicted window "
    "counts as 0 (NFR-01). Difference: macro-F1 of the model minus that of the threshold "
    "reference on the same test windows (NFR-03). Pooled values: from the test predictions of "
    "all folds together, each test session once. Several seeds: the mean over the seeds, with "
    "the sample SD (ddof=1); the pooled lowest per-class F1 (NFR-02) is the lowest of the "
    f"seed-mean F1 values of the classes. 95 % confidence intervals: {metrics.N_RESAMPLES} "
    "resamples of complete test sessions with replacement from the pooled set, percentile "
    f"interval, random seed {metrics.BOOTSTRAP_SEED}; each resample takes the same sessions for "
    "a model and the threshold reference, and the mean over the seeds. With few test sessions "
    "the interval is approximate and can be too narrow.")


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
        "comparison": f.comparison,
        "held_out": f.held_out,
        "train_ids": list(f.train_ids),
        "validation_ids": list(f.validation_ids),
        "validation_use": f.validation_use,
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
    return {"comparison": fold.comparison, "held_out": fold.held_out,
            "train_ids": list(fold.train_ids), "validation_ids": list(fold.validation_ids),
            "test_ids": list(fold.test_ids),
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


def _interval(i):
    return {"low": i.low, "high": i.high, "not_available": i.reason}


def _pooled(c):
    """Per model the pooled scores as a dict; empty when no fold gave a result."""
    out = {}
    for name, m in c.pooled.items():
        pc = m.scores.per_class
        out[name] = {
            "macro_f1": _summary(m.scores.macro_f1), "ci95": _interval(m.scores.interval),
            "precision": pc.precision, "recall": pc.recall, "f1": pc.f1,
            "lowest_f1": pc.lowest_f1, "lowest_class": pc.lowest_class,
            "difference": None if m.difference is None else {
                "value": m.difference.value, "ci95": _interval(m.difference.interval)},
            "seeds": [{"seed": seed, "macro_f1": s.macro_f1, "precision": s.precision,
                       "recall": s.recall, "f1": s.f1, "lowest_f1": s.lowest_f1,
                       "lowest_class": s.lowest_class}
                      for seed, s in zip(c.seeds[name], m.scores.seeds)],
            "confusion": _matrix(m.scores.confusion),
            "folds": len(c.folds), "test_sessions": m.scores.n_sessions}
    return out


def _status(value, interval, meets, target):
    """(status, reason) of a pooled value. `meets(x)` says whether x is on the right side of the
    target. "reached" needs the value and the whole confidence interval there; a value that is
    there without an interval to support it is not measured."""
    if not meets(value):
        return BELOW, f"the pooled value is not {target}"
    if not interval.available:
        return NOT_MEASURED, f"the pooled value is {target}, but {interval.reason}"
    if not meets(interval.low):
        return NOT_MEASURED, (f"the pooled value is {target}, but the 95 % confidence interval "
                              "is not")
    return REACHED, f"the pooled value and its 95 % confidence interval are {target}"


def target_rows(comparison):
    """The pooled values of every model against the targets of its comparison, as a list of
    {"requirement", "model", "measure", "target", "value", "status", "reason"}.

    Without a fold result, or when a fold gave no result (the pooled predictions then do not
    cover the comparison), every status is "not measured".
    """
    name, rows = comparison.comparison, []

    def add(requirement, model, measure, target, value, status_of):
        if not comparison.folds:
            status = NOT_MEASURED, "no fold gave a result"
        elif value is None:
            status = NOT_MEASURED, "the threshold reference is not run"
        elif comparison.rejected:
            status = NOT_MEASURED, (f"{len(comparison.rejected)} of the folds gave no result, so "
                                    "the pooled predictions do not cover the comparison")
        else:
            status = status_of()
        rows.append({"requirement": requirement, "model": model, "measure": measure,
                     "target": target, "value": value, "status": status[0],
                     "reason": status[1]})

    macro, lowest = MACRO_F1_TARGETS[name], LOWEST_F1_TARGETS.get(name)
    for model in comparison.models:
        m = comparison.pooled.get(model)
        text = f">= {macro:.2f}"
        add("NFR-01", model, "macro-F1", text, m and m.scores.macro_f1.mean,
            lambda: _status(m.scores.macro_f1.mean, m.scores.interval, lambda x: x >= macro,
                            text))
        if lowest is not None:
            value = m and m.scores.per_class.lowest_f1
            low_text = f">= {lowest:.2f}"
            add("NFR-02", model, "lowest per-class F1", low_text, value,
                lambda: (REACHED, f"the pooled value is {low_text}; no confidence interval is "
                                  "defined for NFR-02")
                if value >= lowest else (BELOW, f"the pooled value is not {low_text}"))
        if model != REFERENCE:
            d = m and m.difference
            add("NFR-03", model, "difference from threshold", "> 0", d and d.value,
                lambda: _status(d.value, d.interval, lambda x: x > 0, "> 0"))
    return rows


def _count(n, noun):
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _share(part, total):
    return f"{part} of {total} test sessions ({100 * part / total:.0f} %)"


def derived_notes(comparison):
    """Notes on one comparison worked out from its sessions (Comparison.facts): counts only, no
    participant or room codes."""
    facts, notes = comparison.facts, []
    if comparison.folds or comparison.rejected:
        n_left_out = sum(comparison.left_out.values())
        why = "; ".join(f"{n} {LEFT_OUT[reason]}"
                        for reason, n in sorted(comparison.left_out.items()))
        notes.append(f"Sessions left out of this comparison: {n_left_out} of "
                     f"{len(comparison.session_ids)}{f' ({why})' if why else ''}.")
    if facts.folds:
        used = ("; they were added to training (GES-98, recorded deviation from Section 3)"
                if facts.folds_with_validation else "")
        total = sum(facts.test_sessions)
        notes += [
            f"Validation: {facts.folds_with_validation} of {facts.folds} folds had validation "
            f"sessions{used}.",
            f"Rooms: {_count(facts.rooms, 'room')}, {_count(facts.folds, 'fold')}; test "
            f"sessions per fold: {', '.join(map(str, facts.test_sessions))}.",
            f"Participants and rooms: {_count(facts.pairs, 'distinct (participant, room) pair')} "
            f"from {_count(facts.participants, 'participant')} and "
            f"{_count(facts.rooms, 'room')}."]
        if comparison.comparison == splits.HELD_OUT_PARTICIPANT:
            notes.append(f"Overlap: {_share(facts.shared, total)} are in a room that is also on "
                         "the training side of their fold. The result of the others includes the "
                         "room difference as well as the participant difference.")
        elif comparison.comparison == splits.HELD_OUT_ROOM:
            notes.append(f"Overlap: {_share(facts.shared, total)} are of a participant who is "
                         "also on the training side of their fold. The result of the others "
                         "includes the participant difference as well as the room difference.")
        scored = next(iter(comparison.pooled.values())).scores.n_sessions
        if scored < total:
            notes.append(f"{total - scored} of {total} test sessions have no usable window and "
                         "are not in the pooled predictions.")
    if comparison.rejected:
        notes.append(f"{len(comparison.rejected)} of "
                     f"{len(comparison.folds) + len(comparison.rejected)} folds gave no result "
                     "and are not in the pooled predictions.")
    return notes


def _comparison(c):
    return {
        "pooled": _pooled(c),
        "targets": target_rows(c),
        "folds": [_fold(f) for f in c.folds],
        "rejected": [_rejected(r) for r in c.rejected],
        "session_table": session_table(c),
        "notes": derived_notes(c) + list(c.notes),
    }


def report_dict(comparisons):
    """The Comparisons of one run (compare_all) as a JSON-ready dict (Section 6).

    What they share (versions, models, seeds, fixed notes) is at the top; "comparisons" holds
    the results of each comparison under its name (splits.COMPARISONS), in the order run.
    """
    first = comparisons[0]
    return {
        "issue": "GES-105",
        "dataset_version": first.dataset_version,
        "content_sha256": first.content_sha256,
        "code_commit": splits.code_commit(),
        "settings_page": SETTINGS_PAGE,
        "schema_versions": list(first.schema_versions),
        "models": list(first.models),
        "seeds": {m: list(s) for m, s in first.seeds.items()},
        "libraries": library_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "class_labels": list(CLASS_LABELS),
        "metric_definition": METRIC_DEFINITION,
        "bootstrap": {"resamples": metrics.N_RESAMPLES, "seed": metrics.BOOTSTRAP_SEED,
                      "confidence": metrics.CONFIDENCE, "unit": "complete test session",
                      "interval": "percentile"},
        "notes": list(FIXED_NOTES),
        # The number of each session in the summary: by start time, as in the summary of the
        # dataset version.
        "session_numbers": {sid: i for i, sid in enumerate(first.session_ids, start=1)},
        "comparisons": {c.comparison: _comparison(c) for c in comparisons},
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
    """A Markdown summary of report_dict(...), for the repository or a Confluence page: the
    versions and notes, then one section per comparison. Sessions and folds are numbered: no
    session ids, dates or participant and room codes."""
    out = ["# Recognizer comparison (GES-105)", "",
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
    out += ["- Sessions are numbered by start time, as in the summary of the dataset version, and "
            "folds in the order of the JSON result. The session ids and codes are only in the "
            "JSON result, which stays in the private folder."]
    out += ["", "## Metric definition", "", report["metric_definition"]]

    for name, comparison in report["comparisons"].items():
        out += _comparison_lines(name, comparison, report["session_numbers"])
    return "\n".join(out) + "\n"


def _with_ci(value, ci, signed=False):
    if ci["not_available"]:
        return f"{_num(value, signed)} [not available]"
    return f"{_num(value, signed)} [{_num(ci['low'], signed)}, {_num(ci['high'], signed)}]"


def _pooled_lines(comparison):
    """The pooled scores of all folds, and the targets next to them."""
    pooled = comparison["pooled"]
    out = ["", "### Pooled result of all folds", ""]
    if not pooled:
        out += ["No fold gave a result."]
    else:
        out += _table(["Recognizer", "Macro-F1 [95 % CI]",
                       "Lowest per-class F1 (seed-averaged)",
                       "Difference from threshold [95 % CI]", "Folds", "Test sessions"],
                      [[name, _with_ci(m["macro_f1"]["mean"], m["ci95"]),
                        f"{_num(m['lowest_f1'])} ({m['lowest_class']})",
                        "-" if m["difference"] is None else
                        _with_ci(m["difference"]["value"], m["difference"]["ci95"], signed=True),
                        m["folds"], m["test_sessions"]] for name, m in pooled.items()])
        if any(len(m["seeds"]) > 1 for m in pooled.values()):
            out += ["", LOWEST_F1_NOTE]
        reasons = {m["ci95"]["not_available"] for m in pooled.values()} - {None}
        out += ["", *(f"Confidence interval not available: {r}." for r in sorted(reasons))]
        out += [""] if reasons else []
        out += _table(["Recognizer", *(f"{score} {c}" for c in CLASS_LABELS
                                       for score in ("P", "R", "F1"))],
                      [[name, *(_num(m[score][c]) for c in CLASS_LABELS
                                for score in ("precision", "recall", "f1"))]
                       for name, m in pooled.items()])
        for name, m in pooled.items():
            if len(m["seeds"]) > 1:
                out += ["", f"Pooled macro-F1 of {name} per seed: " + ", ".join(
                    f"seed {s['seed']} {_num(s['macro_f1'])}" for s in m["seeds"])
                    + f" (SD {_num(m['macro_f1']['sd'])})."]
    out += ["", "### Targets", ""]
    out += _table(["Requirement", "Recognizer", "Measure", "Target", "Pooled value", "Status",
                   "Reason"],
                  [[r["requirement"], r["model"], r["measure"], r["target"],
                    _num(r["value"], signed=r["requirement"] == "NFR-03"), r["status"],
                    r["reason"]] for r in comparison["targets"]])
    if pooled:
        out += ["", "### Pooled confusion matrices", "", POOLED_LABEL]
        for name, m in pooled.items():
            out += ["", f"{name}:", "", *_confusion_lines(m["confusion"])]
    return out


def _comparison_lines(comparison_name, comparison, numbers):
    """The section of one comparison; `numbers` maps the session ids to the printed numbers."""
    def listed(ids):
        return ", ".join(map(str, sorted(numbers[sid] for sid in ids)))

    title = comparison_name.replace("_", " ").capitalize().replace("Held out", "Held-out")
    out = ["", f"## {title}"]
    if comparison["notes"]:
        out += ["", *(f"- {note}" for note in comparison["notes"])]

    out += _pooled_lines(comparison)

    for number, fold in enumerate(comparison["folds"], start=1):
        validation = fold["validation_use"]
        if fold["validation_ids"]:
            validation = f"{listed(fold['validation_ids'])}; {validation}"
        out += ["", f"### Fold {number}", "",
                f"- Training sessions: {listed(fold['train_ids'])}",
                f"- Validation sessions: {validation}",
                f"- Test sessions: {listed(fold['test_ids'])}",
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
                       "Lowest per-class F1 (worst seed)", "Difference from threshold"], rows)
        out += [""]
        out += _table(["Model", *(f"F1 {c}" for c in CLASS_LABELS)],
                      [[name, *(_num(_mean_f1(m["seeds"], c)) for c in CLASS_LABELS)]
                       for name, m in fold["models"].items()])
        for name, m in fold["models"].items():
            seeds = "all seeds added up" if m["macro_f1"]["n"] > 1 else "one seed"
            out += ["", f"Confusion matrix, {name} ({seeds}):", ""]
            out += _confusion_lines(m["summed_confusion"])

    fold_of = {sid: number for number, fold in enumerate(comparison["folds"], start=1)
               for sid in fold["test_ids"]}
    out += ["", "### Per test session", ""]
    for name, entry in comparison["session_table"].items():
        out += [f"#### {name}", ""]
        out += _table(["Test session", "Fold", "Macro-F1 (seed mean)", "SD"],
                      [[numbers[r["session_id"]], fold_of[r["session_id"]],
                        _num(r["macro_f1"]), _num(r["sd"])]
                       for r in entry["sessions"]])
        sp = entry["spread"]
        out += ["", "No test session." if sp is None else
                f"Lowest {_num(sp['lowest'])} (session {numbers[sp['lowest_session']]}), highest "
                f"{_num(sp['highest'])} (session {numbers[sp['highest_session']]}), spread "
                f"{_num(sp['spread'])}.",
                ""]

    out += ["### Rejected folds", ""]
    if not comparison["rejected"]:
        out += ["None."]
    for number, r in enumerate(comparison["rejected"], start=1):
        out += [f"- Rejected fold {number}: no result"]
        # The messages of checks 1 to 7 name sessions and codes; that of check 0 does not.
        out += list(dict.fromkeys(
            f"  - check 0: {f['message']}" if f["check"] == 0 else
            f"  - check {f['check']} failed (the message is in the JSON result)"
            for f in r["failures"]))
    return out
