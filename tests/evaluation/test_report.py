"""GES-90, GES-105: the comparison report and the command line, on synthetic sessions with fake
recognizers and stand-ins for gestura.dataset.version and gestura.models.fixed (no torch)."""
import json
import os
import re
from dataclasses import replace
from importlib import metadata

import pytest

from compare_fakes import (Fake, add_session, constant_answer, install_fixed, install_version,
                           lookup, perfect_answer, session_json_path, version_sha256)
from gestura.evaluation import metrics, report, splits
from gestura.evaluation.compare import (NOTE_NO_REFERENCE, VALIDATION_ADDED, compare, compare_all,
                                        main)
from gestura.evaluation.report import (FIXED_NOTES, LEFT_OUT, LOWEST_F1_NOTE,
                                       LOWEST_F1_TARGETS, MACRO_F1_TARGETS, POOLED_LABEL,
                                       SETTINGS_PAGE, derived_notes,
                                       library_versions, report_dict, session_table,
                                       summary_markdown, target_rows)
from gestura.processing import load_windows
from gestura.processing.__main__ import REPO_ROOT

LABELS = ["push", "slow_wave", "fast_wave", "no_gesture"]


@pytest.fixture(scope="module", autouse=True)
def dataset_versions():
    """The stand-in gestura.dataset.version: a version holds every session under the root,
    unless a test installs its own."""
    with pytest.MonkeyPatch.context() as mp:
        yield install_version(mp)


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    """Two self-recorded participants, 2 trials per class each. Returns (root, ids, answers):
    the threshold fake is right on every window of P1's session and says no_gesture on P2's;
    the cnn fake is right with an even seed and says no_gesture with an odd one."""
    root = tmp_path_factory.mktemp("report")
    ids = {"P1": add_session(root, "P1", 0), "P2": add_session(root, "P2", 1)}
    windows = load_windows(str(root))
    table, perfect = lookup(windows), perfect_answer(windows)

    def threshold(X):
        return [table[x.tobytes()][0] if table[x.tobytes()][1] == ids["P1"] else "no_gesture"
                for x in X]

    return str(root), ids, {"threshold": threshold, "perfect": perfect}


def fake_make(answers):
    def make(model, rate_hz, seed, **kwargs):
        if model == "cnn":
            return Fake(answers["perfect"] if seed % 2 == 0 else constant_answer)
        return Fake(answers[model] if model in answers else constant_answer)
    return make


@pytest.fixture(scope="module")
def result(two):
    root, _, answers = two
    return compare(root, "csi-test", make=fake_make(answers), models=("threshold", "cnn"))


@pytest.fixture
def commit(monkeypatch):
    monkeypatch.setattr(splits, "code_commit", lambda: "abc123-dirty")
    return "abc123-dirty"


def test_report_dict_holds_the_versions_and_the_fold_scores(two, result, commit):
    root, ids, _ = two
    with open(session_json_path(root, ids["P1"]), encoding="utf-8") as f:
        schema_version = json.load(f)["schema_version"]
    data = report_dict([result])
    json.dumps(data)  # JSON-ready
    assert data["issue"] == "GES-105"
    assert data["session_numbers"] == {ids["P1"]: 1, ids["P2"]: 2}
    assert data["dataset_version"] == "csi-test"
    assert data["content_sha256"] == version_sha256("csi-test")
    assert data["code_commit"] == "abc123-dirty"
    assert data["settings_page"] == SETTINGS_PAGE == "Sprint 5 Fixed Model Settings"
    assert data["schema_versions"] == [schema_version]
    assert data["models"] == ["threshold", "cnn"]
    assert data["seeds"] == {"threshold": [0], "cnn": [0, 1, 2, 3, 4]}
    assert data["class_labels"] == LABELS
    assert list(data["comparisons"]) == ["held_out_participant"]
    part = data["comparisons"]["held_out_participant"]
    assert [f["held_out"] for f in part["folds"]] == ["P1", "P2"]
    p1, p2 = part["folds"]
    assert p1["comparison"] == "held_out_participant"
    assert p1["validation_ids"] == [] and p1["validation_use"] == "none"
    assert p1["train_ids"] == [ids["P2"]] and p1["test_ids"] == [ids["P1"]]
    # P1 fold: threshold right everywhere (1.0); cnn seeds 1.0 / 0.1, mean 0.64.
    assert p1["models"]["threshold"]["macro_f1"] == {"mean": 1.0, "sd": None, "n": 1}
    assert p1["models"]["cnn"]["macro_f1"]["mean"] == pytest.approx(0.64)
    assert p1["models"]["cnn"]["macro_f1"]["sd"] == pytest.approx(0.4929503, abs=1e-7)
    assert p1["differences"] == pytest.approx({"cnn": -0.36})
    # P2 fold: threshold all no_gesture (0.1).
    assert p2["models"]["threshold"]["macro_f1"]["mean"] == pytest.approx(0.1)
    assert p2["differences"] == pytest.approx({"cnn": 0.54})
    seeds = p2["models"]["cnn"]["seeds"]
    assert [s["seed"] for s in seeds] == [0, 1, 2, 3, 4]
    assert seeds[0]["f1"] == {c: 1.0 for c in LABELS}
    assert seeds[1]["f1"] == pytest.approx({"push": 0, "slow_wave": 0, "fast_wave": 0,
                                            "no_gesture": 0.4})
    assert seeds[1]["precision"]["no_gesture"] == pytest.approx(0.25)
    assert seeds[1]["recall"]["no_gesture"] == 1.0
    assert seeds[1]["lowest_f1"] == 0.0 and seeds[1]["lowest_class"] == "push"
    assert seeds[1]["confusion"] == [[0, 0, 0, 2], [0, 0, 0, 2], [0, 0, 0, 2], [0, 0, 0, 2]]
    assert p2["models"]["cnn"]["summed_confusion"] == [[6, 0, 0, 4], [0, 6, 0, 4],
                                                       [0, 0, 6, 4], [0, 0, 0, 10]]
    assert p2["skipped"] == {r: 0 for r in p2["skipped"]}
    assert p2["test_windows"] == {c: 2 for c in LABELS}
    assert part["rejected"] == []


def test_session_table_and_spread(two, result):
    _, ids, _ = two
    table = session_table(result)
    rows = table["threshold"]["sessions"]
    assert [(r["session_id"], r["held_out"], r["sd"], r["n"]) for r in rows] == [
        (ids["P1"], "P1", None, 1), (ids["P2"], "P2", None, 1)]
    assert [r["macro_f1"] for r in rows] == pytest.approx([1.0, 0.1])
    assert table["threshold"]["spread"] == pytest.approx(
        {"lowest": 0.1, "lowest_session": ids["P2"], "highest": 1.0,
         "highest_session": ids["P1"], "spread": 0.9})
    cnn = table["cnn"]
    assert [r["macro_f1"] for r in cnn["sessions"]] == pytest.approx([0.64, 0.64])
    assert all(r["n"] == 5 for r in cnn["sessions"])
    # A tie: the session id that sorts first is named for both.
    assert cnn["spread"] == pytest.approx(
        {"lowest": 0.64, "lowest_session": ids["P1"], "highest": 0.64,
         "highest_session": ids["P1"], "spread": 0.0})


def test_pooled_scores_in_the_dict(result, commit):
    data = report_dict([result])
    assert data["bootstrap"] == {"resamples": 2000, "seed": 0, "confidence": 0.95,
                                 "unit": "complete test session", "interval": "percentile"}
    pooled = data["comparisons"]["held_out_participant"]["pooled"]
    threshold, cnn = pooled["threshold"], pooled["cnn"]
    # threshold: diagonal on P1's session, a no_gesture column on P2's. F1 of a gesture 2/3, of
    # no_gesture 2 * 4 / (4 + 10) = 4/7.
    assert threshold["confusion"] == [[2, 0, 0, 2], [0, 2, 0, 2], [0, 0, 2, 2], [0, 0, 0, 4]]
    value = (2 + 4 / 7) / 4
    assert threshold["macro_f1"]["mean"] == pytest.approx(value)
    assert threshold["lowest_f1"] == pytest.approx(4 / 7)
    assert threshold["lowest_class"] == "no_gesture"
    assert threshold["difference"] is None
    # Resamples: P1's session twice 1.0, P2's twice 0.1.
    assert threshold["ci95"] == {"low": pytest.approx(0.1), "high": pytest.approx(1.0),
                                 "not_available": None}
    # cnn: even seeds right everywhere, odd seeds 0.1; the matrix adds up folds and seeds.
    assert cnn["confusion"] == [[12, 0, 0, 8], [0, 12, 0, 8], [0, 0, 12, 8], [0, 0, 0, 20]]
    assert [s["macro_f1"] for s in cnn["seeds"]] == pytest.approx([1.0, 0.1, 1.0, 0.1, 1.0])
    assert cnn["macro_f1"]["mean"] == pytest.approx(0.64)
    assert cnn["difference"]["value"] == pytest.approx(0.64 - value)
    # Paired: 0.64 - 1.0 with P1's session twice, 0.64 - 0.1 with P2's.
    assert cnn["difference"]["ci95"]["low"] == pytest.approx(-0.36)
    assert cnn["difference"]["ci95"]["high"] == pytest.approx(0.54)
    assert cnn["folds"] == 2 and cnn["test_sessions"] == 2


def test_one_test_session_is_reported_without_an_interval(recorded, commit):
    result = compare(recorded, "csi-test", make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold", "cnn"))
    data = report_dict([result])
    pooled = data["comparisons"]["held_out_participant"]["pooled"]
    for ci in (pooled["threshold"]["ci95"], pooled["cnn"]["difference"]["ci95"]):
        assert ci == {"low": None, "high": None, "not_available": metrics.ONE_SESSION}
    summary = summary_markdown(data)
    assert "| cnn | 0.062 [not available] |" in summary
    assert "| +0.000 [not available] | 1 | 1 |" in summary
    assert f"Confidence interval not available: {metrics.ONE_SESSION}." in summary


# -- targets ----------------------------------------------------------------------------------
def test_the_targets_are_those_of_the_protocol():
    with open(os.path.join(REPO_ROOT, "docs", "evaluation-splits-v1.md"), encoding="utf-8") as f:
        text = f.read()
    macro, lowest = {}, {}
    for name in splits.COMPARISONS:
        title = name.replace("_", " ").replace("held out", "Held-out")
        (section,) = re.findall(rf"^### 2\.\d {title}\n(.*?)^### ", text, re.M | re.S)
        (line,) = re.findall(r"^- \*\*Target:\*\* (.*)$", section, re.M)
        macro[name] = float(re.search(r"macro-F1 \u2265 ([\d.]+\d)", line).group(1))
        if m := re.search(r"lowest per-class F1 \u2265 ([\d.]+\d)", line):
            lowest[name] = float(m.group(1))
    assert macro == MACRO_F1_TARGETS and lowest == LOWEST_F1_TARGETS


def with_pooled(result, comparison, macro_f1, interval, lowest_f1=0.5, diff=0.1,
                diff_interval=metrics.Interval(0.05, 0.15)):
    """`result` as a `comparison` in which the cnn has these pooled values."""
    cnn = result.pooled["cnn"]
    scores = replace(cnn.scores, macro_f1=metrics.SeedSummary(macro_f1, None, 1),
                     interval=interval,
                     per_class=replace(cnn.scores.per_class, lowest_f1=lowest_f1))
    cnn = replace(cnn, scores=scores,
                  difference=metrics.PooledDifference(diff, diff_interval))
    return replace(result, comparison=comparison, pooled={**result.pooled, "cnn": cnn})


def statuses(comparison):
    return {r["requirement"]: r["status"] for r in target_rows(comparison) if r["model"] == "cnn"}


def test_target_status_needs_the_value_and_the_interval(result):
    Interval, day = metrics.Interval, "held_out_day"
    good = with_pooled(result, day, 0.8, Interval(0.71, 0.9))
    assert statuses(good) == {"NFR-01": "reached", "NFR-02": "reached", "NFR-03": "reached"}
    # The value is there, the interval is not: never "reached".
    wide = with_pooled(result, day, 0.8, Interval(0.69, 0.9), diff_interval=Interval(-0.01, 0.2))
    assert statuses(wide)["NFR-01"] == statuses(wide)["NFR-03"] == "not measured"
    none = Interval(None, None, metrics.ONE_SESSION)
    one = with_pooled(result, day, 0.8, none, diff_interval=none)
    assert statuses(one)["NFR-01"] == statuses(one)["NFR-03"] == "not measured"
    assert any(metrics.ONE_SESSION in r["reason"] for r in target_rows(one))
    # Below, also when the interval reaches the target; no difference is not a positive one.
    low = with_pooled(result, day, 0.69, Interval(0.5, 0.9), lowest_f1=0.39, diff=0.0,
                      diff_interval=Interval(-0.1, 0.1))
    assert set(statuses(low).values()) == {"below target"}
    # NFR-02 has a target for held-out day only; the macro-F1 target depends on the comparison.
    room = with_pooled(result, "held_out_room", 0.55, Interval(0.51, 0.6))
    assert statuses(room) == {"NFR-01": "reached", "NFR-03": "reached"}
    participant = with_pooled(result, "held_out_participant", 0.55, Interval(0.51, 0.6))
    assert statuses(participant)["NFR-01"] == "below target"


def test_targets_are_not_measured_without_all_folds_or_without_the_reference(two, result,
                                                                             recorded):
    good = with_pooled(result, "held_out_day", 0.8, metrics.Interval(0.71, 0.9))
    assert set(statuses(replace(good, folds=(), pooled={})).values()) == {"not measured"}
    partial = compare(recorded, "csi-test", models=("threshold",),
                      make=lambda model, rate_hz, seed: Fake(constant_answer))
    assert set(statuses(replace(good, rejected=partial.rejected)).values()) == {"not measured"}
    root, _, answers = two
    alone = compare(root, "csi-test", make=fake_make(answers), models=("cnn",))
    assert statuses(alone)["NFR-03"] == "not measured"


# -- notes ------------------------------------------------------------------------------------
def test_fixed_notes_are_always_written(result, commit):
    joined = " ".join(FIXED_NOTES)
    for text in ("FR-25", "Sprint 7", "GES-98", "fixed in advance", SETTINGS_PAGE,
                 "does not accept NFR-01, NFR-02 or NFR-03"):
        assert text in joined
    data = report_dict([result])
    assert data["notes"] == list(FIXED_NOTES)
    summary = summary_markdown(data)
    assert all(note in summary for note in FIXED_NOTES)


def test_derived_notes_come_from_the_sessions(two, result, recorded):
    # P1 and P2 in one room, one session each: no validation, every test room also in training.
    assert derived_notes(result) == [
        "Sessions left out of this comparison: 0 of 2.",
        "Validation: 0 of 2 folds had validation sessions.",
        "Rooms: 1 room, 2 folds; test sessions per fold: 1, 1.",
        "Participants and rooms: 2 distinct (participant, room) pairs from 2 participants and 1 "
        "room.",
        "Overlap: 2 of 2 test sessions (100 %) are in a room that is also on the training side "
        "of their fold. The result of the others includes the room difference as well as the "
        "participant difference."]
    facts = replace(result.facts, folds_with_validation=2, shared=1)
    notes = derived_notes(replace(result, comparison="held_out_room", facts=facts))
    assert notes[1] == ("Validation: 2 of 2 folds had validation sessions; they were added to "
                        "training (GES-98, recorded deviation from Section 3).")
    assert notes[4].startswith("Overlap: 1 of 2 test sessions (50 %) are of a participant who is")
    assert len(derived_notes(replace(result, comparison="held_out_day"))) == 4
    partial = compare(recorded, "csi-test", models=("threshold",),
                      make=lambda model, rate_hz, seed: Fake(constant_answer))
    assert derived_notes(partial)[-1] == (
        "1 of 2 folds gave no result and are not in the pooled predictions.")


def test_the_sessions_left_out_are_counted_with_the_reason(result, commit):
    assert set(LEFT_OUT) == set(splits.EXCLUDED_REASONS) - {"held_out_recorder"}
    day = replace(result, comparison="held_out_day", session_ids=result.session_ids + ("x",) * 6,
                  left_out={"one_recording_day": 1, "continuous_no_gesture": 5})
    line = ("Sessions left out of this comparison: 6 of 8 (5 continuous recordings; 1 in a room "
            "with one recording day).")
    assert derived_notes(day)[0] == line
    assert f"- {line}" in summary_markdown(report_dict([day]))


def test_the_two_lowest_f1_values_are_labelled_and_explained(two, result, commit):
    summary = summary_markdown(report_dict([result]))
    pooled, folds = summary.split("### Fold 1")
    assert "Lowest per-class F1 (seed-averaged)" in pooled and LOWEST_F1_NOTE in pooled
    assert "Lowest per-class F1 (worst seed)" in folds
    assert "seed-averaged" not in folds and "Lowest per-class F1 (worst seed)" not in pooled
    # The cnn: 0.600 seed-averaged in the pooled table, 0.000 for the worst seed in each fold.
    assert "| 0.600 (push) |" in pooled and folds.count("| 0.493 | 0.000 (push) |") == 2
    # Only one seed: both tables agree and need no explanation.
    root, _, answers = two
    one = compare(root, "csi-test", make=fake_make(answers), models=("threshold",))
    assert LOWEST_F1_NOTE not in summary_markdown(report_dict([one]))


def test_comparison_notes_follow_the_fixed_notes(two, commit):
    root, _, answers = two
    data = report_dict([compare(root, "csi-test", make=fake_make(answers), models=("cnn",))])
    part = data["comparisons"]["held_out_participant"]
    assert data["notes"] == list(FIXED_NOTES)
    assert part["notes"][:-1] and part["notes"][-1] == NOTE_NO_REFERENCE
    assert f"- {NOTE_NO_REFERENCE}" in summary_markdown(data)
    assert all(f["differences"] == {} for f in part["folds"])


def test_library_versions_without_torch(monkeypatch):
    installed = {"numpy": "2.0.0", "scikit-learn": "1.9.1"}

    def version(name):
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(report.metadata, "version", version)
    assert library_versions() == {"numpy": "2.0.0", "scikit-learn": "1.9.1"}
    installed.update({"torch": "2.15.0", "mantis-tsfm": "1.1.0"})
    assert library_versions() == {"numpy": "2.0.0", "scikit-learn": "1.9.1",
                                  "torch": "2.15.0", "mantis-tsfm": "1.1.0"}
    del installed["numpy"]
    assert library_versions()["numpy"] == "not installed"


def test_python_and_platform_next_to_the_libraries(result, commit, monkeypatch):
    installed = {"numpy": "2.0.0", "scikit-learn": "1.9.1"}

    def version(name):
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(report.metadata, "version", version)
    monkeypatch.setattr(report.platform, "python_version", lambda: "3.13.1")
    monkeypatch.setattr(report.platform, "platform", lambda: "Linux-6.8.0-x86_64-with-glibc2.39")
    data = report_dict([result])
    assert data["libraries"] == installed
    assert data["python"] == "3.13.1"
    assert data["platform"] == "Linux-6.8.0-x86_64-with-glibc2.39"
    assert ("- Libraries: numpy 2.0.0, scikit-learn 1.9.1, Python 3.13.1, "
            "platform Linux-6.8.0-x86_64-with-glibc2.39") in summary_markdown(data).splitlines()


def test_summary_has_the_same_tables(two, result, commit):
    _, ids, _ = two
    summary = summary_markdown(report_dict([result]))
    summary.encode("ascii")  # pastes and prints anywhere
    for text in ("# Recognizer comparison (GES-105)", "## Held-out participant",
                 "- Validation sessions: none",
                 "- Dataset version: csi-test",
                 f"- Content SHA-256: {version_sha256('csi-test')}",
                 "- Code commit: abc123-dirty",
                 "- Models and seeds: threshold 0; cnn 0, 1, 2, 3, 4",
                 "### Fold 1", "### Fold 2",
                 "- Training sessions: 2", "- Test sessions: 1",
                 "### Pooled result of all folds",
                 "| threshold | 0.643 [0.100, 1.000] | 0.571 (no_gesture) | - | 2 | 2 |",
                 "| cnn | 0.640 [0.640, 0.640] | 0.600 (push) | -0.003 [-0.360, +0.540] | 2 | 2 |",
                 "Pooled macro-F1 of cnn per seed: seed 0 1.000, seed 1 0.100, ",
                 "| NFR-01 | threshold | macro-F1 | >= 0.60 | 0.643 | not measured |",
                 "| NFR-01 | cnn | macro-F1 | >= 0.60 | 0.640 | reached |",
                 "| NFR-03 | cnn | difference from threshold | > 0 | -0.003 | below target |",
                 "- Test windows left out: none",
                 "| threshold | 1 | 1.000 | - | 1.000 (push) | - |",
                 "| cnn | 5 | 0.640 | 0.493 | 0.000 (push) | -0.360 |",
                 "| cnn | 5 | 0.640 | 0.493 | 0.000 (push) | +0.540 |",
                 "Confusion matrix, cnn (all seeds added up):",
                 "| no_gesture | 0 | 0 | 0 | 10 |",
                 "| 2 | 2 | 0.100 | - |",
                 "Lowest 0.100 (session 2), highest 1.000 (session 1), spread 0.900.",
                 "### Pooled confusion matrices", POOLED_LABEL,
                 "| no_gesture | 0 | 0 | 0 | 20 |",
                 "### Rejected folds", "None."):
        assert text in summary, text


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """P1 recorded by P2 in the room, with trial 4 (no_gesture) losing 40 % of its ids; P2
    self-recorded. Holding out P2 leaves no training session (recorder rule)."""
    root = tmp_path_factory.mktemp("recorded")
    add_session(root, "P1", 0, recorder="P2", drop_in_trials=[4])
    add_session(root, "P2", 1)
    return str(root)


def test_rejected_folds_and_skipped_windows_in_the_report(recorded, commit):
    result = compare(recorded, "csi-test", make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    data = report_dict([result])
    (rejected,) = data["comparisons"]["held_out_participant"]["rejected"]
    assert rejected["comparison"] == "held_out_participant"
    assert rejected["held_out"] == "P2"
    assert rejected["failures"] == [{"check": 0,
                                     "message": "the fold is not usable: no training sessions"}]
    assert rejected["excluded"][0]["reason"] == "held_out_recorder"
    summary = summary_markdown(data)
    assert "- Rejected fold 1: no result" in summary
    assert "  - check 0: the fold is not usable: no training sessions" in summary
    assert "- Test windows left out: missing_ids 1" in summary


# -- command line ---------------------------------------------------------------------------
def test_command_line_prints_the_summary_and_writes_the_json(two, tmp_path, monkeypatch,
                                                             capsys, commit):
    root, ids, answers = two
    made = install_fixed(monkeypatch, {"threshold": answers["threshold"]})
    out = tmp_path / "comparison.json"
    assert main([root, "--dataset-version", "synthetic-v1", "--comparison", "participant",
                 "--models", "threshold,mantis", "--mantis-weights", "weights-folder",
                 "--out", str(out)]) == 0
    assert made == [("threshold", 0, None), ("mantis", 0, "weights-folder")] * 2
    printed = capsys.readouterr().out
    assert printed.startswith("# Recognizer comparison (GES-105)")
    assert f"saved {out}" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["dataset_version"] == "synthetic-v1"
    assert data["content_sha256"] == version_sha256("synthetic-v1")
    assert f"- Content SHA-256: {version_sha256('synthetic-v1')}" in printed
    assert data["models"] == ["threshold", "mantis"]
    (part,) = data["comparisons"].values()
    assert part["folds"][1]["differences"] == pytest.approx({"mantis": 0.0})


def test_command_line_exit_1_when_a_fold_is_rejected(recorded, monkeypatch, capsys):
    install_fixed(monkeypatch)
    assert main([recorded, "--dataset-version", "v", "--comparison", "participant",
                 "--models", "threshold"]) == 1
    assert "- Rejected fold 1: no result" in capsys.readouterr().out


@pytest.fixture(scope="module")
def rooms(tmp_path_factory):
    """P1, P2 and P3, each in an own room on three days, so that every comparison has a fold
    with validation sessions. Returns (root, {(participant, day): session_id})."""
    root = tmp_path_factory.mktemp("rooms")
    ids = {(p, day): add_session(root, p, day, room=f"R{i}", hour=9 + i,
                                 counts={"push": 1, "no_gesture": 1})
           for i, p in enumerate(("P1", "P2", "P3"), start=1) for day in range(3)}
    return str(root), ids


def test_command_line_runs_the_three_comparisons_by_default_and_keeps_them_apart(
        rooms, tmp_path, monkeypatch, capsys, commit):
    root, ids = rooms
    install_fixed(monkeypatch)
    out = tmp_path / "comparison.json"
    assert main([root, "--dataset-version", "v", "--models", "threshold",
                 "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    sections = [line for line in printed.splitlines() if line.startswith("## ")]
    assert sections == ["## Notes", "## Metric definition", "## Held-out participant",
                        "## Held-out day", "## Held-out room"]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert list(data["comparisons"]) == ["held_out_participant", "held_out_day",
                                         "held_out_room"]
    assert [[f["held_out"] for f in c["folds"]] for c in data["comparisons"].values()] == [
        ["P1", "P2", "P3"], ["R1 2026-12-03; R2 2026-12-03; R3 2026-12-03"],
        ["R1", "R2", "R3"]]
    for name, part in data["comparisons"].items():
        assert all(f["comparison"] == name for f in part["folds"])
        assert all(f["validation_use"] == VALIDATION_ADDED for f in part["folds"])
    (day,) = data["comparisons"]["held_out_day"]["folds"]
    assert sorted(day["validation_ids"]) == sorted(ids[p, 1] for p in ("P1", "P2", "P3"))
    numbers = sorted(data["session_numbers"][sid] for sid in day["validation_ids"])
    assert numbers == [4, 5, 6]  # by start time: the second day of the three
    assert f"- Validation sessions: 4, 5, 6; {VALIDATION_ADDED}" in printed
    # The summary can be committed: no session id, participant or room code, or date.
    body = printed.replace(f"saved {out}", "")
    assert not any(sid in body for sid in ids.values())
    assert not re.search(r"\b[PR]\d+\b|\b2026-\d\d-\d\d\b", body)


@pytest.mark.parametrize("option, title", [("participant", "## Held-out participant"),
                                           ("day", "## Held-out day"),
                                           ("room", "## Held-out room")])
def test_command_line_runs_one_comparison(rooms, monkeypatch, capsys, commit, option, title):
    install_fixed(monkeypatch)
    assert main([rooms[0], "--dataset-version", "v", "--comparison", option,
                 "--models", "threshold"]) == 0
    printed = capsys.readouterr().out
    assert [line for line in printed.splitlines() if line.startswith("## Held-out")] == [title]


def test_command_line_exit_1_when_one_of_the_comparisons_has_no_fold(tmp_path, monkeypatch,
                                                                     capsys, commit):
    install_fixed(monkeypatch)
    for i, p in enumerate(("P1", "P2"), start=1):  # two rooms with one day each
        add_session(tmp_path, p, i, room=f"R{i}", counts={"push": 1, "no_gesture": 1})
    argv = [str(tmp_path), "--dataset-version", "v", "--models", "threshold"]
    assert main(argv) == 1
    assert "- no fold: no room with cued trials on two recording days" in capsys.readouterr().out
    assert main(argv + ["--comparison", "room"]) == 0


def test_command_line_refuses_an_unknown_comparison(two, monkeypatch):
    install_fixed(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        main([two[0], "--dataset-version", "v", "--comparison", "week"])
    assert exc.value.code == 2


def test_command_line_exit_2_without_mantis_weights(two, monkeypatch, capsys):
    root, _, _ = two
    made = install_fixed(monkeypatch)
    assert main([root, "--dataset-version", "v"]) == 2
    assert "--mantis-weights" in capsys.readouterr().out
    assert made == []


def test_command_line_exit_2_when_the_version_does_not_match_the_files(two, monkeypatch,
                                                                      capsys):
    root, _, _ = two
    made = install_fixed(monkeypatch)
    install_version(monkeypatch, error="version csi-v1 does not match the files:\n"
                                       "  sessions/x/trials.csv: changed (SHA-256 differs)")
    assert main([root, "--dataset-version", "csi-v1", "--models", "threshold"]) == 2
    printed = capsys.readouterr().out
    assert printed.startswith("dataset version csi-v1: version csi-v1 does not match the files")
    assert "sessions/x/trials.csv: changed (SHA-256 differs)" in printed
    assert "# Recognizer comparison" not in printed
    assert made == []


def test_command_line_exit_2_without_sessions_or_with_a_broken_session(tmp_path, monkeypatch,
                                                                        capsys):
    made = install_fixed(monkeypatch)
    assert main([str(tmp_path / "missing"), "--dataset-version", "v",
                 "--models", "threshold"]) == 2
    assert main([str(tmp_path), "--dataset-version", "v", "--models", "threshold"]) == 2
    assert "no session found" in capsys.readouterr().out
    sid = add_session(tmp_path, "P1", 0, counts={"push": 1})
    path = session_json_path(tmp_path, sid)
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    del meta["participant_code"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    assert main([str(tmp_path), "--dataset-version", "v", "--models", "threshold"]) == 2
    assert "cannot load the sessions" in capsys.readouterr().out
    assert made == []


def test_command_line_requires_the_dataset_version(two, monkeypatch, capsys):
    root, _, _ = two
    install_fixed(monkeypatch)
    for argv in ([root, "--models", "threshold"],
                 [root, "--dataset-version", " ", "--models", "threshold"]):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
    assert "--dataset-version" in capsys.readouterr().err


def test_command_line_refuses_unknown_models(two, monkeypatch):
    root, _, _ = two
    install_fixed(monkeypatch)
    for models in ("threshold,svm", "threshold,threshold", ""):
        with pytest.raises(SystemExit) as exc:
            main([root, "--dataset-version", "v", "--models", models])
        assert exc.value.code == 2


def test_command_line_refuses_out_inside_the_repository(two, monkeypatch, capsys):
    root, _, _ = two
    made = install_fixed(monkeypatch)
    inside = os.path.join(REPO_ROOT, "comparison-test-output.json")
    with pytest.raises(SystemExit) as exc:
        main([root, "--dataset-version", "v", "--models", "threshold", "--out", inside])
    assert exc.value.code == 2
    assert "inside the repository" in capsys.readouterr().err
    assert not os.path.exists(inside)
    assert made == []
