"""GES-90, GES-105: the comparison runner, on synthetic sessions with fake recognizers and stand-ins
for gestura.dataset.version and gestura.models.fixed (no torch)."""
import json
import os
from dataclasses import replace

import pytest

from compare_fakes import (NO_SKIPS, Fake, add_session, constant_answer, install_fixed,
                           install_version, lookup, perfect_answer, session_json_path,
                           version_sha256)
from gestura.evaluation.compare import (COMPARISONS, DEFAULT_SEEDS, NOTE_NO_REFERENCE,
                                        VALIDATION_ADDED, VALIDATION_NONE, Comparison,
                                        SessionFacts, SessionLoadError, compare, compare_all,
                                        left_out, pool, session_facts)
from gestura.evaluation.splits import (FOLD_BUILDERS, NO_FOLD, CheckFailure, Fold, SessionInfo,
                                       load_session_infos)
from gestura.processing import load_windows


@pytest.fixture(scope="module", autouse=True)
def dataset_versions():
    """The stand-in gestura.dataset.version: a version holds every session under the root,
    unless a test installs its own."""
    with pytest.MonkeyPatch.context() as mp:
        yield install_version(mp)


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    """Two self-recorded participants, 2 trials per class each. Returns (root, ids, windows)."""
    root = tmp_path_factory.mktemp("two")
    ids = {"P1": add_session(root, "P1", 0), "P2": add_session(root, "P2", 1)}
    return str(root), ids, load_windows(str(root))


def test_perfect_fake_gives_macro_f1_one_and_a_diagonal_matrix(two):
    root, ids, windows = two
    answer = perfect_answer(windows)
    result = compare(root, "csi-test", make=lambda model, rate_hz, seed: Fake(answer),
                     models=("threshold",))
    assert isinstance(result, Comparison)
    assert result.rejected == ()
    assert result.comparison == "held_out_participant"
    assert [f.held_out for f in result.folds] == ["P1", "P2"]
    for fold in result.folds:
        assert fold.comparison == "held_out_participant"
        assert fold.validation_ids == () and fold.validation_use == VALIDATION_NONE == "none"
        model = fold.models["threshold"]
        assert model.macro_f1.mean == 1.0 and model.macro_f1.sd is None
        (seed,) = model.seeds
        assert seed.test.confusion == ((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2))
        assert seed.test.macro_f1 == 1.0
        assert list(seed.sessions) == list(fold.test_ids)
        assert all(s.macro_f1 == 1.0 for s in seed.sessions.values())
        assert fold.test_windows == {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 2}
        assert fold.skipped == NO_SKIPS


def test_constant_fake_gives_the_hand_computed_macro_f1(two):
    root, _, _ = two
    result = compare(root, "csi-test", make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    for fold in result.folds:
        (seed,) = fold.models["threshold"].seeds
        # Every window predicted no_gesture: 2 per class in the test session.
        assert seed.test.confusion == ((0, 0, 0, 2), (0, 0, 0, 2), (0, 0, 0, 2), (0, 0, 0, 2))
        # no_gesture: precision 2/8, recall 1, F1 = 2 * 0.25 / 1.25 = 0.4; the others 0.
        assert seed.test.per_class.f1 == pytest.approx(
            {"push": 0.0, "slow_wave": 0.0, "fast_wave": 0.0, "no_gesture": 0.4})
        assert seed.test.macro_f1 == pytest.approx(0.1)
        assert seed.test.per_class.lowest_f1 == 0.0


def test_fit_sees_only_training_windows_and_predict_only_test_windows(two):
    root, ids, windows = two
    table = lookup(windows)
    calls = []
    log = []

    def make(model, rate_hz, seed):
        calls.append((model, rate_hz, seed))
        return Fake(constant_answer, log)

    result = compare(root, "csi-test", make=make, models=("threshold",))
    assert calls == [("threshold", windows.rate_hz, 0)] * 2
    for fold, (fit, predict) in zip(result.folds, zip(log[0::2], log[1::2])):
        assert fit[0] == "fit" and predict[0] == "predict"
        fitted = {table[x.tobytes()][1] for x in fit[1]}
        predicted = [table[x.tobytes()][1] for x in predict[1]]
        assert fitted == set(fold.train_ids)
        assert not fitted & set(fold.test_ids)
        assert set(predicted) == set(fold.test_ids)
        assert len(fit[1]) == 8 and len(predict[1]) == 8
        assert fit[2] == [table[x.tobytes()][0] for x in fit[1]]  # labels line up with X


def test_check_7_gets_the_training_sessions_and_rejects_a_fold_fitted_on_a_test_session(
        two, monkeypatch):
    root, _, _ = two
    from gestura.evaluation import compare as compare_module, splits
    seen = []
    real = splits.leakage_failures

    def spy(fold, sessions, trials=None, fitted=None):
        seen.append((fold.held_out, fitted))
        return real(fold, sessions, trials, fitted)

    monkeypatch.setattr(compare_module.splits, "leakage_failures", spy)
    result = compare(root, "csi-test", make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    fitted = {held_out: f for held_out, f in seen if f is not None}
    assert fitted == {fold.held_out: {"recognizer": fold.train_ids} for fold in result.folds}

    def leaky(fold, sessions, trials=None, fitted=None):
        if fitted is not None:
            fitted = {"recognizer": fitted["recognizer"] + fold.test_ids}
        return real(fold, sessions, trials, fitted)

    monkeypatch.setattr(compare_module.splits, "leakage_failures", leaky)
    result = compare(root, "csi-test", make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    assert result.folds == ()
    assert len(result.rejected) == 2
    assert all({f.check for f in r.failures} == {7} for r in result.rejected)


def test_seed_dependent_fake_gives_five_seed_summaries_and_a_summed_matrix(two):
    root, _, windows = two
    perfect = perfect_answer(windows)

    def make(model, rate_hz, seed):
        return Fake(perfect if seed % 2 == 0 else constant_answer)

    result = compare(root, "csi-test", make=make, models=("cnn",))
    assert result.seeds == {"cnn": (0, 1, 2, 3, 4)}
    for fold in result.folds:
        model = fold.models["cnn"]
        assert [s.seed for s in model.seeds] == [0, 1, 2, 3, 4]
        assert model.macro_f1.n == 5
        # Seeds 0, 2, 4: 1.0; seeds 1, 3: 0.1. Mean 3.2 / 5 = 0.64.
        assert model.macro_f1.mean == pytest.approx(0.64)
        # Squared deviations 3 * 0.36^2 + 2 * 0.54^2 = 0.972; / 4 = 0.243.
        assert model.macro_f1.sd == pytest.approx(0.4929503, abs=1e-7)
        # Three diagonal matrices (2 per class) and two no_gesture columns (2 per class).
        assert model.summed_confusion == ((6, 0, 0, 4), (0, 6, 0, 4), (0, 0, 6, 4),
                                          (0, 0, 0, 10))
        (sid,) = fold.test_ids
        assert model.session_macro_f1[sid].n == 5
        assert model.session_macro_f1[sid].mean == pytest.approx(0.64)
    assert result.notes == (NOTE_NO_REFERENCE,)
    assert all(fold.differences == {} for fold in result.folds)


def test_difference_is_model_minus_threshold_and_mantis_gets_the_weights(two):
    root, _, windows = two
    perfect = perfect_answer(windows)
    calls = []

    def make(model, rate_hz, seed, **kwargs):
        calls.append((model, seed, kwargs))
        return Fake(constant_answer if model == "threshold" else perfect)

    result = compare(root, "csi-test", make=make, mantis_weights="weights-folder")
    assert result.notes == ()
    for fold in result.folds:
        assert fold.models["threshold"].macro_f1.mean == pytest.approx(0.1)
        assert fold.differences == pytest.approx({"cnn": 0.9, "mantis": 0.9})
    per_fold = [("threshold", 0, {})] + [("cnn", s, {}) for s in range(5)] \
        + [("mantis", 0, {"mantis_weights": "weights-folder"})]
    assert calls == per_fold * 2


@pytest.fixture
def fixed_module(monkeypatch):
    return install_fixed(monkeypatch)


def test_default_make_without_mantis_weights_stops_before_any_session_is_loaded(
        tmp_path, fixed_module):
    missing = str(tmp_path / "no such dataset")  # loading it would fail differently
    with pytest.raises(ValueError, match="mantis_weights.*--mantis-weights"):
        compare(missing, "csi-test")
    with pytest.raises(ValueError, match="mantis_weights"):
        compare(missing, "csi-test", models=("threshold", "mantis"))
    assert fixed_module == []


def test_mantis_weights_are_checked_before_the_dataset_version(tmp_path, monkeypatch,
                                                               fixed_module):
    version = install_version(monkeypatch)
    with pytest.raises(ValueError, match="mantis_weights"):
        compare(str(tmp_path), "csi-test")
    assert version.calls == []


def test_default_make_gets_the_mantis_weights_and_needs_none_without_mantis(two, fixed_module):
    root, _, _ = two
    compare(root, "csi-test", models=("threshold", "mantis"), mantis_weights="weights-folder")
    assert fixed_module == [("threshold", 0, None), ("mantis", 0, "weights-folder")] * 2
    fixed_module.clear()
    compare(root, "csi-test", models=("threshold",))
    assert fixed_module == [("threshold", 0, None)] * 2


def test_a_fake_make_does_not_need_mantis_weights(two):
    root, _, _ = two
    result = compare(root, "csi-test",
                     make=lambda model, rate_hz, seed, **kwargs: Fake(constant_answer),
                     models=("threshold", "mantis"))
    assert [f.models["mantis"].macro_f1.mean for f in result.folds] == pytest.approx([0.1, 0.1])


def test_default_seeds():
    assert DEFAULT_SEEDS == {"threshold": (0,), "cnn": (0, 1, 2, 3, 4), "mantis": (0,)}


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """P1 recorded by P2 in the room, with trial 4 (no_gesture) losing 40 % of its ids; P2
    self-recorded. Holding out P2 leaves no training session (recorder rule)."""
    root = tmp_path_factory.mktemp("recorded")
    ids = {"P1": add_session(root, "P1", 0, recorder="P2", drop_in_trials=[4]),
           "P2": add_session(root, "P2", 1)}
    return str(root), ids


def test_dropped_ids_are_counted_and_the_fold_still_passes(recorded):
    root, ids = recorded
    result = compare(root, "csi-test", make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    (fold,) = result.folds
    assert fold.held_out == "P1" and fold.test_ids == (ids["P1"],)
    assert fold.skipped == {**NO_SKIPS, "missing_ids": 1}
    assert fold.test_windows == {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 1}
    (seed,) = fold.models["threshold"].seeds
    # no_gesture: precision 1/7, recall 1, F1 = 2 * (1/7) / (8/7) = 0.25; mean over 4 = 0.0625.
    assert seed.test.macro_f1 == pytest.approx(0.0625)


def test_a_fold_rejected_by_the_recorder_rule_gives_no_result(recorded):
    root, ids = recorded
    result = compare(root, "csi-test", make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    assert [f.held_out for f in result.folds] == ["P1"]
    (rejected,) = result.rejected
    assert rejected.fold.held_out == "P2"
    assert rejected.fold.excluded == ((ids["P1"], "held_out_recorder"),)
    assert rejected.failures == (CheckFailure(0, "the fold is not usable: no training sessions"),)


# -- the three comparisons, with validation sessions (GES-105) -------------------------------
@pytest.fixture(scope="module")
def rooms(tmp_path_factory):
    """Three participants in three rooms, 1 push and 1 no_gesture per session. R1 has three
    days, R2 two (the first on R1's first date) and R3 one. Returns (root, ids, windows)."""
    root = tmp_path_factory.mktemp("rooms")
    ids = {}
    for name, participant, room, day, hour in (
            ("R1-a", "P1", "R1", 0, 9), ("R1-b", "P1", "R1", 1, 9), ("R1-c", "P1", "R1", 2, 9),
            ("R2-a", "P2", "R2", 0, 12), ("R2-b", "P3", "R2", 3, 9), ("R3-a", "P3", "R3", 4, 9)):
        ids[name] = add_session(root, participant, day, room=room, hour=hour,
                                counts={"push": 1, "no_gesture": 1})
    return str(root), ids, load_windows(str(root))


# comparison -> (held out, training, validation, test) per fold.
EXPECTED = {
    "participant": [("P1", ["R2-b", "R3-a"], ["R2-a"], ["R1-a", "R1-b", "R1-c"]),
                    ("P2", ["R1-a", "R1-b", "R1-c"], ["R2-b", "R3-a"], ["R2-a"]),
                    ("P3", ["R2-a"], ["R1-a", "R1-b", "R1-c"], ["R2-b", "R3-a"])],
    "day": [("R1 2026-12-03; R2 2026-12-04", ["R1-a", "R2-a"], ["R1-b"], ["R1-c", "R2-b"])],
    "room": [("R1", ["R3-a"], ["R2-a", "R2-b"], ["R1-a", "R1-b", "R1-c"]),
             ("R2", ["R1-a", "R1-b", "R1-c"], ["R3-a"], ["R2-a", "R2-b"]),
             ("R3", ["R2-a", "R2-b"], ["R1-a", "R1-b", "R1-c"], ["R3-a"])]}


@pytest.mark.parametrize("comparison", ["participant", "day", "room"])
def test_each_comparison_runs_its_folds_fitted_on_train_and_validation(rooms, comparison):
    root, ids, windows = rooms
    table = lookup(windows)
    log = []
    result = compare(root, "csi-test", models=("threshold",), comparison=comparison,
                     make=lambda model, rate_hz, seed: Fake(constant_answer, log))
    name = COMPARISONS[comparison]
    assert result.comparison == name and result.rejected == ()

    # The folds are those of splits.py, and those worked out by hand.
    built = FOLD_BUILDERS[name](load_session_infos(root))
    assert [(f.comparison, f.held_out, f.train_ids, f.validation_ids, f.test_ids)
            for f in result.folds] == [
        (f.comparison, f.held_out, f.train_ids, f.validation_ids, f.test_ids) for f in built]
    names = {sid: n for n, sid in ids.items()}
    assert [(f.held_out, *(sorted(names[s] for s in side)
                           for side in (f.train_ids, f.validation_ids, f.test_ids)))
            for f in result.folds] == EXPECTED[comparison]

    assert len(log) == 2 * len(result.folds)
    for fold, fit, predict in zip(result.folds, log[0::2], log[1::2]):
        assert fold.validation_use == VALIDATION_ADDED == (
            "added to training (GES-98, recorded deviation from Section 3)")
        side = fold.train_ids + fold.validation_ids
        fitted = [table[x.tobytes()] for x in fit[1]]
        assert len(fitted) == 2 * len(side)  # every window of every session, once
        assert {sid for _, sid in fitted} == set(side)
        assert fit[2] == [label for label, _ in fitted]  # labels line up with X
        assert {table[x.tobytes()][1] for x in predict[1]} == set(fold.test_ids)


def test_check_7_gets_the_validation_sessions_too(rooms, monkeypatch):
    root, _, _ = rooms
    from gestura.evaluation import compare as compare_module
    seen = []
    real = compare_module.splits.leakage_failures

    def spy(fold, sessions, trials=None, fitted=None):
        if fitted is not None:
            seen.append((fold, fitted))
        return real(fold, sessions, trials, fitted)

    monkeypatch.setattr(compare_module.splits, "leakage_failures", spy)
    compare_all(root, "csi-test", models=("threshold",),
                make=lambda model, rate_hz, seed: Fake(constant_answer))
    assert len(seen) == 7  # 3 participant folds, 1 day fold, 3 room folds
    for fold, fitted in seen:
        assert set(fitted["recognizer"]) == set(fold.train_ids + fold.validation_ids)


def test_compare_all_loads_once_and_gives_the_results_of_each_comparison(rooms, monkeypatch):
    root, _, _ = rooms
    from gestura.evaluation import compare as compare_module
    version = install_version(monkeypatch)
    loads = []
    monkeypatch.setattr(compare_module, "load_windows",
                        lambda paths: loads.append(1) or load_windows(paths))

    def make(model, rate_hz, seed):
        return Fake(constant_answer)

    results = compare_all(root, "csi-test", make=make, models=("threshold",))
    assert [r.comparison for r in results] == ["held_out_participant", "held_out_day",
                                               "held_out_room"]
    assert loads == [1]
    assert version.calls == [("load_version", "csi-test"), ("read_version", "csi-test")]
    assert results[1] == compare(root, "csi-test", make=make, models=("threshold",),
                                 comparison="day")


def test_a_comparison_without_a_fold_gives_no_result_and_says_why(two):
    root, ids, _ = two
    folder = os.path.dirname(session_json_path(root, ids["P1"]))
    with pytest.MonkeyPatch.context() as mp:
        install_version(mp, {"one-day": [folder]})  # P1's session only: one recording day
        result = compare(root, "one-day", models=("threshold",), comparison="day",
                         make=lambda model, rate_hz, seed: Fake(constant_answer))
    assert result.folds == () and result.rejected == () and result.pooled == {}
    assert result.facts == SessionFacts(0, 0, 0, 0, 0, (), None)
    assert result.notes == (f"no fold: {NO_FOLD['held_out_day']}",)


def test_the_folds_are_pooled_with_each_test_session_once(two):
    root, ids, windows = two
    table, perfect = lookup(windows), perfect_answer(windows)

    def right_on_p1(X):
        return [table[x.tobytes()][0] if table[x.tobytes()][1] == ids["P1"] else "no_gesture"
                for x in X]

    def make(model, rate_hz, seed):
        if model == "threshold":
            return Fake(constant_answer)
        return Fake(perfect if seed == 0 else right_on_p1)

    result = compare(root, "csi-test", make=make, models=("threshold", "cnn"),
                     seeds={"cnn": (0, 1)})
    threshold, cnn = result.pooled["threshold"], result.pooled["cnn"]
    assert threshold.difference is None and threshold.scores.n_sessions == 2
    assert threshold.scores.confusion == ((0, 0, 0, 4),) * 4
    assert threshold.scores.macro_f1.mean == pytest.approx(0.1)
    # Seed 1: 2 of 4 right for each gesture (F1 2/3); no_gesture 4 right, 6 wrong (F1 4/7).
    seed_1 = (2 + 4 / 7) / 4
    assert [s.macro_f1 for s in cnn.scores.seeds] == pytest.approx([1.0, seed_1])
    assert cnn.scores.macro_f1.mean == pytest.approx((1 + seed_1) / 2)
    # Not the mean over the folds, (1 + (1 + 0.1) / 2) / 2.
    assert cnn.difference.value == pytest.approx((1 + seed_1) / 2 - 0.1)
    assert cnn.difference.interval.available
    assert result.session_ids == (ids["P1"], ids["P2"])
    with pytest.raises(ValueError, match="more than one fold"):
        pool(result.folds + result.folds[:1], result.models)


def info(session_id, participant, room):
    return SessionInfo(session_id, "2026-12-20", participant, participant, False, room,
                       "dataset", "cued_trials", "1.2.0")


def test_session_facts_on_a_hand_made_fold_set():
    # P1 in R1 and R2, P2 in R2, P3 in R3 (twice).
    sessions = [info("a", "P1", "R1"), info("b", "P1", "R2"), info("c", "P2", "R2"),
                info("d", "P3", "R3"), info("e", "P3", "R3"), info("unused", "P9", "R9")]

    def fold(comparison, held_out, train, validation, test):
        return Fold(comparison, held_out, tuple(train), tuple(validation), None, tuple(test))

    participant = [fold("held_out_participant", "P1", "de", "c", "ab"),   # b: R2 through c
                   fold("held_out_participant", "P2", "ab", "", "c"),     # c: R2 through b
                   fold("held_out_participant", "P3", "ab", "c", "de")]   # R3: no
    assert session_facts("held_out_participant", participant, sessions) == SessionFacts(
        folds=3, folds_with_validation=2, rooms=3, participants=3, pairs=4,
        test_sessions=(2, 1, 2), shared=2)

    room = [fold("held_out_room", "R1", "bc", "de", "a"),                 # a: P1 through b
            fold("held_out_room", "R2", "de", "a", "bc"),                 # b: P1 through a
            fold("held_out_room", "R3", "a", "bc", "de")]                 # P3: no
    facts = session_facts("held_out_room", room, sessions)
    assert (facts.shared, facts.test_sessions, facts.folds_with_validation) == (2, (1, 2, 2), 3)

    day = session_facts("held_out_day", [fold("held_out_day", "R3", "d", "", "e")], sessions)
    assert day == SessionFacts(folds=1, folds_with_validation=0, rooms=1, participants=1,
                               pairs=1, test_sessions=(1,), shared=None)


def test_left_out_counts_the_sessions_in_no_fold():
    sessions = [info("a", "P1", "R1"), replace(info("b", "P1", "R1"), recording_date="2026-12-21"),
                info("c", "P2", "R2"),                                      # one recording day
                replace(info("d", "P2", "R2"), session_type="continuous_no_gesture"),
                replace(info("e", "P1", "R1"), session_type="continuous_no_gesture"),
                replace(info("f", "P2", "R3"), room_role="final_demo")]
    always = {"continuous_no_gesture": 2, "final_demo": 1}
    assert left_out(FOLD_BUILDERS["held_out_participant"](sessions)) == always
    assert left_out(FOLD_BUILDERS["held_out_room"](sessions)) == always
    assert left_out(FOLD_BUILDERS["held_out_day"](sessions)) == {**always, "one_recording_day": 1}
    # P2 recorded a: a is left out of the fold of P2 only, so it is not counted.
    sessions[0] = replace(sessions[0], recorder_code="P2", recorder_in_room=True)
    assert left_out(FOLD_BUILDERS["held_out_participant"](sessions)) == always


def test_an_unknown_comparison_stops_before_any_session_is_loaded(tmp_path):
    missing = str(tmp_path / "no such dataset")
    with pytest.raises(ValueError, match="participant, day, room"):
        compare(missing, "csi-test", models=("threshold",), comparison="held_out_day")
    with pytest.raises(ValueError, match="participant, day, room"):
        compare_all(missing, "csi-test", models=("threshold",), comparisons=())


# -- dataset version (GES-85) ---------------------------------------------------------------
def test_only_the_sessions_of_the_version_are_used(tmp_path, monkeypatch):
    ids = {p: add_session(tmp_path, p, i) for i, p in enumerate(("P1", "P2", "P3"))}
    folders = {p: os.path.dirname(session_json_path(tmp_path, sid)) for p, sid in ids.items()}
    version = install_version(monkeypatch, {"csi-two": [folders["P1"], folders["P2"]]})
    table = lookup(load_windows(str(tmp_path)))  # the windows of all three sessions
    log = []
    result = compare(str(tmp_path), "csi-two", models=("threshold",),
                     make=lambda model, rate_hz, seed: Fake(constant_answer, log))
    assert version.calls == [("load_version", "csi-two"), ("read_version", "csi-two")]
    assert result.dataset_version == "csi-two"
    assert result.content_sha256 == version_sha256("csi-two")
    assert [f.held_out for f in result.folds] == ["P1", "P2"] and result.rejected == ()
    for fold in result.folds:
        assert ids["P3"] not in fold.train_ids + fold.test_ids
        assert set(fold.models["threshold"].seeds[0].sessions) == set(fold.test_ids)
    used = {table[x.tobytes()][1] for entry in log for x in entry[1]}
    assert used == {ids["P1"], ids["P2"]}  # no window of P3 was fitted or predicted


def test_a_version_error_stops_before_any_session_or_model(tmp_path, monkeypatch):
    add_session(tmp_path, "P1", 0)
    version = install_version(monkeypatch, error="sessions/x/trials.csv: changed (SHA-256 differs)")
    made = []

    def make(model, rate_hz, seed):
        made.append(model)
        return Fake(constant_answer)

    with pytest.raises(version.VersionError, match="SHA-256 differs"):
        compare(str(tmp_path), "csi-test", make=make, models=("threshold",))
    assert made == []


def test_a_session_of_the_version_that_cannot_be_read_stops_before_any_model(tmp_path):
    sid = add_session(tmp_path, "P1", 0, counts={"push": 1})
    path = session_json_path(tmp_path, sid)
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    del meta["participant_code"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    made = []
    with pytest.raises(SessionLoadError, match="participant_code"):
        compare(str(tmp_path), "csi-test", models=("threshold",),
                make=lambda model, rate_hz, seed: made.append(model))
    assert made == []
    assert issubclass(SessionLoadError, ValueError)
