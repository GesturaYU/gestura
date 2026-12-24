"""GES-86: evaluation splits (docs/evaluation-splits-v1.md), on synthetic session metadata."""
import csv
import json
import os
import re
import subprocess
from datetime import datetime, timezone

import pytest

from gestura.app.collection.session_files import (TrialRecord, new_session, session_dir,
                                                  to_rfc3339, write_session_json, write_trials_csv)
from gestura.evaluation.splits import (NOTE_NO_VALIDATION, NOTE_NO_VALIDATION_DAY,
                                       NOTE_NO_VALIDATION_ROOM, NOTE_UNUSABLE, CheckFailure, Fold,
                                       SessionInfo, accepted_trials, checked_folds,
                                       held_out_day_folds, held_out_participant_folds,
                                       held_out_room_folds, leakage_failures,
                                       load_session_infos, main, window_trials)
from gestura.evaluation import splits
from gestura.processing import load_windows
from gestura.processing.synthetic import make_synthetic_session

SETUP = {"sender": {}, "receivers": [{"receiver_id": "rx1"}], "placement": {}}
LABELS = ("push", "slow_wave", "fast_wave", "no_gesture")


def write_session(root, participant_code="P1", recorder_code=None, recorder_in_room=False,
                  room_id="R1", room_role="dataset", session_type="cued_trials",
                  start=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc), n_trials=4,
                  failed=()):
    """Write a minimal session folder (session.json and trials.csv only) under root/sessions.

    The recorder is the participant unless `recorder_code` is given. `failed` lists the
    trial ids marked as failed. A continuous_no_gesture session gets no trials.csv.
    Returns the session folder.
    """
    recorder_code = recorder_code or participant_code
    session = new_session(start, participant_code, room_id, "residential", room_role, SETUP,
                          other_people_count=1 if recorder_in_room else 0,
                          recorder_in_room=recorder_in_room, recorder_code=recorder_code,
                          collection_tool_version="test", session_type=session_type,
                          layout="two_tables_open_line")
    folder = session_dir(str(root), session)
    os.makedirs(folder)
    write_session_json(os.path.join(folder, "session.json"), session)
    if session_type == "cued_trials":
        t0 = int(start.timestamp() * 1e9)
        trials = []
        for i in range(1, n_trials + 1):
            a, b = t0 + i * 10**10, t0 + i * 10**10 + 3 * 10**9
            trials.append(TrialRecord(session["session_id"], i, LABELS[(i - 1) % len(LABELS)],
                                      to_rfc3339(start), to_rfc3339(start), a, b,
                                      failed=i in failed,
                                      failed_reason="wrong_gesture" if i in failed else ""))
        write_trials_csv(os.path.join(folder, "trials.csv"), trials)
    return folder


def test_the_fields_are_read_from_session_json_and_trials_csv(tmp_path):
    write_session(tmp_path, participant_code="P2", recorder_code="P3", recorder_in_room=True,
                  room_id="R4", room_role="final_demo",
                  start=datetime(2026, 12, 2, 22, 30, tzinfo=timezone.utc))
    (info,) = load_session_infos(str(tmp_path))
    assert info == SessionInfo(
        session_id="S20261202-223000", recording_date="2026-12-03",  # local Istanbul date
        participant_code="P2", recorder_code="P3", recorder_in_room=True, room_id="R4",
        room_role="final_demo", session_type="cued_trials", schema_version="1.2.0",
        trials=((1, "push", False), (2, "slow_wave", False), (3, "fast_wave", False),
                (4, "no_gesture", False)))


def test_all_sessions_under_a_dataset_root_are_found_in_folder_order(tmp_path):
    write_session(tmp_path, participant_code="P2", start=datetime(2026, 12, 2, 9, tzinfo=timezone.utc))
    write_session(tmp_path, participant_code="P1", start=datetime(2026, 12, 1, 9, tzinfo=timezone.utc))
    infos = load_session_infos(str(tmp_path))
    assert [i.participant_code for i in infos] == ["P1", "P2"]
    assert load_session_infos(os.path.join(str(tmp_path), "sessions")) == infos


def test_failed_is_a_bool(tmp_path):
    write_session(tmp_path, failed=(2, 3))
    (info,) = load_session_infos(str(tmp_path))
    assert [f for _, _, f in info.trials] == [False, True, True, False]
    assert all(type(f) is bool for _, _, f in info.trials)
    assert all(type(t) is int for t, _, _ in info.trials)


def test_a_continuous_session_has_no_trials(tmp_path):
    folder = write_session(tmp_path, session_type="continuous_no_gesture")
    assert not os.path.exists(os.path.join(folder, "trials.csv"))
    (info,) = load_session_infos(str(tmp_path))
    assert info.session_type == "continuous_no_gesture" and info.trials == ()


def test_the_receiver_streams_are_not_needed(tmp_path):
    folder = write_session(tmp_path)
    assert sorted(os.listdir(folder)) == ["session.json", "trials.csv"]
    assert len(load_session_infos(folder)) == 1


@pytest.mark.parametrize("field", ["participant_code", "recorder_code", "recorder_in_room",
                                   "room_role", "session_type", "schema_version"])
def test_a_missing_field_in_session_json_names_the_file_and_the_field(tmp_path, field):
    folder = write_session(tmp_path)
    path = os.path.join(folder, "session.json")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    del meta[field]
    write_session_json(path, meta)
    with pytest.raises(ValueError) as err:
        load_session_infos(str(tmp_path))
    assert path in str(err.value) and repr(field) in str(err.value)


def test_a_missing_column_in_trials_csv_names_the_file_and_the_field(tmp_path):
    folder = write_session(tmp_path)
    path = os.path.join(folder, "trials.csv")
    with open(path, encoding="utf-8") as f:
        lines = f.read().replace(",failed,", ",state,", 1)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(lines)
    with pytest.raises(ValueError) as err:
        load_session_infos(str(tmp_path))
    assert path in str(err.value) and "'failed'" in str(err.value)


def _edit_trials_row(folder, row_index, column, value):
    """Set one value in trials.csv (row_index 0 is the first trial, on line 2)."""
    path = os.path.join(folder, "trials.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    rows[row_index + 1][rows[0].index(column)] = value
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    return path


def test_a_trial_of_another_session_names_the_file_the_line_and_session_id(tmp_path):
    folder = write_session(tmp_path)
    path = _edit_trials_row(folder, 1, "session_id", "S20261130-090000")
    with pytest.raises(ValueError) as err:
        load_session_infos(str(tmp_path))
    assert path in str(err.value) and "line 3" in str(err.value)
    assert "'session_id'" in str(err.value)


@pytest.mark.parametrize("value", ["two", "2.5"])
def test_a_trial_id_that_is_not_an_integer_names_the_file_the_line_and_trial_id(tmp_path, value):
    folder = write_session(tmp_path)
    path = _edit_trials_row(folder, 2, "trial_id", value)
    with pytest.raises(ValueError) as err:
        load_session_infos(str(tmp_path))
    assert path in str(err.value) and "line 4" in str(err.value)
    assert "'trial_id'" in str(err.value)


def test_a_duplicate_trial_id_names_the_file_the_line_and_trial_id(tmp_path):
    folder = write_session(tmp_path)
    path = _edit_trials_row(folder, 2, "trial_id", "2")
    with pytest.raises(ValueError) as err:
        load_session_infos(str(tmp_path))
    assert path in str(err.value) and "line 4" in str(err.value)
    assert "'trial_id'" in str(err.value) and "already on line 3" in str(err.value)


def test_a_cued_session_without_trials_csv_is_an_error(tmp_path):
    folder = write_session(tmp_path)
    os.remove(os.path.join(folder, "trials.csv"))
    with pytest.raises(FileNotFoundError, match="trials.csv"):
        load_session_infos(str(tmp_path))


# -- held-out participant folds (Sections 2.2, 3 and 8) -------------------------------------
def at(day, hour=9):
    return datetime(2026, 12, day, hour, 0, tzinfo=timezone.utc)


def ids_of(infos, **match):
    return {i.session_id for i in infos if all(getattr(i, k) == v for k, v in match.items())}


def assert_whole_and_disjoint(fold, eligible_ids):
    train, val, test = set(fold.train_ids), set(fold.validation_ids), set(fold.test_ids)
    assert not (train & val or train & test or val & test)
    assert len(fold.train_ids) == len(train) and len(fold.test_ids) == len(test)
    excluded = {sid for sid, _ in fold.excluded}
    assert train | val | test | (excluded & eligible_ids) == eligible_ids


def test_five_participants_give_five_folds_with_the_cyclic_next_as_validation(tmp_path):
    for n in range(1, 6):
        write_session(tmp_path, participant_code=f"P{n}", room_id=f"R{n}", start=at(n))
    infos = load_session_infos(str(tmp_path))
    folds = held_out_participant_folds(infos)
    assert [f.held_out for f in folds] == ["P1", "P2", "P3", "P4", "P5"]
    assert [f.validation_group for f in folds] == ["P2", "P3", "P4", "P5", "P1"]
    eligible = {i.session_id for i in infos}
    for f in folds:
        assert f.comparison == "held_out_participant" and f.usable and f.notes == ()
        assert set(f.test_ids) == ids_of(infos, participant_code=f.held_out)
        assert set(f.validation_ids) == ids_of(infos, participant_code=f.validation_group)
        assert len(f.train_ids) == 3 and f.excluded == ()
        assert_whole_and_disjoint(f, eligible)


def test_validation_wraps_around_the_codes_that_are_present(tmp_path):
    for n, code in enumerate(["P1", "P3", "P5"], start=1):
        write_session(tmp_path, participant_code=code, start=at(n))
    folds = held_out_participant_folds(load_session_infos(str(tmp_path)))
    assert {f.held_out: f.validation_group for f in folds} == {"P1": "P3", "P3": "P5", "P5": "P1"}


def test_sprint_5_two_self_recorded_participants_have_an_empty_validation(tmp_path):
    write_session(tmp_path, participant_code="P1", room_id="R1", start=at(4))
    write_session(tmp_path, participant_code="P2", room_id="R6", start=at(5))
    infos = load_session_infos(str(tmp_path))
    folds = held_out_participant_folds(infos)
    assert [f.held_out for f in folds] == ["P1", "P2"]
    for f, other in zip(folds, ["P2", "P1"]):
        assert f.usable and f.excluded == ()
        assert set(f.train_ids) == ids_of(infos, participant_code=other) and len(f.train_ids) == 1
        assert f.validation_ids == () and f.validation_group is None
        assert f.notes == (NOTE_NO_VALIDATION,)
        assert set(f.test_ids) == ids_of(infos, participant_code=f.held_out)


def test_a_session_recorded_in_the_room_by_the_held_out_participant_leaves_that_fold_only(tmp_path):
    write_session(tmp_path, participant_code="P1", start=at(1))
    write_session(tmp_path, participant_code="P2", recorder_code="P1", recorder_in_room=True,
                  start=at(2))
    write_session(tmp_path, participant_code="P3", start=at(3))
    infos = load_session_infos(str(tmp_path))
    (p2_session,) = ids_of(infos, participant_code="P2")
    folds = {f.held_out: f for f in held_out_participant_folds(infos)}
    assert folds["P1"].excluded == ((p2_session, "held_out_recorder"),)
    assert p2_session not in folds["P1"].train_ids + folds["P1"].validation_ids
    assert folds["P1"].validation_ids == () and folds["P1"].notes == (NOTE_NO_VALIDATION,)
    assert p2_session in folds["P3"].train_ids + folds["P3"].validation_ids
    assert folds["P3"].excluded == ()
    assert_whole_and_disjoint(folds["P1"], {i.session_id for i in infos})


def test_the_same_setup_with_self_recording_is_not_left_out(tmp_path):
    write_session(tmp_path, participant_code="P1", start=at(1))
    write_session(tmp_path, participant_code="P2", start=at(2))  # recorder P2, not in the room
    write_session(tmp_path, participant_code="P3", recorder_code="P1", recorder_in_room=False,
                  start=at(3))  # P1 recorded remotely: not in the room, so not left out
    infos = load_session_infos(str(tmp_path))
    for f in held_out_participant_folds(infos):
        assert f.excluded == ()
        assert_whole_and_disjoint(f, {i.session_id for i in infos})


def test_final_demo_and_continuous_sessions_are_never_in_a_fold(tmp_path):
    write_session(tmp_path, participant_code="P1", start=at(1))
    write_session(tmp_path, participant_code="P2", start=at(2))
    write_session(tmp_path, participant_code="P3", start=at(3))
    write_session(tmp_path, participant_code="P1", room_id="R9", room_role="final_demo", start=at(4))
    write_session(tmp_path, participant_code="P2", session_type="continuous_no_gesture", start=at(5))
    infos = load_session_infos(str(tmp_path))
    (demo,) = ids_of(infos, room_role="final_demo")
    (continuous,) = ids_of(infos, session_type="continuous_no_gesture")
    folds = held_out_participant_folds(infos)
    assert len(folds) == 3
    for f in folds:
        assert demo not in f.train_ids + f.validation_ids + f.test_ids
        assert continuous not in f.train_ids + f.validation_ids + f.test_ids
        assert dict(f.excluded) == {demo: "final_demo", continuous: "continuous_no_gesture"}


def test_all_sessions_of_a_participant_are_on_the_same_side(tmp_path):
    day = 1
    for code, n in [("P1", 3), ("P2", 2), ("P3", 2), ("P4", 1)]:
        for _ in range(n):
            write_session(tmp_path, participant_code=code, room_id=f"R{day}", start=at(day))
            day += 1
    infos = load_session_infos(str(tmp_path))
    for f in held_out_participant_folds(infos):
        for code in ("P1", "P2", "P3", "P4"):
            own = ids_of(infos, participant_code=code)
            sides = [side for side in (f.train_ids, f.validation_ids, f.test_ids)
                     if own & set(side)]
            assert len(sides) == 1 and own <= set(sides[0])


def test_the_recorder_rule_can_empty_the_training_side_and_make_the_fold_unusable(tmp_path):
    write_session(tmp_path, participant_code="P1", start=at(1))
    write_session(tmp_path, participant_code="P2", recorder_code="P1", recorder_in_room=True,
                  start=at(2))
    folds = {f.held_out: f for f in held_out_participant_folds(load_session_infos(str(tmp_path)))}
    assert not folds["P1"].usable and folds["P1"].notes == (NOTE_UNUSABLE,)
    assert folds["P1"].train_ids == () and folds["P1"].validation_ids == ()
    assert folds["P2"].usable


# -- accepted trials and leakage checks 1, 2 and 5 (Section 5) ------------------------------
def hand_fold(held_out, train=(), validation=(), test=()):
    return Fold("held_out_participant", held_out, tuple(train), tuple(validation),
                None, tuple(test))


@pytest.fixture
def three(tmp_path):
    """P1, P2, P3 self-recorded, plus a P2 session recorded in the room by P1.

    Returns (infos, {name: session_id})."""
    write_session(tmp_path, participant_code="P1", start=at(1), failed=(2,))
    write_session(tmp_path, participant_code="P2", start=at(2))
    write_session(tmp_path, participant_code="P3", start=at(3))
    write_session(tmp_path, participant_code="P2", recorder_code="P1", recorder_in_room=True,
                  start=at(4))
    infos = load_session_infos(str(tmp_path))
    p1, p2, p3, p2_by_p1 = (i.session_id for i in infos)
    return infos, {"p1": p1, "p2": p2, "p3": p3, "p2_by_p1": p2_by_p1}


def checks_of(failures):
    return {f.check for f in failures}


def test_folds_of_five_participants_pass_all_checks(tmp_path):
    for n in range(1, 6):
        write_session(tmp_path, participant_code=f"P{n}", room_id=f"R{n}", start=at(n),
                      failed=(n % 4 + 1,))
    infos = load_session_infos(str(tmp_path))
    folds = held_out_participant_folds(infos)
    for f in folds:
        assert leakage_failures(f, infos) == ()
    assert checked_folds(folds, infos) == (folds, [])


def test_sprint_5_folds_pass_all_checks(tmp_path):
    write_session(tmp_path, participant_code="P1", room_id="R1", start=at(4), failed=(3,))
    write_session(tmp_path, participant_code="P2", room_id="R6", start=at(5))
    infos = load_session_infos(str(tmp_path))
    folds = held_out_participant_folds(infos)
    passed, rejected = checked_folds(folds, infos)
    assert passed == folds and len(passed) == 2 and rejected == []


def test_the_folds_with_the_recorder_rule_pass_all_checks(three):
    infos, _ = three
    folds = held_out_participant_folds(infos)
    passed, rejected = checked_folds(folds, infos)
    assert passed == folds and rejected == []


# A test session put on the training side also brings the held-out code there, so check 2
# fails with check 1.
@pytest.mark.parametrize("name, build, checks", [
    ("test session also in train",
     lambda s: hand_fold("P1", train=[s["p2"], s["p1"]], test=[s["p1"]]), {1, 2}),
    ("test session in validation",
     lambda s: hand_fold("P1", train=[s["p2"]], validation=[s["p3"], s["p1"]], test=[s["p1"]]),
     {1, 2}),
    ("unknown session_id",
     lambda s: hand_fold("P1", train=[s["p2"], "S20260101-000000"], test=[s["p1"]]), {1}),
    ("held-out participant's session in train",
     lambda s: hand_fold("P2", train=[s["p1"], s["p2_by_p1"]], test=[s["p2"]]), {2}),
    ("training session recorded in the room by the held-out participant",
     lambda s: hand_fold("P1", train=[s["p2"], s["p2_by_p1"]], test=[s["p1"]]), {2}),
])
def test_a_leaking_fold_is_rejected_with_the_check_number(three, name, build, checks):
    infos, s = three
    fold = build(s)
    failures = leakage_failures(fold, infos)
    assert checks_of(failures) == checks, name
    passed, rejected = checked_folds([fold], infos)
    assert passed == [] and rejected == [(fold, failures)]


def test_a_trial_list_with_a_failed_trial_is_rejected_by_check_5(three):
    infos, s = three
    fold = hand_fold("P1", train=[s["p2"]], validation=[s["p3"]], test=[s["p1"]])
    trials, _ = accepted_trials(fold, infos)
    assert leakage_failures(fold, infos, trials) == ()
    leaking = dict(trials, test=trials["test"] + ((s["p1"], 2, "slow_wave"),))
    failures = leakage_failures(fold, infos, leaking)
    assert failures == (CheckFailure(5, f"test: trial 2 of session {s['p1']} is failed"),)


def test_a_trial_that_does_not_exist_is_rejected_by_check_5(three):
    infos, s = three
    fold = hand_fold("P1", train=[s["p2"]], test=[s["p1"]])
    trials = {"train": ((s["p2"], 99, "push"),), "validation": (),
              "test": (("S20260101-000000", 1, "push"),)}
    failures = leakage_failures(fold, infos, trials)
    assert failures == (
        CheckFailure(5, f"train: trial 99 of session {s['p2']} does not exist"),
        CheckFailure(5, "test: trial 1 of session S20260101-000000 is used, but the session "
                        "is not in test"),
        CheckFailure(5, "test: trial 1 of session S20260101-000000 does not exist"))


def test_a_test_trial_used_in_training_is_rejected_by_check_5(three):
    infos, s = three
    fold = hand_fold("P1", train=[s["p2"]], validation=[s["p3"]], test=[s["p1"]])
    trials, _ = accepted_trials(fold, infos)
    leaking = dict(trials, train=trials["train"] + ((s["p1"], 1, "push"),))
    failures = leakage_failures(fold, infos, leaking)
    assert failures == (CheckFailure(5, f"train: trial 1 of session {s['p1']} is used, but the "
                                        "session is not in train"),)
    assert checks_of(leakage_failures(fold, infos)) == set()  # the id lists alone are clean


def test_a_trial_with_a_wrong_label_is_rejected_by_check_5(three):
    infos, s = three
    fold = hand_fold("P1", train=[s["p2"]], validation=[s["p3"]], test=[s["p1"]])
    trials, _ = accepted_trials(fold, infos)
    relabeled = ((s["p1"], 1, "fast_wave"),) + trials["test"][1:]
    failures = leakage_failures(fold, infos, dict(trials, test=relabeled))
    assert failures == (CheckFailure(5, f"test: trial 1 of session {s['p1']} is listed as "
                                        "'fast_wave', but trials.csv has 'push'"),)


def test_accepted_trials_leave_out_failed_trials_and_count_per_class(three):
    infos, s = three
    fold = hand_fold("P1", train=[s["p2"], s["p3"]], test=[s["p1"]])
    trials, counts = accepted_trials(fold, infos)
    # write_session labels trials 1-4 push, slow_wave, fast_wave, no_gesture; P1 trial 2 failed
    assert trials["test"] == ((s["p1"], 1, "push"), (s["p1"], 3, "fast_wave"),
                              (s["p1"], 4, "no_gesture"))
    assert counts["test"] == {"push": 1, "slow_wave": 0, "fast_wave": 1, "no_gesture": 1}
    assert len(trials["train"]) == 8 and trials["validation"] == ()
    assert counts["train"] == {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 2}
    assert counts["validation"] == {"push": 0, "slow_wave": 0, "fast_wave": 0, "no_gesture": 0}


def test_an_unusable_fold_is_rejected(tmp_path):
    write_session(tmp_path, participant_code="P1", start=at(1))
    write_session(tmp_path, participant_code="P2", recorder_code="P1", recorder_in_room=True,
                  start=at(2))
    infos = load_session_infos(str(tmp_path))
    folds = {f.held_out: f for f in held_out_participant_folds(infos)}
    passed, rejected = checked_folds(folds.values(), infos)
    assert passed == [folds["P2"]]
    ((fold, failures),) = rejected
    assert fold is folds["P1"] and checks_of(failures) == {0}


# -- held-out day and held-out room folds (Sections 2.1, 2.3 and 3; GES-100) ----------------
@pytest.fixture
def rooms(tmp_path):
    """R1 on days 1, 3 and 5 (P1; on day 5 also P4 and a continuous recording), R2 on days 5
    and 6 (P2), R6 on day 2 only (P3), and a final_demo session (R9).

    R2's first day is R1's test date. Returns (infos, {name: session_id})."""
    names = {}
    for name, kwargs in [
            ("r1d1", dict(participant_code="P1", room_id="R1", start=at(1))),
            ("r6", dict(participant_code="P3", room_id="R6", start=at(2))),
            ("r1d3", dict(participant_code="P1", room_id="R1", start=at(3))),
            ("r1d5", dict(participant_code="P1", room_id="R1", start=at(5))),
            ("r1d5_p4", dict(participant_code="P4", room_id="R1", start=at(5, 11))),
            ("cont", dict(participant_code="P1", room_id="R1", start=at(5, 13),
                          session_type="continuous_no_gesture")),
            ("r2d5", dict(participant_code="P2", room_id="R2", start=at(5, 15))),
            ("r2d6", dict(participant_code="P2", room_id="R2", start=at(6))),
            ("demo", dict(participant_code="P2", room_id="R9", room_role="final_demo",
                          start=at(7)))]:
        folder = write_session(tmp_path, **kwargs)
        names[name] = os.path.basename(folder).split("_", 1)[1]
    return load_session_infos(str(tmp_path)), names


def test_held_out_day_tests_each_rooms_last_day_and_validates_on_the_day_before(rooms):
    infos, s = rooms
    (fold,) = held_out_day_folds(infos)
    assert fold.comparison == "held_out_day"
    assert set(fold.test_ids) == {s["r1d5"], s["r1d5_p4"], s["r2d6"]}
    assert set(fold.validation_ids) == {s["r1d3"]}
    assert set(fold.train_ids) == {s["r1d1"], s["r2d5"]}  # R1's test date, but another room
    assert fold.held_out == "R1 2026-12-05; R2 2026-12-06"
    assert fold.validation_group == "R1 2026-12-03"
    assert dict(fold.excluded) == {s["r6"]: "one_recording_day", s["demo"]: "final_demo",
                                   s["cont"]: "continuous_no_gesture"}
    assert fold.notes == ()
    assert fold.usable


def test_held_out_day_with_two_days_per_room_has_no_validation(tmp_path):
    for room, day, hour in [("R1", 1, 9), ("R1", 2, 9), ("R2", 2, 11), ("R2", 3, 9)]:
        write_session(tmp_path, room_id=room, start=at(day, hour))
    infos = load_session_infos(str(tmp_path))
    (fold,) = held_out_day_folds(infos)
    assert fold.held_out == "R1 2026-12-02; R2 2026-12-03"
    assert set(fold.train_ids) == ids_of(infos, recording_date="2026-12-01") | ids_of(
        infos, room_id="R2", recording_date="2026-12-02")
    assert fold.validation_ids == ()
    assert fold.validation_group is None
    assert fold.notes == (NOTE_NO_VALIDATION_DAY,)


def test_held_out_day_keeps_the_sessions_of_one_room_and_day_together(tmp_path):
    for code, day, hour in [("P1", 1, 9), ("P2", 1, 10), ("P1", 2, 9), ("P2", 2, 10)]:
        write_session(tmp_path, participant_code=code, room_id="R1", start=at(day, hour))
    infos = load_session_infos(str(tmp_path))
    (fold,) = held_out_day_folds(infos)
    assert set(fold.test_ids) == ids_of(infos, recording_date="2026-12-02")
    assert set(fold.train_ids) == ids_of(infos, recording_date="2026-12-01")


def test_held_out_day_without_a_room_on_two_days_has_no_fold(tmp_path):
    write_session(tmp_path, participant_code="P1", room_id="R1", start=at(4))
    write_session(tmp_path, participant_code="P2", room_id="R6", start=at(5))
    assert held_out_day_folds(load_session_infos(str(tmp_path))) == []


def test_held_out_room_gives_one_fold_per_room_with_the_cyclic_next_room_as_validation(tmp_path):
    for room, day in [("R10", 1), ("R2", 2), ("R1", 3), ("R2", 4)]:
        write_session(tmp_path, room_id=room, start=at(day))
    write_session(tmp_path, room_id="R9", room_role="final_demo", start=at(5))
    infos = load_session_infos(str(tmp_path))
    folds = held_out_room_folds(infos)
    assert [f.held_out for f in folds] == ["R1", "R2", "R10"]
    assert [f.validation_group for f in folds] == ["R2", "R10", "R1"]
    for f in folds:
        assert f.comparison == "held_out_room"
        assert set(f.test_ids) == ids_of(infos, room_id=f.held_out)
        assert set(f.validation_ids) == ids_of(infos, room_id=f.validation_group)
        assert dict(f.excluded) == {next(iter(ids_of(infos, room_id="R9"))): "final_demo"}
        assert_whole_and_disjoint(f, ids_of(infos, room_role="dataset"))


def test_held_out_room_with_two_rooms_has_no_validation_and_one_room_is_unusable(tmp_path):
    write_session(tmp_path, room_id="R1", start=at(1))
    write_session(tmp_path, room_id="R2", start=at(2))
    infos = load_session_infos(str(tmp_path))
    for f in held_out_room_folds(infos):
        assert f.validation_ids == ()
        assert f.notes == (NOTE_NO_VALIDATION_ROOM,)
        assert f.usable
    (alone,) = held_out_room_folds(infos[:1])
    assert not alone.usable
    assert alone.notes == (NOTE_UNUSABLE,)


def test_day_and_room_folds_pass_all_checks(rooms):
    infos, _ = rooms
    folds = held_out_day_folds(infos) + held_out_room_folds(infos)
    assert len(folds) == 4
    for f in folds:
        assert leakage_failures(f, infos) == ()
    assert checked_folds(folds, infos) == (folds, [])


def hand(comparison, held_out, train=(), validation=(), test=()):
    return Fold(comparison, held_out, tuple(train), tuple(validation), None, tuple(test))


@pytest.mark.parametrize("name, build, checks", [
    ("held-out day: a session of a test room and day in train",
     lambda s: hand("held_out_day", "R1 2026-12-05", train=[s["r1d1"], s["r1d5_p4"]],
                    test=[s["r1d5"]]), {2}),
    ("held-out day: a session of a test room and day in validation",
     lambda s: hand("held_out_day", "R1 2026-12-05", train=[s["r1d1"]],
                    validation=[s["r1d5_p4"]], test=[s["r1d5"]]), {2}),
    ("held-out room: a session of the held-out room in validation",
     lambda s: hand("held_out_room", "R2", train=[s["r6"]], validation=[s["r2d5"]],
                    test=[s["r2d6"]]), {2}),
    ("held-out room: a test session of another room",
     lambda s: hand("held_out_room", "R2", train=[s["r1d1"]], test=[s["r2d6"], s["r1d3"]]), {2}),
    ("final_demo session in train",
     lambda s: hand("held_out_room", "R2", train=[s["r1d1"], s["demo"]], test=[s["r2d6"]]), {3}),
    ("final_demo session in validation",
     lambda s: hand("held_out_participant", "P2", train=[s["r1d1"]], validation=[s["demo"]],
                    test=[s["r2d6"]]), {2, 3}),
    ("continuous session in train",
     lambda s: hand("held_out_room", "R2", train=[s["r6"], s["cont"]], test=[s["r2d6"]]), {4}),
    ("continuous session in test",
     lambda s: hand("held_out_participant", "P1", train=[s["r2d5"]], test=[s["r1d1"], s["cont"]]),
     {4}),
    ("unknown comparison",
     lambda s: hand("held_out_week", "1", train=[s["r1d1"]], test=[s["r2d6"]]), {2}),
])
def test_a_leaking_day_or_room_fold_is_rejected_with_the_check_number(rooms, name, build, checks):
    infos, s = rooms
    fold = build(s)
    failures = leakage_failures(fold, infos)
    assert checks_of(failures) == checks, name
    passed, rejected = checked_folds([fold], infos)
    assert passed == []
    assert rejected == [(fold, failures)]


def set_schema_version(root, session_id, version):
    """Change schema_version in session.json of one session and reload all sessions."""
    for d in os.listdir(os.path.join(root, "sessions")):
        if d.endswith(session_id):
            path = os.path.join(root, "sessions", d, "session.json")
            with open(path, encoding="utf-8") as f:
                meta = json.load(f)
            meta["schema_version"] = version
            write_session_json(path, meta)
    return load_session_infos(root)


@pytest.mark.parametrize("version, checks", [
    ("1.2.0", set()), ("1.1.0", set()),  # minor versions only add fields
    ("2.0.0", {6}), ("1.2", {6}), ("v1.2.0", {6})])
def test_check_6_compares_the_major_schema_version(tmp_path, version, checks):
    write_session(tmp_path, room_id="R1", start=at(1))
    write_session(tmp_path, room_id="R1", start=at(2))
    first = load_session_infos(str(tmp_path))[0].session_id
    infos = set_schema_version(str(tmp_path), first, version)
    (fold,) = held_out_day_folds(infos)
    assert checks_of(leakage_failures(fold, infos)) == checks


def test_check_7_runs_on_what_was_fitted(rooms):
    infos, s = rooms
    (fold,) = held_out_day_folds(infos)
    training_side = fold.train_ids + fold.validation_ids
    assert leakage_failures(fold, infos) == ()  # nothing fitted yet: check 7 does not run
    assert leakage_failures(fold, infos, fitted={"recognizer": fold.train_ids,
                                                 "normalizer": training_side}) == ()
    for fitted in ({"recognizer": fold.train_ids + (s["r2d6"],)},  # a test session
                   {"normalizer": ()},                               # records nothing
                   {"threshold": None},
                   {"recognizer": (s["r6"],)}):                      # not in the fold
        failures = leakage_failures(fold, infos, fitted=fitted)
        assert checks_of(failures) == {7}, fitted
        assert all(f.message.startswith(next(iter(fitted))) for f in failures)


# -- command line ---------------------------------------------------------------------------
def test_cli_two_participants_pass_and_write_the_json(tmp_path, capsys):
    data = tmp_path / "data"
    write_session(data, participant_code="P1", room_id="R1", start=at(4), failed=(3,))
    write_session(data, participant_code="P2", room_id="R6", start=at(5))
    write_session(data, participant_code="P2", room_id="R9", room_role="final_demo", start=at(6))
    infos = load_session_infos(str(data))
    p1, p2, demo = (i.session_id for i in infos)
    out = tmp_path / "folds.json"
    assert main([str(data), "--comparison", "participant", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "Fold P1: PASSED" in printed and "Fold P2: PASSED" in printed
    assert NOTE_NO_VALIDATION in printed and f"excluded: {demo} (final_demo" in printed
    assert "accepted trials, test: push 1, slow_wave 1, fast_wave 0, no_gesture 1" in printed

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema_versions"] == ["1.2.0"]
    assert report["code_commit"] == "unknown" or re.fullmatch(r"[0-9a-f]{40}(-dirty)?",
                                                              report["code_commit"])
    first, second = report["folds"]
    assert first == {
        "comparison": "held_out_participant", "held_out": "P1", "validation_group": None,
        "train_ids": [p2], "validation_ids": [], "test_ids": [p1],
        "excluded": [{"session_id": demo, "reason": "final_demo"}],
        "notes": [NOTE_NO_VALIDATION],
        "accepted_trials": {
            "train": {"push": 1, "slow_wave": 1, "fast_wave": 1, "no_gesture": 1},
            "validation": {"push": 0, "slow_wave": 0, "fast_wave": 0, "no_gesture": 0},
            "test": {"push": 1, "slow_wave": 1, "fast_wave": 0, "no_gesture": 1}},
        "passed": True, "failures": []}
    assert second["held_out"] == "P2" and second["train_ids"] == [p1]
    assert second["test_ids"] == [p2] and second["passed"]


def test_cli_exits_1_when_a_fold_is_not_usable(tmp_path, capsys):
    write_session(tmp_path, participant_code="P1", start=at(1))
    write_session(tmp_path, participant_code="P2", recorder_code="P1", recorder_in_room=True,
                  start=at(2))
    assert main([str(tmp_path)]) == 1
    printed = capsys.readouterr().out
    assert "Fold P1: REJECTED" in printed and "failure, check 0" in printed
    assert "Fold P2: PASSED" in printed


def test_cli_exits_2_without_a_session(tmp_path, capsys):
    assert main([str(tmp_path)]) == 2
    assert main([str(tmp_path / "missing")]) == 2
    assert "no session found" in capsys.readouterr().out


def test_cli_exits_2_when_a_session_cannot_be_loaded(tmp_path, capsys):
    write_session(tmp_path, participant_code="P1", start=at(1))
    folder = write_session(tmp_path, participant_code="P2", start=at(2))
    path = os.path.join(folder, "session.json")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    del meta["participant_code"]
    write_session_json(path, meta)
    assert main([str(tmp_path)]) == 2
    printed = capsys.readouterr()
    assert path in printed.out and "'participant_code'" in printed.out
    assert "Traceback" not in printed.out + printed.err


def test_cli_prints_and_writes_all_three_comparisons_by_default(rooms, tmp_path, capsys):
    infos, s = rooms
    out = tmp_path.parent / "folds-all.json"
    assert main([str(tmp_path), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "== Held out day: 1 fold" in printed
    assert "== Held out participant: 4 folds" in printed
    assert "== Held out room: 3 folds" in printed
    assert "Fold R1 2026-12-05; R2 2026-12-06: PASSED" in printed
    assert f"excluded: {s['r6']} (one_recording_day" in printed
    folds = json.loads(out.read_text(encoding="utf-8"))["folds"]
    assert [f["comparison"] for f in folds] == (["held_out_day"] + ["held_out_participant"] * 4
                                                + ["held_out_room"] * 3)
    assert all(f["passed"] for f in folds)


def test_cli_one_comparison_without_a_fold_exits_1(tmp_path, capsys):
    write_session(tmp_path, participant_code="P1", room_id="R1", start=at(4))
    write_session(tmp_path, participant_code="P2", room_id="R6", start=at(5))
    assert main([str(tmp_path), "--comparison", "day"]) == 1
    assert "no fold: no room with cued trials on two recording days" in capsys.readouterr().out
    assert main([str(tmp_path), "--comparison", "room"]) == 0
    assert main([str(tmp_path)]) == 0  # the participant and room folds pass


def test_cli_refuses_output_in_the_repository(tmp_path, capsys):
    write_session(tmp_path, participant_code="P1", start=at(1))
    inside = os.path.join(os.path.dirname(__file__), "folds.json")
    with pytest.raises(SystemExit) as err:
        main([str(tmp_path), "--out", inside])
    assert err.value.code == 2 and "inside the repository" in capsys.readouterr().err
    assert not os.path.exists(inside)


def _fake_git(head, porcelain):
    def run(args, **kwargs):
        out = head if args[1] == "rev-parse" else porcelain
        return subprocess.CompletedProcess(args, 0, stdout=out + "\n", stderr="")
    return run


def test_code_commit_marks_uncommitted_changes(monkeypatch):
    head = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setattr(splits.subprocess, "run", _fake_git(head, ""))
    assert splits.code_commit() == head
    monkeypatch.setattr(splits.subprocess, "run", _fake_git(head, " M src/x.py"))
    assert splits.code_commit() == head + "-dirty"


def test_code_commit_is_unknown_without_git(monkeypatch):
    def missing(args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(splits.subprocess, "run", missing)
    assert splits.code_commit() == "unknown"

    def failing(args, **kwargs):
        raise subprocess.CalledProcessError(128, args)
    monkeypatch.setattr(splits.subprocess, "run", failing)
    assert splits.code_commit() == "unknown"


# -- the trials the windows hold (check 5 before training) ----------------------------------
@pytest.fixture(scope="module")
def windowed(tmp_path_factory):
    """Two synthetic sessions with receiver streams: P1 (trial 2 failed, trial 4 loses 40 %
    of its ids) and P3. Returns (infos, windows, the fold that holds out P3)."""
    root = tmp_path_factory.mktemp("windowed")
    make_synthetic_session(root, failed={2: "wrong_gesture"}, drop_in_trials=[4])
    other = make_synthetic_session(root, start_utc=datetime(2026, 12, 2, 9, tzinfo=timezone.utc))
    path = os.path.join(other, "session.json")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    meta["participant_code"] = "P3"  # the synthetic writer always writes P1
    write_session_json(path, meta)
    infos = load_session_infos(str(root))
    (fold,) = [f for f in held_out_participant_folds(infos) if f.held_out == "P3"]
    return infos, load_windows(str(root)), fold


def _used(windows, fold):
    return {"train": window_trials(windows.of_sessions(fold.train_ids)),
            "validation": window_trials(windows.of_sessions(fold.validation_ids)),
            "test": window_trials(windows.of_sessions(fold.test_ids))}


def test_window_trials_can_be_fewer_than_accepted_trials_and_pass_the_checks(windowed):
    infos, windows, fold = windowed
    accepted, _ = accepted_trials(fold, infos)
    used = _used(windows, fold)
    (p1,) = fold.train_ids
    assert [t for _, t, _ in accepted["train"]] == [1, 3, 4, 5, 6, 7, 8]
    assert [t for _, t, _ in used["train"]] == [1, 3, 5, 6, 7, 8]  # trial 4: missing_ids
    assert all(sid == p1 and type(t) is int and type(label) is str
               for sid, t, label in used["train"])
    assert set(used["train"]) < set(accepted["train"])
    assert used["test"] == accepted["test"] and used["validation"] == ()
    assert leakage_failures(fold, infos, used) == ()


def test_a_window_trial_moved_to_another_side_is_rejected_by_check_5(windowed):
    infos, windows, fold = windowed
    used = _used(windows, fold)
    moved = used["test"][0]
    leaking = {"train": used["train"] + (moved,), "validation": (), "test": used["test"][1:]}
    failures = leakage_failures(fold, infos, leaking)
    assert failures == (CheckFailure(5, f"train: trial {moved[1]} of session {moved[0]} is used, "
                                        "but the session is not in train"),)
