"""GES-86: evaluation splits (docs/evaluation-splits-v1.md), on synthetic session metadata."""
import csv
import json
import os
from datetime import datetime, timezone

import pytest

from gestura.app.collection.session_files import (TrialRecord, new_session, session_dir,
                                                  to_rfc3339, write_session_json, write_trials_csv)
from gestura.evaluation.splits import (NOTE_NO_VALIDATION, NOTE_UNUSABLE, SessionInfo,
                                       held_out_participant_folds, load_session_infos)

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
                          collection_tool_version="test", session_type=session_type)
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
        room_role="final_demo", session_type="cued_trials", schema_version="1.1.0",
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


def test_a_single_participant_gives_an_unusable_fold(tmp_path):
    write_session(tmp_path, participant_code="P1", start=at(1))
    write_session(tmp_path, participant_code="P2", recorder_code="P1", recorder_in_room=True,
                  start=at(2))
    folds = {f.held_out: f for f in held_out_participant_folds(load_session_infos(str(tmp_path)))}
    assert not folds["P1"].usable and folds["P1"].notes == (NOTE_UNUSABLE,)
    assert folds["P1"].train_ids == () and folds["P1"].validation_ids == ()
    assert folds["P2"].usable
