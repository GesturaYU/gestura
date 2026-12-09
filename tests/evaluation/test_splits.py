"""GES-86: evaluation splits (docs/evaluation-splits-v1.md), on synthetic session metadata."""
import csv
import json
import os
from datetime import datetime, timezone

import pytest

from gestura.app.collection.session_files import (TrialRecord, new_session, session_dir,
                                                  to_rfc3339, write_session_json, write_trials_csv)
from gestura.evaluation.splits import SessionInfo, load_session_infos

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
