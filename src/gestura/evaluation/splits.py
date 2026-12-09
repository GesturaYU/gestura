"""Evaluation splits and leakage checks (GES-86).

Implements docs/evaluation-splits-v1.md. This module reads the session metadata that the
splits need (Section 4): `session.json` and `trials.csv` of each session, never the receiver
streams, so that a split can be built and checked before any window is made.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass

from gestura.processing import session_dirs

# Fields of session.json used by the splits (protocol Section 4).
SESSION_FIELDS = ("session_id", "recording_date", "participant_code", "recorder_code",
                  "recorder_in_room", "room_id", "room_role", "session_type", "schema_version")
# Columns of trials.csv used by the splits (protocol Section 4).
TRIAL_FIELDS = ("session_id", "trial_id", "class_label", "failed")
CONTINUOUS = "continuous_no_gesture"


@dataclass(frozen=True)
class SessionInfo:
    """The metadata of one session that the splits need (protocol Section 4).

    `trials` holds (trial_id, class_label, failed) per row of trials.csv, in file order.
    A continuous_no_gesture session has no trials.csv and no trials.
    """
    session_id: str
    recording_date: str
    participant_code: str
    recorder_code: str
    recorder_in_room: bool
    room_id: str
    room_role: str
    session_type: str
    schema_version: str
    trials: tuple = ()


def _missing(path, field):
    return ValueError(f"{path}: required field {field!r} is missing")


def _read_session_json(path):
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    for key in SESSION_FIELDS:
        if meta.get(key) is None:
            raise _missing(path, key)
    if not isinstance(meta["recorder_in_room"], bool):
        raise ValueError(f"{path}: field 'recorder_in_room' must be true or false, "
                         f"got {meta['recorder_in_room']!r}")
    return meta


def _read_trials_csv(path, session_id):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for key in TRIAL_FIELDS:
            if key not in (reader.fieldnames or ()):
                raise _missing(path, key)
        trials = []
        for line_no, row in enumerate(reader, start=2):
            for key in TRIAL_FIELDS:
                if not row.get(key):
                    raise ValueError(f"{path}, line {line_no}: required field {key!r} is empty")
            if row["session_id"] != session_id:
                raise ValueError(f"{path}, line {line_no}: field 'session_id' is "
                                 f"{row['session_id']!r}, but session.json has {session_id!r}")
            if row["failed"] not in ("true", "false"):
                raise ValueError(f"{path}, line {line_no}: field 'failed' must be true or false, "
                                 f"got {row['failed']!r}")
            try:
                trial_id = int(row["trial_id"])
            except ValueError:
                raise ValueError(f"{path}, line {line_no}: field 'trial_id' must be an integer, "
                                 f"got {row['trial_id']!r}") from None
            trials.append((trial_id, row["class_label"], row["failed"] == "true"))
    return tuple(trials)


def load_session_info(path):
    """Read session.json and trials.csv of one session folder into a SessionInfo."""
    meta = _read_session_json(os.path.join(path, "session.json"))
    trials_path = os.path.join(path, "trials.csv")
    if os.path.exists(trials_path):
        trials = _read_trials_csv(trials_path, meta["session_id"])
    elif meta["session_type"] == CONTINUOUS:
        trials = ()  # a continuous recording has no trials.csv (contract Section 3)
    else:
        raise FileNotFoundError(f"{trials_path}: a {meta['session_type']} session needs trials.csv")
    return SessionInfo(trials=trials, **{key: meta[key] for key in SESSION_FIELDS})


def load_session_infos(path):
    """SessionInfo of every session under `path` (a session folder, a `sessions` folder or a
    dataset root), sorted by folder name."""
    return [load_session_info(d) for d in session_dirs(path)]
