r"""Evaluation splits and leakage checks (GES-86, GES-100).

Implements docs/evaluation-splits-v1.md. This module reads the session metadata that the
splits need (Section 4): `session.json` and `trials.csv` of each session, never the receiver
streams, so that a split can be built and checked before any window is made. From it, it
builds the folds of the held-out day, held-out participant and held-out room comparisons
(Sections 2 and 3) as lists of whole session_ids, as gestura.processing takes them, and runs
the leakage checks of Section 5 on every fold before it may produce a result.

    python -m gestura.evaluation.splits <session folder | sessions folder | dataset root>
    python -m gestura.evaluation.splits <path> --comparison day --out "<private folder>\folds.json"

Prints the folds of each comparison (all three by default), their accepted trials per class and
whether they passed the checks. --out writes the same as JSON (Section 6); it must be outside
the repository, because the session ids and codes of real sessions stay in the private folder.
Exit code 0: every fold passed; 1: a fold was rejected or is not usable, or there is no fold;
2: no session under the path, or a session cannot be loaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from dataclasses import dataclass

from gestura.app.collection.session_files import CLASS_LABELS
from gestura.processing import session_dirs
from gestura.processing.__main__ import REPO_ROOT, _inside

# Fields of session.json used by the splits (protocol Section 4).
SESSION_FIELDS = ("session_id", "recording_date", "participant_code", "recorder_code",
                  "recorder_in_room", "room_id", "room_role", "session_type", "schema_version")
# Columns of trials.csv used by the splits (protocol Section 4).
TRIAL_FIELDS = ("session_id", "trial_id", "class_label", "failed")
CONTINUOUS = "continuous_no_gesture"
CUED = "cued_trials"
DATASET = "dataset"
FINAL_DEMO = "final_demo"
HELD_OUT_DAY = "held_out_day"
HELD_OUT_PARTICIPANT = "held_out_participant"
HELD_OUT_ROOM = "held_out_room"
COMPARISONS = (HELD_OUT_DAY, HELD_OUT_PARTICIPANT, HELD_OUT_ROOM)

# Why a session is left out of a fold.
EXCLUDED_REASONS = {
    "final_demo": "room_role is final_demo: never used for training or validation (Section 1)",
    "continuous_no_gesture": "continuous recording: not part of the classification splits "
                             "(Section 1)",
    "held_out_recorder": "the held-out participant was the recorder in the room (Section 2.2)",
    "one_recording_day": "the room has one recording day: not part of the held-out day "
                         "comparison (Section 2.1)",
}
NOTE_NO_VALIDATION = "validation empty: one training participant"
NOTE_NO_VALIDATION_ROOM = "validation empty: one training room"
NOTE_NO_VALIDATION_DAY = "validation empty: no room has three recording days"
NOTE_UNUSABLE = "unusable: no training sessions"
SCHEMA_VERSION_RE = re.compile(r"(\d+)\.\d+\.\d+")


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
        trials, seen = [], {}  # seen: trial_id -> line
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
            if trial_id in seen:
                raise ValueError(f"{path}, line {line_no}: field 'trial_id' {trial_id} is "
                                 f"already on line {seen[trial_id]}")
            seen[trial_id] = line_no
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


# -- folds ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Fold:
    """One fold of a comparison. Every id list holds whole sessions (Section 1).

    `comparison` is one of COMPARISONS. `held_out` and `validation_group` name the groups: a
    participant code, a room_id, or for the held-out day comparison the "<room_id> <date>"
    pairs, separated by "; ". `train_ids` and `validation_ids` together are the training side;
    after model selection the validation sessions may count as training sessions (Section 3).
    `excluded` holds (session_id, reason) for every session that is in none of the lists, with
    a key of EXCLUDED_REASONS. A fold without training sessions is not usable (`usable` is
    false).
    """
    comparison: str
    held_out: str
    train_ids: tuple
    validation_ids: tuple
    validation_group: str | None
    test_ids: tuple
    excluded: tuple = ()
    notes: tuple = ()

    @property
    def usable(self):
        return bool(self.train_ids)


def _ineligible_reason(info):
    """Why a session is not part of the classification comparisons (Section 2), or None."""
    if info.session_type != CUED:
        return "continuous_no_gesture"
    if info.room_role != DATASET:
        return "final_demo"
    return None


def _held_out_recorder(info, code):
    """True if the participant `code` was in the room as the recorder (Section 2.2)."""
    return info.recorder_in_room and info.recorder_code == code


def held_out_participant_folds(sessions):
    """Leave-one-participant-out folds (Section 2.2), one per participant code, sorted.

    Test: all sessions of the held-out participant. Training side: the sessions of the other
    participants, except those in which the held-out participant was the recorder in the
    room. Validation (Section 3): all sessions of the first training participant after the
    held-out code in cyclic order; empty when the training side has one participant
    (Section 8, Sprint 5).
    """
    sessions = list(sessions)
    ineligible = [(s.session_id, r) for s in sessions if (r := _ineligible_reason(s))]
    eligible = [s for s in sessions if _ineligible_reason(s) is None]
    codes = sorted({s.participant_code for s in eligible})
    folds = []
    for i, code in enumerate(codes):
        test = [s for s in eligible if s.participant_code == code]
        others = [s for s in eligible if s.participant_code != code]
        recorder = [s for s in others if _held_out_recorder(s, code)]
        side = [s for s in others if not _held_out_recorder(s, code)]
        side_codes = {s.participant_code for s in side}
        cyclic = codes[i + 1:] + codes[:i]
        notes = []
        if len(side_codes) > 1:
            group = next(c for c in cyclic if c in side_codes)
        else:
            group = None
            notes.append(NOTE_UNUSABLE if not side else NOTE_NO_VALIDATION)
        folds.append(Fold(
            comparison=HELD_OUT_PARTICIPANT,
            held_out=code,
            train_ids=tuple(s.session_id for s in side if s.participant_code != group),
            validation_ids=tuple(s.session_id for s in side if s.participant_code == group),
            validation_group=group,
            test_ids=tuple(s.session_id for s in test),
            excluded=tuple(ineligible) + tuple((s.session_id, "held_out_recorder")
                                               for s in recorder),
            notes=tuple(notes)))
    return folds


def room_key(room_id):
    """Sort key for room ids: R2 before R10. Ids that are not R<n> sort after, by text."""
    m = re.fullmatch(r"R(\d+)", room_id)
    return (0, int(m.group(1)), "") if m else (1, 0, room_id)


def _pairs(pairs):
    """(room_id, date) pairs as "R1 2026-12-20; R2 2026-12-21", in room_key order."""
    ordered = sorted(pairs, key=lambda p: (room_key(p[0]), p[1]))
    return "; ".join(f"{room} {date}" for room, date in ordered)


def held_out_day_folds(sessions):
    """The held-out day fold (Section 2.1, GES-98 questions 1 and 3); empty if no room has two
    recording days.

    A room's days are the sorted recording_date values of its sessions. Test: the sessions on
    each room's last day; the held-out unit is the pair (room_id, recording_date), so sessions
    of other rooms on that date stay on the training side. Validation (Section 3): the sessions
    on the day before the last day, in rooms with at least three days (with three days, the
    second day). Training: the other days. A room with one recording day is left out of this
    comparison. One fold, which holds the last day of every room.
    """
    sessions = list(sessions)
    excluded = [(s.session_id, r) for s in sessions if (r := _ineligible_reason(s))]
    eligible = [s for s in sessions if _ineligible_reason(s) is None]
    days = {}
    for s in eligible:
        days.setdefault(s.room_id, set()).add(s.recording_date)
    days = {room: sorted(dates) for room, dates in days.items()}
    excluded += [(s.session_id, "one_recording_day") for s in eligible
                 if len(days[s.room_id]) < 2]
    rooms = [room for room in days if len(days[room]) >= 2]
    if not rooms:
        return []
    test_pairs = {(room, days[room][-1]) for room in rooms}
    validation_pairs = {(room, days[room][-2]) for room in rooms if len(days[room]) >= 3}

    def side_of(s):
        pair = (s.room_id, s.recording_date)
        if pair in test_pairs:
            return "test"
        if pair in validation_pairs:
            return "validation"
        return "train"

    used = [s for s in eligible if s.room_id in rooms]
    ids = {side: tuple(s.session_id for s in used if side_of(s) == side) for side in SIDES}
    notes = () if validation_pairs else (NOTE_NO_VALIDATION_DAY,)
    return [Fold(
        comparison=HELD_OUT_DAY,
        held_out=_pairs(test_pairs),
        train_ids=ids["train"],
        validation_ids=ids["validation"],
        validation_group=_pairs(validation_pairs) or None,
        test_ids=ids["test"],
        excluded=tuple(excluded),
        notes=notes)]


def held_out_room_folds(sessions):
    """Leave-one-room-out folds (Section 2.3), one per dataset room, in room_key order.

    Test: all sessions of the held-out room. Training side: the sessions of the other rooms.
    Validation (Section 3): all sessions of the first training room after the held-out room in
    cyclic order; empty when the training side has one room.
    """
    sessions = list(sessions)
    ineligible = tuple((s.session_id, r) for s in sessions if (r := _ineligible_reason(s)))
    eligible = [s for s in sessions if _ineligible_reason(s) is None]
    rooms = sorted({s.room_id for s in eligible}, key=room_key)
    folds = []
    for i, room in enumerate(rooms):
        side = [s for s in eligible if s.room_id != room]
        side_rooms = {s.room_id for s in side}
        notes = []
        if len(side_rooms) > 1:
            group = next(r for r in rooms[i + 1:] + rooms[:i] if r in side_rooms)
        else:
            group = None
            notes.append(NOTE_UNUSABLE if not side else NOTE_NO_VALIDATION_ROOM)
        folds.append(Fold(
            comparison=HELD_OUT_ROOM,
            held_out=room,
            train_ids=tuple(s.session_id for s in side if s.room_id != group),
            validation_ids=tuple(s.session_id for s in side if s.room_id == group),
            validation_group=group,
            test_ids=tuple(s.session_id for s in eligible if s.room_id == room),
            excluded=ineligible,
            notes=tuple(notes)))
    return folds


FOLD_BUILDERS = {HELD_OUT_DAY: held_out_day_folds,
                 HELD_OUT_PARTICIPANT: held_out_participant_folds,
                 HELD_OUT_ROOM: held_out_room_folds}


# -- accepted trials (Sections 1 and 6) -----------------------------------------------------
SIDES = ("train", "validation", "test")


def _side_ids(fold):
    return {"train": fold.train_ids, "validation": fold.validation_ids, "test": fold.test_ids}


def accepted_trials(fold, sessions):
    """The trials of each side of a fold, without failed trials (Section 1).

    Returns (trials, counts): trials[side] is a tuple of (session_id, trial_id, class_label)
    in fold and file order; counts[side] is the number of accepted trials per class (Section 6,
    NFR-04), with every class of CLASS_LABELS present. A session_id that is not in `sessions`
    gives no trials here; leakage check 1 reports it.
    """
    by_id = {s.session_id: s for s in sessions}
    trials, counts = {}, {}
    for side, ids in _side_ids(fold).items():
        rows = tuple((sid, trial_id, label)
                     for sid in ids if sid in by_id
                     for trial_id, label, failed in by_id[sid].trials if not failed)
        trials[side] = rows
        counts[side] = {c: sum(1 for _, _, label in rows if label == c) for c in CLASS_LABELS}
    return trials, counts


def window_trials(windows):
    """The trials that a gestura.processing Windows object actually holds, as
    (session_id, trial_id, class_label) in window order, each trial once.

    gestura.processing leaves out more windows than the failed trials (short_cue,
    missing_ids, warm_up, sender_restart, no_packets), so these can be fewer than
    accepted_trials. Pass them per side to leakage_failures before training, so that check 5
    runs on the trials that are used.
    """
    seen = {}
    for sid, tid, label in zip(windows.session_id, windows.trial_id, windows.class_label):
        seen.setdefault((str(sid), int(tid)), str(label))  # sliding windows: one entry per trial
    return tuple((sid, tid, label) for (sid, tid), label in seen.items())


# -- leakage checks (Section 5) -------------------------------------------------------------
@dataclass(frozen=True)
class CheckFailure:
    """A failed check: `check` is the number of the check in Section 5, or 0 when the fold
    is not usable (no training sessions)."""
    check: int
    message: str


def _check_1(fold, by_id):
    """No session in more than one of train, validation and test, and no test session in the
    final training set (train + validation, Section 3). Every session_id must be known."""
    failures = []
    sides = _side_ids(fold)
    for side, ids in sides.items():
        for sid in ids:
            if sid not in by_id:
                failures.append(CheckFailure(1, f"{side}: unknown session_id {sid!r}"))
    for i, a in enumerate(SIDES):
        for b in SIDES[i + 1:]:
            for sid in sorted(set(sides[a]) & set(sides[b])):
                failures.append(CheckFailure(1, f"session {sid} is in both {a} and {b}"))
    return failures


def _training_side(fold, by_id):
    """(side, session_id, info) of every known training and validation session."""
    for side in ("train", "validation"):
        for sid in _side_ids(fold)[side]:
            if sid in by_id:  # an unknown id is reported by check 1
                yield side, sid, by_id[sid]


def _check_2_participant(fold, by_id):
    failures = []
    for side, sid, info in _training_side(fold, by_id):
        if info.participant_code == fold.held_out:
            failures.append(CheckFailure(
                2, f"{side}: session {sid} is of the held-out participant {fold.held_out}"))
        if _held_out_recorder(info, fold.held_out):
            failures.append(CheckFailure(
                2, f"{side}: in session {sid} the held-out participant {fold.held_out} "
                   "was the recorder in the room"))
    return failures


def _check_2_day(fold, by_id):
    """The held-out unit is the pair (room_id, recording_date) of a test session (GES-98,
    questions 1 and 3): the same date in another room is not leakage."""
    test_pairs = {(by_id[sid].room_id, by_id[sid].recording_date)
                  for sid in fold.test_ids if sid in by_id}
    return [CheckFailure(2, f"{side}: session {sid} is in room {info.room_id} on "
                            f"{info.recording_date}, a test day of that room")
            for side, sid, info in _training_side(fold, by_id)
            if (info.room_id, info.recording_date) in test_pairs]


def _check_2_room(fold, by_id):
    held = {fold.held_out} | {by_id[sid].room_id for sid in fold.test_ids if sid in by_id}
    return [CheckFailure(2, f"{side}: session {sid} is in the held-out room {info.room_id}")
            for side, sid, info in _training_side(fold, by_id) if info.room_id in held]


_CHECK_2 = {HELD_OUT_DAY: _check_2_day, HELD_OUT_PARTICIPANT: _check_2_participant,
            HELD_OUT_ROOM: _check_2_room}


def _check_2(fold, by_id):
    """No training or validation session holds the held-out value (Section 5, check 2)."""
    if fold.comparison not in _CHECK_2:
        return [CheckFailure(2, f"unknown comparison {fold.comparison!r}")]
    return _CHECK_2[fold.comparison](fold, by_id)


def _check_3(fold, by_id):
    """No final_demo session in training or validation."""
    return [CheckFailure(3, f"{side}: session {sid} is a final_demo session")
            for side, sid, info in _training_side(fold, by_id) if info.room_role == FINAL_DEMO]


def _check_4(fold, by_id):
    """No continuous_no_gesture session on any side of a classification split."""
    return [CheckFailure(4, f"{side}: session {sid} is a continuous_no_gesture session")
            for side, ids in _side_ids(fold).items() for sid in ids
            if sid in by_id and by_id[sid].session_type == CONTINUOUS]


def _check_6(fold, by_id):
    """All sessions of the fold have the same major schema version.

    Minor versions only add fields (1.1.0 recorder_code, 1.2.0 placement.layout), and every
    field the splits use is read from each session, so a 1.1.0 and a 1.2.0 session can be in
    one evaluation (protocol Section 5, check 6).
    """
    versions = sorted({by_id[sid].schema_version for ids in _side_ids(fold).values()
                       for sid in ids if sid in by_id})
    matches = {v: SCHEMA_VERSION_RE.fullmatch(v) for v in versions}
    failures = [CheckFailure(6, f"schema_version {v!r} is not <major>.<minor>.<patch>")
                for v, m in matches.items() if m is None]
    if len({m.group(1) for m in matches.values() if m}) > 1:
        failures.append(CheckFailure(
            6, "the sessions have different major schema versions: " + ", ".join(versions)))
    return failures


def _check_7(fold, fitted):
    """Everything fitted or chosen records its session_ids, all of them training or validation
    sessions of the fold (Section 3)."""
    failures = []
    test = set(fold.test_ids)
    training_side = set(fold.train_ids) | set(fold.validation_ids)
    for name, ids in fitted.items():
        ids = tuple(ids or ())
        if not ids:
            failures.append(CheckFailure(7, f"{name}: records no session_id"))
        for sid in ids:
            if sid in test:
                failures.append(CheckFailure(7, f"{name}: computed from test session {sid}"))
            elif sid not in training_side:
                failures.append(CheckFailure(
                    7, f"{name}: computed from session {sid}, which is not a training or "
                       "validation session of the fold"))
    return failures


def _check_5(fold, trials, by_id):
    """Every listed trial exists, belongs to a session of its side of the fold, has the
    class_label of trials.csv and is not failed."""
    failures = []
    sides = _side_ids(fold)
    for side, rows in trials.items():
        side_ids = set(sides.get(side, ()))
        for sid, trial_id, label in rows:
            if sid not in side_ids:
                failures.append(CheckFailure(
                    5, f"{side}: trial {trial_id} of session {sid} is used, but the session "
                       f"is not in {side}"))
            info = by_id.get(sid)
            found = [(l, failed) for t, l, failed in info.trials if t == trial_id] if info else []
            if not found:
                failures.append(CheckFailure(
                    5, f"{side}: trial {trial_id} of session {sid} does not exist"))
                continue
            if any(l != label for l, _ in found):
                failures.append(CheckFailure(
                    5, f"{side}: trial {trial_id} of session {sid} is listed as {label!r}, "
                       f"but trials.csv has {found[0][0]!r}"))
            if any(failed for _, failed in found):
                failures.append(CheckFailure(
                    5, f"{side}: trial {trial_id} of session {sid} is failed"))
    return failures


def leakage_failures(fold, sessions, trials=None, fitted=None):
    """Run the leakage checks of Section 5 on one fold; empty when all pass.

    The checks do not trust the fold builder: they take any Fold and look every session up
    by session_id in `sessions`. `trials` maps each side to the (session_id, trial_id,
    class_label) trials that will be used; by default the accepted trials of the fold.
    `fitted` maps everything that is fitted or chosen (a recognizer, normalization statistics,
    a threshold) to the session_ids it was computed from; check 7 runs only when it is given,
    because nothing is fitted when the folds are built.
    """
    by_id = {s.session_id: s for s in sessions}
    if trials is None:
        trials, _ = accepted_trials(fold, sessions)
    failures = (_check_1(fold, by_id) + _check_2(fold, by_id) + _check_3(fold, by_id)
                + _check_4(fold, by_id) + _check_5(fold, trials, by_id) + _check_6(fold, by_id))
    if fitted is not None:
        failures += _check_7(fold, fitted)
    return tuple(failures)


def checked_folds(folds, sessions):
    """Split folds into (passed, rejected) before any result is computed.

    Only folds in `passed` may produce a result (Section 5: if a check fails, no result of
    that fold is reported). `rejected` holds (fold, failures) for every fold that fails a
    leakage check or is not usable (check 0).
    """
    sessions = list(sessions)
    passed, rejected = [], []
    for fold in folds:
        failures = leakage_failures(fold, sessions)
        if not fold.usable:
            failures = (CheckFailure(0, "the fold is not usable: no training sessions"),) + failures
        if failures:
            rejected.append((fold, failures))
        else:
            passed.append(fold)
    return passed, rejected


# -- command line ---------------------------------------------------------------------------
def code_commit():
    """The commit of the evaluation code (Section 6), with "-dirty" when the working tree has
    uncommitted changes, or "unknown" when git is not available."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    if not commit:
        return "unknown"
    return commit + "-dirty" if dirty else commit


def fold_report(fold, sessions, failures):
    """One fold as a JSON-ready dict (Section 6, the part GES-86 covers)."""
    _, counts = accepted_trials(fold, sessions)
    return {
        "comparison": fold.comparison,
        "held_out": fold.held_out,
        "validation_group": fold.validation_group,
        "train_ids": list(fold.train_ids),
        "validation_ids": list(fold.validation_ids),
        "test_ids": list(fold.test_ids),
        "excluded": [{"session_id": sid, "reason": reason} for sid, reason in fold.excluded],
        "notes": list(fold.notes),
        "accepted_trials": counts,
        "passed": not failures,
        "failures": [{"check": f.check, "message": f.message} for f in failures],
    }


def _counts_line(counts):
    return ", ".join(f"{c} {n}" for c, n in counts.items())


CLI_COMPARISONS = {"day": (HELD_OUT_DAY,), "participant": (HELD_OUT_PARTICIPANT,),
                   "room": (HELD_OUT_ROOM,), "all": COMPARISONS}
NO_FOLD = {HELD_OUT_DAY: "no room with cued trials on two recording days",
           HELD_OUT_PARTICIPANT: "no dataset session with cued trials",
           HELD_OUT_ROOM: "no dataset session with cued trials"}


def _print_fold(r):
    print(f"\nFold {r['held_out']}: {'PASSED' if r['passed'] else 'REJECTED'}")
    group = r["validation_group"] or f"none ({'; '.join(r['notes'])})"
    print(f"  validation: {group}")
    print(f"  sessions: train {len(r['train_ids'])}, validation {len(r['validation_ids'])}, "
          f"test {len(r['test_ids'])}")
    for side in SIDES:
        print(f"  accepted trials, {side}: {_counts_line(r['accepted_trials'][side])}")
    for e in r["excluded"]:
        print(f"  excluded: {e['session_id']} ({e['reason']}: "
              f"{EXCLUDED_REASONS[e['reason']]})")
    for f in r["failures"]:
        print(f"  failure, check {f['check']}: {f['message']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", help="a session folder, a sessions folder or a dataset root")
    p.add_argument("--comparison", choices=list(CLI_COMPARISONS), default="all",
                   help="held-out day, participant or room, or all three (default)")
    p.add_argument("--out", help=".json file outside the repository")
    args = p.parse_args(argv)
    if args.out and _inside(args.out, REPO_ROOT):
        p.error("--out is inside the repository; session ids and codes of real sessions stay "
                "in private storage")
    if not os.path.isdir(args.path) or not session_dirs(args.path):
        print(f"no session found under {args.path}")
        return 2

    try:
        sessions = load_session_infos(args.path)
    except (ValueError, FileNotFoundError) as err:
        print(f"cannot load the sessions: {err}")
        return 2
    schema_versions = sorted({s.schema_version for s in sessions})
    print(f"{len(sessions)} sessions, schema_version {', '.join(schema_versions)}")
    reports = []
    for comparison in CLI_COMPARISONS[args.comparison]:
        reports += _run_comparison(comparison, sessions)

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"schema_versions": schema_versions, "code_commit": code_commit(),
                       "folds": reports}, f, indent=2)
            f.write("\n")
        print(f"\nsaved {args.out}")
    return 0 if reports and all(r["passed"] for r in reports) else 1


def _run_comparison(comparison, sessions):
    """Build and check the folds of one comparison, print them and return their reports."""
    folds = FOLD_BUILDERS[comparison](sessions)
    passed, rejected = checked_folds(folds, sessions)
    failures_of = {id(f): () for f in passed}
    failures_of.update({id(f): failures for f, failures in rejected})
    name = comparison.replace("_", " ").capitalize()
    print(f"\n== {name}: {len(folds)} fold{'' if len(folds) == 1 else 's'}")
    if not folds:
        print(f"no fold: {NO_FOLD[comparison]}")
    reports = [fold_report(f, sessions, failures_of[id(f)]) for f in folds]
    for r in reports:
        _print_fold(r)
    return reports


if __name__ == "__main__":
    raise SystemExit(main())
