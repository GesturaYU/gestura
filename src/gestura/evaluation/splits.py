r"""Evaluation splits and leakage checks (GES-86).

Implements docs/evaluation-splits-v1.md. This module reads the session metadata that the
splits need (Section 4): `session.json` and `trials.csv` of each session, never the receiver
streams, so that a split can be built and checked before any window is made. From it, it
builds the folds of the held-out participant comparison (Sections 2.2 and 3) as lists of
whole session_ids, as gestura.processing takes them, and runs leakage checks 1, 2 and 5 of
Section 5 on every fold before it may produce a result.

    python -m gestura.evaluation.splits <session folder | sessions folder | dataset root>
    python -m gestura.evaluation.splits <path> --out "<private folder>\folds.json"

Prints the folds, their accepted trials per class and whether they passed the checks. --out
writes the same as JSON (Section 6); it must be outside the repository, because the session
ids and codes of real sessions stay in the private folder. Exit code 0: every fold passed;
1: a fold was rejected or is not usable, or there is no fold; 2: no session under the path,
or a session cannot be loaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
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
HELD_OUT_PARTICIPANT = "held_out_participant"

# Why a session is left out of a fold.
EXCLUDED_REASONS = {
    "final_demo": "room_role is final_demo: never used for training or validation (Section 1)",
    "continuous_no_gesture": "continuous recording: not part of the classification splits "
                             "(Section 1)",
    "held_out_recorder": "the held-out participant was the recorder in the room (Section 2.2)",
}
NOTE_NO_VALIDATION = "validation empty: one training participant"
NOTE_UNUSABLE = "unusable: no training sessions"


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

    `train_ids` and `validation_ids` together are the training side; after model selection
    the validation sessions may count as training sessions (Section 3). `excluded` holds
    (session_id, reason) for every session that is in none of the lists, with a key of
    EXCLUDED_REASONS. A fold without training sessions is not usable (`usable` is false).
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


def _check_2(fold, by_id):
    """No training or validation session holds the held-out value (Section 5, check 2)."""
    if fold.comparison != HELD_OUT_PARTICIPANT:
        return [CheckFailure(2, f"check 2 is not implemented for {fold.comparison!r}")]
    failures = []
    for side in ("train", "validation"):
        for sid in _side_ids(fold)[side]:
            info = by_id.get(sid)
            if info is None:
                continue  # reported by check 1
            if info.participant_code == fold.held_out:
                failures.append(CheckFailure(
                    2, f"{side}: session {sid} is of the held-out participant {fold.held_out}"))
            if _held_out_recorder(info, fold.held_out):
                failures.append(CheckFailure(
                    2, f"{side}: in session {sid} the held-out participant {fold.held_out} "
                       "was the recorder in the room"))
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


def leakage_failures(fold, sessions, trials=None):
    """Run leakage checks 1, 2 and 5 of Section 5 on one fold; empty when all pass.

    The checks do not trust the fold builder: they take any Fold and look every session up
    by session_id in `sessions`. `trials` maps each side to the (session_id, trial_id,
    class_label) trials that will be used; by default the accepted trials of the fold.
    """
    by_id = {s.session_id: s for s in sessions}
    if trials is None:
        trials, _ = accepted_trials(fold, sessions)
    return tuple(_check_1(fold, by_id) + _check_2(fold, by_id) + _check_5(fold, trials, by_id))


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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", help="a session folder, a sessions folder or a dataset root")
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
    folds = held_out_participant_folds(sessions)
    passed, rejected = checked_folds(folds, sessions)
    failures_of = {id(f): () for f in passed}
    failures_of.update({id(f): failures for f, failures in rejected})
    reports = [fold_report(f, sessions, failures_of[id(f)]) for f in folds]
    schema_versions = sorted({s.schema_version for s in sessions})

    print(f"{len(sessions)} sessions, schema_version {', '.join(schema_versions)}; "
          f"{len(folds)} held-out participant folds")
    for r in reports:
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
    if not folds:
        print("no fold: no dataset session with cued trials")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"schema_versions": schema_versions, "code_commit": code_commit(),
                       "folds": reports}, f, indent=2)
            f.write("\n")
        print(f"\nsaved {args.out}")
    return 0 if folds and not rejected else 1


if __name__ == "__main__":
    raise SystemExit(main())
