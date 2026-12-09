# Evaluation splits and leakage checks (GES-86)

`splits.py` divides recorded sessions for evaluation as defined in
[`docs/evaluation-splits-v1.md`](../../../docs/evaluation-splits-v1.md) and checks every fold
for leakage before it may produce a result. It reads only `session.json` and `trials.csv` of
each session, never the receiver streams, so a split can be built and checked before any window
is made.

GES-86 covers:

- the **held-out participant** split (protocol Section 2.2), with validation sessions from the
  training side (Section 3);
- leakage **checks 1, 2 and 5** of Section 5 for every fold;
- the accepted trials per class of each side (Section 6, NFR-04 counts).

## Use from code

```python
from gestura.evaluation.splits import (accepted_trials, checked_folds,
                                       held_out_participant_folds, leakage_failures,
                                       load_session_infos, window_trials)
from gestura.processing import Normalizer, load_windows

root = "<private folder>/Gestura CSI Recordings"
sessions = load_session_infos(root)                  # session.json + trials.csv only
folds = held_out_participant_folds(sessions)
passed, rejected = checked_folds(folds, sessions)    # only passed folds may give a result
windows = load_windows([root])
for fold in passed:
    _, counts = accepted_trials(fold, sessions)       # per side, failed trials left out
    sides = {"train": windows.of_sessions(fold.train_ids),
             "validation": windows.of_sessions(fold.validation_ids),
             "test": windows.of_sessions(fold.test_ids)}
    used = {side: window_trials(w) for side, w in sides.items()}
    if leakage_failures(fold, sessions, used):        # check 5 on the trials actually used
        continue                                      # no result for this fold
    norm = Normalizer.fit(windows, fold.train_ids)    # statistics from training only
    train = norm.transform(sides["train"])
    test = norm.transform(sides["test"])
```

`gestura.processing` leaves out the windows of failed trials (`failed_trial`), but also windows
for `short_cue`, `missing_ids`, `warm_up`, `sender_restart` and `no_packets`. The windows of a
fold can therefore hold fewer trials than `accepted_trials`, which counts the trials in
`trials.csv`. `window_trials(windows)` gives the trials that the windows actually hold, as
`(session_id, trial_id, class_label)`, one entry per trial also for sliding windows; check 5 is
run on these before any training.

## Folds

| Field | Content |
|---|---|
| `comparison`, `held_out` | `held_out_participant` and the held-out participant code. |
| `train_ids`, `validation_ids`, `test_ids` | Whole `session_id`s (a session is never divided, Section 1). `train_ids` and `validation_ids` together are the training side. |
| `validation_group` | The validation participant, or `None` when the validation set is empty. |
| `excluded` | `(session_id, reason)` for every session in none of the lists: `final_demo`, `continuous_no_gesture`, or `held_out_recorder` (the held-out participant was the recorder in the room, Section 2.2). The reasons are explained in `EXCLUDED_REASONS`. |
| `notes` | `validation empty: one training participant` or `unusable: no training sessions`. |
| `usable` | False when the fold has no training sessions. |

How the folds are built:

| Rule | Value | Source |
|---|---|---|
| Sessions in the comparison | `room_role: dataset` and `session_type: cued_trials` | Sections 1 and 2 |
| Folds | One per participant code, sorted; test = all sessions of that participant | Section 2.2 |
| Training side | The other participants' sessions, except those in which the held-out participant was the recorder in the room (`recorder_code` is the held-out code and `recorder_in_room` is true). A self-recorded session is never left out by this rule. | Section 2.2 |
| Validation | All sessions of the first training participant after the held-out code, in cyclic order of the codes present (P3 held out: P4; P5 held out: P1). Empty when the training side has one participant. | Section 3 |

## Leakage checks

`leakage_failures(fold, sessions, trials=None)` runs the checks on any `Fold`, also one built by
hand: it does not trust the fold builder and looks every session up by `session_id`.
`checked_folds(folds, sessions)` gives `(passed, rejected)`; `rejected` holds each fold with its
`CheckFailure`s. **Only passed folds may produce a result** (Section 5).

| Check | Fails when |
|---|---|
| 0 | The fold is not usable: no training sessions. Not a Section 5 check. |
| 1 | A `session_id` is in more than one of train, validation and test (so a test session is in the final training set), or a `session_id` is not among the loaded sessions. |
| 2 | A training or validation session is of the held-out participant, or the held-out participant was the recorder in its room. Other comparisons fail this check until their check 2 exists. |
| 5 | A trial that is used is failed in `trials.csv`, does not exist, has another `class_label` than `trials.csv`, or belongs to a session that is not on its side of the fold. The trials default to `accepted_trials(fold, sessions)`; before training, pass the trials of the windows (`window_trials`). |

## Sprint 5

The Sprint 5 sessions are one self-recorded participant in each of two rooms (protocol Section
8). The held-out participant comparison then has two folds. The training side of each fold has
one participant, so the validation set is empty and the fold notes it: models are trained
without validation, no model selection is made, and the settings are fixed in advance (decided
8–9 Dec). Each fold also changes the room, so the result checks the pipeline from recording to
report; it is not a measurement against the targets of Section 2.

## Command line

From the repository root, with `src` on the Python path (`$env:PYTHONPATH="src"` in PowerShell,
`PYTHONPATH=src` in front of the command on macOS and Linux):

```
python -m gestura.evaluation.splits "<private folder>\Gestura CSI Recordings"
python -m gestura.evaluation.splits "<private folder>\Gestura CSI Recordings" --out "<private folder>\folds.json"
```

The path can be a session folder, a `sessions` folder or a dataset root. Per fold it prints the
held-out code, the validation group (or why there is none), the number of training, validation
and test sessions, the accepted trials per class per side, the excluded sessions with their
reason, and PASSED or REJECTED with the failures.

`--out` writes the same as JSON (Section 6, the part GES-86 covers): per fold the comparison,
the held-out code, the validation group, the training, validation and test `session_id`s, the
excluded sessions, the notes, the accepted trials per class per side, `passed` and the failures;
for the whole run the `schema_version` values of the sessions and the commit of the evaluation
code (`git rev-parse HEAD`, with `-dirty` appended when `git status --porcelain` shows
uncommitted changes, or `unknown` when git is not available). It is refused inside the
repository, because the session ids and codes of real sessions stay in the private folder.

| Exit code | Meaning |
|---|---|
| 0 | Every fold passed. |
| 1 | A fold was rejected or is not usable, or there is no fold. |
| 2 | No session under the path; a session cannot be loaded (for example a missing field in `session.json`, or a `cued_trials` session without `trials.csv`), with the error naming the file; or `--out` inside the repository. |

## Later work

- The held-out day (Section 2.1) and held-out room (Section 2.3) splits.
- Checks 3 (no `final_demo` session in training or validation), 4 (no `continuous_no_gesture`
  session in a classification split), 6 (one `schema_version`) and 7 (everything fitted records
  its `session_id`s). The split already leaves `final_demo` and `continuous_no_gesture` sessions
  out, but checks 3 and 4 do not yet verify it.
- The metrics and confidence intervals of Section 6.

## Tests

```
python -m pytest tests/evaluation
```

`tests/evaluation/test_splits.py` covers, on synthetic session metadata written with the
collection tool's writers: reading the metadata and its errors; the folds for five participants,
the Sprint 5 case and the recorder rule; leaking folds built by hand, each rejected with its
check number; accepted trials and their counts; and the command line.
