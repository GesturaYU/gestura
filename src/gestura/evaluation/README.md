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
- The confidence intervals of Section 6.

## Tests

```
python -m pytest tests/evaluation
```

`tests/evaluation/test_splits.py` covers, on synthetic session metadata written with the
collection tool's writers: reading the metadata and its errors; the folds for five participants,
the Sprint 5 case and the recorder rule; leaking folds built by hand, each rejected with its
check number; accepted trials and their counts; and the command line.

# Recognizer comparison (GES-90)

`compare.py` runs the recognizers on the same held-out participant folds and scores them;
`report.py` turns the result into JSON and a Markdown summary; `metrics.py` holds the metrics.
They implement the metric definition of Section 6 of
[`docs/evaluation-splits-v1.md`](../../../docs/evaluation-splits-v1.md) for the held-out
participant comparison (Section 2.2).

## What is compared

- **Data: a named dataset version, checked first.** Results are computed on a dataset version
  (GES-85, FR-30), never on whatever is in the folder. `compare(root, dataset_version, ...)`
  calls `gestura.dataset.version.load_version(root, dataset_version)`, which checks the files of
  the version against `versions/<name>.json` and raises `VersionError` if a file differs, is
  missing or is extra; then the run stops before any window is made or any model is trained.
  Only the session folders of the version are used for the folds and the windows; other
  sessions under the root are left out. The version name and its `content_sha256`
  (`read_version`) are reported with the result (protocol Section 6, "Versions"). A session of
  the version whose `session.json` or `trials.csv` cannot be read raises `SessionLoadError`
  (a `ValueError`), also before any training.
- **Recognizers:** the threshold reference (`threshold`), the CNN trained from scratch (`cnn`)
  and Mantis (`mantis`), each with the settings fixed in advance on the Confluence page "Sprint 5
  Fixed Model Settings" (`gestura.models.fixed.make_recognizer`). The CNN runs with seeds 0–4;
  the threshold rule and Mantis run once (seed 0).
- **Folds:** the held-out participant folds of `splits.py`. A fold gives a result only if it
  passes leakage checks 1, 2 and 5 twice: on the accepted trials before any window is made, and
  on the trials of the windows actually used (`window_trials`). Otherwise it is kept as rejected
  with its failures. A fold with no training or no test windows is rejected as not usable
  (check 0).
- **Windows:** `gestura.processing.load_windows` with `WindowConfig` defaults and no
  `Normalizer`. Each recognizer is fitted on the training windows of the fold only and predicts
  the same test windows, in window order.
- **No validation:** Sprint 5 has no validation sessions and no model selection. A fold with
  validation sessions stops the run with `NotImplementedError`: model selection on validation
  (FR-25) is Sprint 6 work.

## Metrics

| Metric | Definition |
|---|---|
| Unit | One window per trial (the GES-87 default). Classes always in the order `push`, `slow_wave`, `fast_wave`, `no_gesture` (`CLASS_LABELS`). |
| Confusion matrix | 4×4 counts; rows are the true class, columns the predicted class. |
| Precision, recall, F1 | Per class, from the confusion matrix, with `zero_division=0`. |
| Macro-F1 | The unweighted mean of the per-class F1 over all four classes (NFR-01). A class with no true and no predicted window counts as 0. |
| Lowest per-class F1 | Reported with its class (NFR-02); not claimed as met. |
| Seeds | For the CNN, the mean and the sample standard deviation (ddof=1) of the macro-F1 over the seeds, and the confusion matrices of all seeds added up. |
| Difference (NFR-03) | Macro-F1 of a recognizer minus that of the threshold reference, per fold, on the same test windows; the seed mean for the CNN. Left out with a note when the threshold is not run. |

The main result is **per fold**, because how folds are combined is open question 5.

Each fold also reports the windows of its test sessions that `gestura.processing` left out, per
reason (`failed_trial`, `short_cue`, `missing_ids`, `warm_up`, `sender_restart`, `no_packets`),
and the test windows used per class.

## Per-session table

For each model, the macro-F1 of every test session over all folds (the seed mean for the CNN,
with its SD), and the lowest, the highest and the spread (highest minus lowest) with the session
ids of the lowest and highest. On a tie, the session id that sorts first is named. With one
participant per room (Sprint 5), a participant's result also includes the difference between
rooms; the report says so.

## Pooled confusion matrix

For each model, the confusion matrices of all folds (and all seeds) added up. It is an
**overview only, not the official result**: pooling the test predictions of all folds is one of
the options of open question 5, which is decided in Sprint 6. For the CNN the counts are windows
× seeds.

## Command line

From the repository root, with `src` on the Python path (as for `splits.py`):

```
python -m gestura.evaluation.compare "<private folder>\Gestura CSI Recordings" --dataset-version csi-v1 --mantis-weights "<folder of the Mantis-8M weights>"
python -m gestura.evaluation.compare "<private folder>\Gestura CSI Recordings" --dataset-version csi-v1 --models threshold,cnn --out "<private folder>\comparison.json"
```

| Option | Meaning |
|---|---|
| `--dataset-version` | Required: the name of the dataset version (`versions/<name>.json` under the dataset root, made with `python -m gestura.dataset.version`). Its files are checked before anything else is loaded. |
| `--models` | Comma-separated, from `threshold`, `cnn`, `mantis`; default all three. |
| `--mantis-weights` | Folder of the pre-trained Mantis-8M weights; required when `mantis` is run. |
| `--out` | Writes the full result as JSON. Refused inside the repository, because the session ids of real sessions stay in the private folder. |

The CNN and Mantis need `requirements-models.txt` (torch).

It prints a Markdown summary for pasting into a Confluence page: the versions (among them the
dataset version and its content SHA-256), the notes, the metric definition, per fold the
macro-F1 of each model (seed mean and SD), the lowest per-class F1, the difference from the
threshold, the per-class F1 (seed mean) and the confusion matrices, then the per-session table
with the spread, the pooled matrices and the rejected folds.

The JSON holds `dataset_version` and its `content_sha256`, `code_commit` (as in `splits.py`,
with `-dirty` for uncommitted changes), the settings page, the `schema_version` values of the
sessions, the models and seeds, the installed versions of numpy and scikit-learn (and of torch
and mantis-tsfm when installed), the Python version and platform, the metric definition and,
per fold: the held-out code, the training and test session ids, per model the macro-F1 (mean,
SD, number of seeds), precision, recall, F1, lowest per-class F1 and confusion matrix of every
seed, the summed confusion matrix and the macro-F1 per test session; the NFR-03 differences,
the skipped windows per reason and the test windows per class. It also holds the rejected folds
with their failures, the per-session table, the pooled matrices with their label, and the
notes.

| Exit code | Meaning |
|---|---|
| 0 | Every fold gave a result. |
| 1 | A fold was rejected, no fold gave a result, or a fold has validation sessions (FR-25). |
| 2 | No session under the path; the dataset version does not match the files or cannot be read (`VersionError`, with its message, before any training); a session cannot be loaded; `mantis` without `--mantis-weights`; or an invalid option (`--dataset-version` missing, an unknown model, `--out` inside the repository). |

## Notes written with every result

- Sprint 5 has no validation and no model selection: model selection on validation (FR-25)
  moves to Sprint 6.
- The settings of every recognizer were fixed in advance (Confluence page "Sprint 5 Fixed Model
  Settings").
- The result checks the pipeline from recording to report; it is not a measurement against
  NFR-01 or NFR-02 (protocol Section 8).
- With one participant per room, each held-out participant fold also changes the room: a fold
  result and a per-session result include the room difference as well as the participant
  difference.
- Later work: confidence intervals (FR-32), the selection by validation macro-F1 (FR-25), the
  held-out day and held-out room comparisons, and how folds are combined (open question 5).

## Later work

- Confidence intervals from resampling complete test sessions (FR-32, NFR-01) and of the paired
  difference (NFR-03).
- The held-out day and held-out room comparisons, once their splits exist.
- How folds are combined into one value per comparison (open question 5).
- Model selection on validation sessions (FR-25, Sprint 6).

## Tests

```
python -m pytest tests/evaluation
```

They run without torch, on synthetic sessions (`gestura.processing.synthetic`) with fake
recognizers and stand-ins for `gestura.dataset.version` and `gestura.models.fixed`
(`tests/evaluation/compare_fakes.py`), so they also run before GES-85 is on main:

- `test_metrics.py`: the metrics on small hand-computed examples.
- `test_compare.py`: the runner: perfect and constant fakes, training only on training windows,
  the CNN seeds, the NFR-03 difference, skipped windows, rejected folds, the FR-25 stop, the
  Mantis weights check, and the dataset version (only its sessions are used; a `VersionError`
  or an unreadable session stops the run before any model is made).
- `test_report.py`: the JSON and the summary, the per-session table and spread, the pooled
  matrix label, the fixed notes, the library versions without torch, Python and the platform,
  the dataset version and its `content_sha256`, and the command line with its exit codes (a
  `VersionError` gives 2).
