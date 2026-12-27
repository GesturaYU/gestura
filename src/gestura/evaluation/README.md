# Evaluation splits and leakage checks (GES-86, GES-100)

`splits.py` divides recorded sessions for evaluation as defined in
[`docs/evaluation-splits-v1.md`](../../../docs/evaluation-splits-v1.md) and checks every fold
for leakage before it may produce a result. It reads only `session.json` and `trials.csv` of
each session, never the receiver streams, so a split can be built and checked before any window
is made.

It covers:

- the **held-out day**, **held-out participant** and **held-out room** splits (protocol
  Sections 2.1–2.3), with validation sessions from the training side (Section 3): the held-out
  participant split in GES-86, the held-out day and held-out room splits in GES-100;
- leakage **checks 1–7** of Section 5 for every fold (checks 1, 2 and 5 in GES-86; checks 3, 4,
  6 and 7 and check 2 of the new splits in GES-100);
- the accepted trials per class of each side (Section 6, NFR-04 counts).

The held-out day rule follows the Sprint 6 decisions (GES-98, protocol Section 9): dates are
compared only within a room.

## Use from code

```python
from gestura.evaluation.splits import (accepted_trials, checked_folds,
                                       held_out_participant_folds, leakage_failures,
                                       load_session_infos, window_trials)
# also held_out_day_folds and held_out_room_folds, or FOLD_BUILDERS[comparison]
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
    fitted = {"normalizer": fold.train_ids}           # what was fitted, on which sessions
    if leakage_failures(fold, sessions, used, fitted):  # check 7
        continue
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
| `comparison` | `held_out_day`, `held_out_participant` or `held_out_room`. |
| `held_out` | The held-out participant code or room ID; for held-out day, the test days as `<room_id> <date>` pairs, separated by `; `. |
| `train_ids`, `validation_ids`, `test_ids` | Whole `session_id`s (a session is never divided, Section 1). `train_ids` and `validation_ids` together are the training side. |
| `validation_group` | The validation participant, room or `<room_id> <date>` pairs, or `None` when the validation set is empty. |
| `excluded` | `(session_id, reason)` for every session in none of the lists: `final_demo`, `continuous_no_gesture`, `held_out_recorder` (the held-out participant was the recorder in the room, Section 2.2) or `one_recording_day` (held-out day only, Section 2.1). The reasons are explained in `EXCLUDED_REASONS`. |
| `notes` | Why the validation set is empty (`validation empty: one training participant`, `… one training room`, `… no room has three recording days`), or `unusable: no training sessions`. |
| `usable` | False when the fold has no training sessions. |

How the folds are built:

| Rule | Value | Source |
|---|---|---|
| Sessions in every comparison | `room_role: dataset` and `session_type: cued_trials` | Sections 1 and 2 |

Held-out participant (`held_out_participant_folds`):

| Rule | Value | Source |
|---|---|---|
| Folds | One per participant code, sorted; test = all sessions of that participant | Section 2.2 |
| Training side | The other participants' sessions, except those in which the held-out participant was the recorder in the room (`recorder_code` is the held-out code and `recorder_in_room` is true). A self-recorded session is never left out by this rule. | Section 2.2 |
| Validation | All sessions of the first training participant after the held-out code, in cyclic order of the codes present (P3 held out: P4; P5 held out: P1). Empty when the training side has one participant. | Section 3 |

Held-out day (`held_out_day_folds`):

| Rule | Value | Source |
|---|---|---|
| Days | A room's days are the sorted `recording_date` values of its sessions. A room with one day is excluded (`one_recording_day`). | Sections 2.1, 9 |
| Folds | One fold, or none if no room has two days; test = each room's last day | Section 2.1 |
| Training side | Every other session of these rooms. The held-out unit is the pair (`room_id`, `recording_date`): a session of another room on a test date stays on the training side. | Sections 2.1, 9 |
| Validation | Each room's day before its last day, in rooms with at least three days. Empty when no room has three days. | Section 3 |

Held-out room (`held_out_room_folds`):

| Rule | Value | Source |
|---|---|---|
| Folds | One per room ID, sorted by number (R2 before R10); test = all sessions of that room | Section 2.3 |
| Training side | The other rooms' sessions | Section 2.3 |
| Validation | All sessions of the first training room after the held-out room, in cyclic order (as for participants). Empty when the training side has one room. | Section 3 |

In Sprint 6 no recognizer is selected: the validation sessions are added to training (protocol
Section 9). The folds still list them separately, so that the FR-25 selection in Sprint 7 can use
the same folds.

## Leakage checks

`leakage_failures(fold, sessions, trials=None, fitted=None)` runs the checks on any `Fold`, also
one built by hand: it does not trust the fold builder and looks every session up by
`session_id`. `fitted` maps everything that is fitted or chosen (a recognizer, normalization
statistics) to the `session_id`s it was computed from; check 7 runs only when it is given,
because nothing is fitted when the folds are built.
`checked_folds(folds, sessions)` gives `(passed, rejected)`; `rejected` holds each fold with its
`CheckFailure`s. **Only passed folds may produce a result** (Section 5).

| Check | Fails when |
|---|---|
| 0 | The fold is not usable: no training sessions. Not a Section 5 check. |
| 1 | A `session_id` is in more than one of train, validation and test (so a test session is in the final training set), or a `session_id` is not among the loaded sessions. |
| 2 | A training or validation session holds the held-out value. Held-out participant: it is of the held-out participant, or the held-out participant was the recorder in its room. Held-out day: it has the (`room_id`, `recording_date`) pair of a test session; the same date in another room passes. Held-out room: it is in the held-out room or the room of a test session. An unknown `comparison` fails. |
| 3 | A `final_demo` session is in train or validation. |
| 4 | A `continuous_no_gesture` session is on any side. |
| 5 | A trial that is used is failed in `trials.csv`, does not exist, has another `class_label` than `trials.csv`, or belongs to a session that is not on its side of the fold. The trials default to `accepted_trials(fold, sessions)`; before training, pass the trials of the windows (`window_trials`). |
| 6 | A `schema_version` is not `<major>.<minor>.<patch>`, or the sessions of the fold have different major versions. 1.1.0 and 1.2.0 sessions pass together: minor versions only add fields, and every field the splits use is read from each session (protocol Section 5). |
| 7 | Only with `fitted`: an entry records no `session_id`, or one of its sessions is a test session or not on the training side of the fold. |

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
python -m gestura.evaluation.splits "<private folder>\Gestura CSI Recordings" --comparison day --out "<private folder>\folds.json"
```

The path can be a session folder, a `sessions` folder or a dataset root. `--comparison` is
`day`, `participant`, `room` or `all` (the default: the three comparisons in that order). For a
comparison without a fold it prints why. Per fold it prints the held-out group, the validation group (or why there is none), the number of training, validation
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
| 1 | A fold was rejected or is not usable, or the comparisons asked for have no fold at all. |
| 2 | No session under the path; a session cannot be loaded (for example a missing field in `session.json`, or a `cued_trials` session without `trials.csv`), with the error naming the file; or `--out` inside the repository. |

## Later work

- The confidence intervals of Section 6.
- Model selection on the validation sessions (FR-25, Sprint 7).

## Tests

```
python -m pytest tests/evaluation
```

`tests/evaluation/test_splits.py` covers, on synthetic session metadata written with the
collection tool's writers: reading the metadata and its errors; the folds for five participants,
the Sprint 5 case and the recorder rule; the held-out day and held-out room folds on sessions
with several rooms and days (a room on one day, two or three days, the same date in two rooms,
a continuous and a `final_demo` session); leaking folds built by hand, each rejected with its
check number, among them one for each of checks 2 (per comparison), 3, 4, 6 and 7; accepted
trials and their counts; and the command line.

# Recognizer comparison (GES-90, GES-105)

`compare.py` runs the recognizers on the same folds of each comparison and scores them;
`report.py` turns the result into JSON and a Markdown summary; `metrics.py` holds the metrics.
They implement the metric definition of Section 6 of
[`docs/evaluation-splits-v1.md`](../../../docs/evaluation-splits-v1.md) for the held-out
participant, held-out day and held-out room comparisons (Section 2).

Sprint 6 settings (protocol Section 9): the three splits, each reported separately; no recognizer
is selected and the validation sessions are added to training; the model settings stay the fixed
Sprint 5 ones.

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
- **Folds:** the folds of `splits.py` for the comparison asked for: `compare(...,
  comparison="participant")`, `"day"` or `"room"`. `compare_all` runs several comparisons, by
  default these three in this order, on sessions and windows loaded once, and gives one
  `Comparison` per split; they are never averaged (Section 2.4). A fold gives a result only if it
  passes the leakage checks of Section 5 twice: on the accepted trials before any window is
  made, and on the trials of the windows actually used (`window_trials`); the second time,
  check 7 also verifies that the recognizers are fitted on sessions of the training side only (training and
  validation). Otherwise
  it is kept as rejected with its failures. A fold with no training or no test windows is rejected as not usable
  (check 0).
- **Windows:** `gestura.processing.load_windows` with `WindowConfig` defaults and no
  `Normalizer`. Each recognizer is fitted on the training and validation windows of the fold only
  and predicts the same test windows, in window order.
- **Validation added to training:** no recognizer is selected in Sprint 6, so the validation
  sessions of a fold are added to its training sessions, a recorded deviation from Section 3
  (GES-98). Each fold result records its `validation_ids` and `validation_use`: `added to
  training (GES-98, recorded deviation from Section 3)`, or `none` for a fold without validation
  sessions. The FR-25 selection is made in Sprint 7.

## Metrics

| Metric | Definition |
|---|---|
| Unit | One window per trial (the GES-87 default). Classes always in the order `push`, `slow_wave`, `fast_wave`, `no_gesture` (`CLASS_LABELS`). |
| Confusion matrix | 4×4 counts; rows are the true class, columns the predicted class. |
| Precision, recall, F1 | Per class, from the confusion matrix, with `zero_division=0`. |
| Macro-F1 | The unweighted mean of the per-class F1 over all four classes (NFR-01). A class with no true and no predicted window counts as 0. |
| Lowest per-class F1 | Reported with its class (NFR-02). In the pooled result of a recognizer with several seeds: the lowest of the seed-mean F1 values of the classes ("seed-averaged"). The fold tables show the lowest class F1 of any single seed ("worst seed"), so they can be lower for the same predictions. |
| Seeds | For the CNN, the mean and the sample standard deviation (ddof=1) of the macro-F1 over the seeds, and the confusion matrices of all seeds added up. |
| Difference (NFR-03) | Macro-F1 of a recognizer minus that of the threshold reference, pooled and per fold, on the same test windows; the seed mean for the CNN. Left out with a note when the threshold is not run. |

## Pooled result, confidence intervals and targets

The reported value of a comparison comes from the **pooled test predictions of all folds**
(GES-98, question 5; protocol Section 6). Each test session is in exactly one fold, so it counts
once.

| Value | How |
|---|---|
| Pooled scores | Confusion matrix, per-class precision, recall and F1, macro-F1 and lowest per-class F1 of all test predictions of the comparison. For the CNN, the mean over the seeds of the pooled values; the pooled macro-F1 of each seed is reported too. |
| 95 % CI of the macro-F1 | 2000 resamples of complete test sessions with replacement from the pooled set, percentile interval, random seed 0, so a run can be repeated. In each resample the CNN value is the mean over its seeds. |
| Difference from the threshold (NFR-03) | The pooled macro-F1 of the recognizer minus that of the threshold reference. Its 95 % CI is paired: every resample takes the same sessions for both. |
| One test session | The interval is `not available`, with the reason. |

With few test sessions the interval is approximate and can be too narrow. A rejected fold is not in
the pooled predictions; the notes say so.

The **targets** block of each comparison puts the pooled values next to the provisional targets of
protocol Section 2: macro-F1 ≥ 0.60 (held-out participant), ≥ 0.70 (held-out day) and ≥ 0.50
(held-out room) for NFR-01, lowest per-class F1 ≥ 0.40 for NFR-02 (given for held-out day only),
and a difference above 0 for NFR-03.

| Status | Meaning |
|---|---|
| `reached` | The pooled value and its whole 95 % CI are on the right side of the target. For NFR-02, for which no interval is defined, the value alone. |
| `below target` | The pooled value does not reach the target. |
| `not measured` | The result does not support a statement: the value reaches the target but its interval does not or is not available, a fold gave no result, or there is no value. The reason is given. |

No recognizer is selected in Sprint 6, so a status describes one recognizer and does not accept a
requirement.

Each fold also reports the windows of its test sessions that `gestura.processing` left out, per
reason (`failed_trial`, `short_cue`, `missing_ids`, `warm_up`, `sender_restart`, `no_packets`),
and the test windows used per class.

## Per-session table

For each comparison and model, the macro-F1 of every test session over all folds (the seed mean for the CNN,
with its SD), and the lowest, the highest and the spread (highest minus lowest) with the session
ids of the lowest and highest. On a tie, the session id that sorts first is named.

## Pooled confusion matrix

For each comparison and model, the confusion matrix of the pooled test predictions. For the CNN the
matrices of all seeds are added up, so the counts are windows × seeds.

## Command line

From the repository root, with `src` on the Python path (as for `splits.py`):

```
python -m gestura.evaluation.compare "<private folder>\Gestura CSI Recordings" --dataset-version csi-v3 --mantis-weights "<folder of the Mantis-8M weights>"
python -m gestura.evaluation.compare "<private folder>\Gestura CSI Recordings" --dataset-version csi-v3 --comparison room --models threshold,cnn --out "<private folder>\comparison.json"
```

| Option | Meaning |
|---|---|
| `--dataset-version` | Required: the name of the dataset version (`versions/<name>.json` under the dataset root, made with `python -m gestura.dataset.version`). Its files are checked before anything else is loaded. |
| `--comparison` | `participant`, `day`, `room` or `all` (the default: the three comparisons in that order). |
| `--models` | Comma-separated, from `threshold`, `cnn`, `mantis`; default all three. |
| `--mantis-weights` | Folder of the pre-trained Mantis-8M weights; required when `mantis` is run. |
| `--out` | Writes the full result as JSON. Refused inside the repository, because the session ids of real sessions stay in the private folder. |

The CNN and Mantis need `requirements-models.txt` (torch).

It prints a Markdown summary for the repository or a Confluence page: the versions (among them the
dataset version and its content SHA-256), the notes and the metric definition, then one section
per comparison: its notes, the pooled result, the targets and the pooled confusion matrices; per
fold the sessions, the validation sessions and how they were used, the macro-F1 of each model
(seed mean and SD), the lowest per-class F1, the difference from the threshold, the per-class F1
(seed mean) and the confusion matrices; then the per-session table with the spread and the
rejected folds. A comparison without a fold says why.

The summary has **no session ids, dates or participant and room codes**, like the summary of a
dataset version: sessions are numbered by start time, with the same numbers as in
`docs/dataset-versions/<name>.md`, and folds in the order of the JSON. The JSON holds the ids and
codes (`session_numbers` maps them to the numbers) and the full messages of rejected folds.

The JSON holds `dataset_version` and its `content_sha256`, `code_commit` (as in `splits.py`,
with `-dirty` for uncommitted changes), the settings page, the `schema_version` values of the
sessions, the models and seeds, the installed versions of numpy and scikit-learn (and of torch
and mantis-tsfm when installed), the Python version and platform, the metric definition, the
bootstrap settings and the notes. `comparisons` holds one key per comparison that was run (`held_out_participant`,
`held_out_day`, `held_out_room`), each with `pooled` (per model the pooled scores, `ci95`, the
paired `difference` with its `ci95`, the scores of every seed and the confusion matrix), `targets`
(value, target, status and reason) and, per fold: the comparison name, the held-out group,
the training, validation and test session ids, `validation_use`, per model the macro-F1 (mean,
SD, number of seeds), precision, recall, F1, lowest per-class F1 and confusion matrix of every
seed, the summed confusion matrix and the macro-F1 per test session; the NFR-03 differences,
the skipped windows per reason and the test windows per class. Each comparison
also holds its rejected folds with their failures, its per-session table and its own notes.

| Exit code | Meaning |
|---|---|
| 0 | Every fold gave a result. |
| 1 | A fold was rejected, or a comparison that was asked for has no fold with a result (for example held-out day when no room has two recording days). |
| 2 | No session under the path; the dataset version does not match the files or cannot be read (`VersionError`, with its message, before any training); a session cannot be loaded; `mantis` without `--mantis-weights`; or an invalid option (`--dataset-version` missing, an unknown model or comparison, `--out` inside the repository). |

## Notes written with every result

- No recognizer is selected in Sprint 6 (GES-98); the selection on validation (FR-25) is made in
  Sprint 7.
- The settings of every recognizer were fixed in advance (Confluence page "Sprint 5 Fixed Model
  Settings").
- The targets are for the selected recognizer; a target status does not accept a requirement.

Per comparison, the notes are worked out from its sessions, as counts without codes:

- sessions left out: how many sessions of the version are in no fold, and why (continuous
  recordings, the final demonstration room, or a room with one recording day in the held-out day
  comparison);
- validation: how many folds had validation sessions, and that they were added to training;
- rooms: the number of rooms and folds, and the test sessions per fold;
- the number of distinct (participant, room) pairs;
- overlap: for held-out participant, the share of test sessions whose room is also on the training
  side of their fold; for held-out room, the share whose participant is. The training side is
  training and validation;
- test sessions without a usable window and folds without a result, if there are any.

## Later work

- Model selection on validation sessions (FR-25, Sprint 7).

## Tests

```
python -m pytest tests/evaluation
```

They run without torch, on synthetic sessions (`gestura.processing.synthetic`) with fake
recognizers and stand-ins for `gestura.dataset.version` and `gestura.models.fixed`
(`tests/evaluation/compare_fakes.py`), so they also run before GES-85 is on main:

- `test_metrics.py`: the metrics on small hand-computed examples, among them the pooled macro-F1,
  its interval and the paired difference.
- `test_compare.py`: the runner: perfect and constant fakes, training only on training windows,
  the CNN seeds, the NFR-03 difference, skipped windows, rejected folds, check 7 on what the
  recognizers are fitted on, the three comparisons on sessions with several rooms and days (the
  folds of `splits.py`, fitting on training and validation windows, the recorded validation use),
  the Mantis weights check, and the dataset version (only its sessions are used; a `VersionError`
  or an unreadable session stops the run before any model is made); the pooled folds and the
  overlap counts on a hand-made fold set.
- `test_report.py`: the JSON and the summary, one part per comparison, the per-session table and spread, the pooled
  table, the targets (their numbers are compared with the protocol) and each status, the fixed and
  the derived notes, a summary without ids and codes, the library versions without torch, Python and the platform,
  the dataset version and its `content_sha256`, and the command line with its exit codes (a
  `VersionError` gives 2).
