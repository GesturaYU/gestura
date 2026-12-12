# CSI evaluation splits (v1)

**Jira:** GES-74; decisions before real collection: GES-81 (Section 8). Uses the session contract docs/csi-session-contract-v1.md (schema 1.1.0).

This protocol defines how recorded sessions are divided for evaluation so that no information from test sessions reaches training. It is agreed before real data collection starts. GES-86 implements the split code (UC22) for the held-out participant split and checks 1, 2 and 5 of Section 5; the rest is later work (Section 7).

**Sources:**

- The session contract, [docs/csi-session-contract-v1.md](csi-session-contract-v1.md), Sections 2 and 3 (host records; session layout, metadata and evaluation groups).
- The recording procedure (GES-73), Confluence page [Recording Procedure and Consent Form](https://gestura-se4910.atlassian.net/wiki/spaces/GP/pages/23101469/Recording+Procedure+and+Consent+Form), Sections 4 and 7.
- The Statement of Work: Table 11 (NFR-01 to NFR-05) and Table 12 (their targets).

## 1. Units and what is left out

- **The session is never divided.** A session is one participant in one room on one day. All windows and trials of a session stay on the same side of a split.
- **Groups are held out whole.** When a group (a day, a participant or a room) is held out, every session of that group is held out together.
- **Failed trials.** Trials with `failed = true` in `trials.csv` stay in the raw data but are excluded from training, validation and testing.
- **Final demonstration room.** Sessions with `room_role: final_demo` are never used for training or validation. They are used only for the final test and for rehearsal.
- **Continuous recordings.** Sessions with `session_type: continuous_no_gesture` are not part of the classification splits. They are used only to measure unintended triggers (NFR-05) and never for training.

## 2. The three comparisons

The three comparisons use only sessions with `room_role: dataset` and `session_type: cued_trials`; `final_demo` sessions are kept for the final test (Section 1).

The targets below are provisional acceptance targets from the SoW (Table 12). They are not measured results. On each comparison, the selected recognizer must also show a positive difference in macro-F1 over the threshold reference (NFR-03).

### 2.1 Held-out day

- **Grouping key:** `recording_date`.
- **Rule.** The SoW (NFR-01) says to train on the first two recording days of each room and test on the third. A room's day order comes from sorting the `recording_date` values of its sessions; the recording procedure records each room on 3 different days. The contract (Section 3) says that every session of a held-out date, in any room, is excluded from training. Both rules are combined:
  - **Test:** the sessions on each dataset room's third day. Their dates are the test dates.
  - **Training and validation:** the sessions on each dataset room's first and second days, except any session whose `recording_date` equals a test date (in any room). Such sessions are used for neither training nor validation.
- **Note on the recording schedule.** The schedule should avoid a date being one room's third day and another room's first or second day. Under the combined rule, the sessions of that other room on that date would drop out of training.
- **Target:** macro-F1 ≥ 0.70; lowest per-class F1 ≥ 0.40 (NFR-02).

### 2.2 Held-out participant

- **Grouping key:** `participant_code` (`P1`–`P5`).
- **Rule.** Leave one participant out: train on the sessions of the other four participants and test on the sessions of the held-out participant. This gives 5 folds.
- **Recorder.** A training or validation session in which the held-out participant was in the room as the recorder (`recorder_code` equals the held-out code and `recorder_in_room` is `true`) is left out of that fold.
- **Target:** macro-F1 ≥ 0.60.

### 2.3 Held-out room

- **Grouping key:** `room_id`.
- **Rule.** Leave one dataset room out: train on the sessions of the other dataset rooms and test on the sessions of the held-out room. This gives one fold per dataset room (see open question 2). The final demonstration room is never in training (Section 1).
- **Target:** macro-F1 ≥ 0.50.

### 2.4 Reporting the comparisons

Each comparison is reported separately. The results of the three comparisons are never averaged into one number.

## 3. Validation and model selection

**Validation sessions.** Validation sessions come only from the training side of each split. They are whole sessions, grouped by the same key as the split:

| Comparison | Validation sessions |
|---|---|
| Held-out participant | All sessions of one training participant. |
| Held-out room | All sessions of one training room. |
| Held-out day | The sessions on the second day of each dataset room (see open question 3). |

> **For the reviewers to confirm:** this validation grouping is a choice made in this protocol, not a rule from the SoW or the contract.

**What is decided without test data.** Everything that is chosen or fitted is decided on training and validation data only, never on test data:

- the recognizer;
- its settings;
- the confidence threshold (SoW Table 11);
- feature normalization statistics;
- the threshold reference used for NFR-03.

**Retraining and testing.** After selection, the model may be retrained on all training sessions of the split with the chosen settings. The validation sessions then count as training sessions. The test sessions are used once, for the reported result.

## 4. Required metadata

**Fields.** The splits in Sections 1–3 need the following fields. The storage locations are those of the session contract (Sections 2 and 3).

| Field | Where the contract stores it | Used for |
|---|---|---|
| `session_id` | `session.json` and `trials.csv`. | Keeps a session whole; joins trials to their session. |
| `recording_date` | `session.json` (local Europe/Istanbul date of the session start; also the directory prefix). | Held-out day grouping and each room's day order. |
| `participant_code` | `session.json`. | Held-out participant grouping. |
| `recorder_code`, `recorder_in_room` | `session.json`. | Finds sessions in which the held-out participant was in the room as the recorder (Section 2.2). |
| `room_id` | `session.json`. | Held-out room grouping; each room's day order. |
| `room_role` | `session.json`. | Keeps `final_demo` sessions out of training and validation. |
| `session_type` | `session.json`. | Keeps `continuous_no_gesture` sessions out of the classification splits. |
| `class_label` | `trials.csv`. | Labels; per-class sample counts (NFR-04). |
| `failed` | `trials.csv`. | Excludes failed trials. |
| `cue_start_monotonic_ns`, `cue_end_monotonic_ns` | `trials.csv`; matched to `host_monotonic_ns` in `receivers/<receiver_id>.ndjson`. | Assigns packets and windows to trials. |
| `schema_version` | `session.json`. | All sessions in one evaluation use the same schema version. |

**Fields per comparison.**

| Comparison | Fields needed |
|---|---|
| All comparisons | `session_id`, `room_role`, `session_type`, `class_label`, `failed`, `cue_start_monotonic_ns`, `cue_end_monotonic_ns`, `schema_version` |
| Held-out day | `recording_date`, `room_id` (each room's day order) |
| Held-out participant | `participant_code`, `recorder_code`, `recorder_in_room` |
| Held-out room | `room_id` |

**Schema check.** Every field above is stored by contract 1.1.0 (Sections 2 and 3), so no field is missing for the splits as defined in Sections 1–3. Contract 1.0.0 recorded whether the recorder was in the room but not who it was; `recorder_code` was added in 1.1.0 (GES-81, open question 4).

## 5. Leakage check (later work)

The split code must run these checks for every fold before any result is reported. If a check fails, no result of that fold is reported.

1. No `session_id` is in more than one of inner training, validation and test during model selection, and no test session is in the final training set.
2. No value of the held-out key (test date, held-out participant code, held-out room ID) appears in the training or validation sessions. For held-out day, this includes the date rule of Section 2.1. For held-out participant, the held-out participant is also not the recorder in the room of any training or validation session (Section 2.2).
3. No `final_demo` session is in training or validation.
4. No `continuous_no_gesture` session is in any classification split.
5. No trial with `failed = true` is in training, validation or test.
6. All sessions used in the evaluation have the same `schema_version`.
7. Everything that is fitted or chosen (Section 3) records the `session_id`s it was computed from, and none of them is a test session.

## 6. What is reported with each result

| Field | Content |
|---|---|
| Comparison and fold | Held-out day, held-out participant or held-out room, and the fold. |
| Groups | The held-out group (test dates, participant code or room ID) and the validation group. |
| Sessions | The `session_id`s of training, validation and test. |
| Sample counts | Accepted samples per class (failed trials excluded) for the whole dataset and in training, validation and test (NFR-04). Samples are counted from the trial labels in `trials.csv`, as NFR-04 counts them from the dataset labels. |
| Metric definition | Macro-averaged F1 as the unweighted mean of the per-class F1 over the four classes `push`, `slow_wave`, `fast_wave` and `no_gesture` (NFR-01). Per-class precision, recall and F1 from the confusion matrix, and the lowest per-class F1 (NFR-02). The difference in macro-averaged F1 between the selected recognizer and the threshold reference, on the same test sessions (NFR-03). The 95% confidence interval from resampling complete test sessions (NFR-01); for NFR-03, the 95% confidence interval of the paired difference (Table 12) (see open question 5). |
| Versions | The dataset version and its `content_sha256` (GES-85, [dataset README](../src/gestura/dataset/README.md), "Dataset versions"), `schema_version` and the commit of the evaluation code, so that the result can be reproduced. |

## 7. Later work

- Implementing the split code (UC22) and the leakage check of Section 5 is outside GES-74. GES-86 implements the held-out participant split (Section 2.2) and checks 1, 2 and 5 of Section 5 ([src/gestura/evaluation/](../src/gestura/evaluation/README.md)). The held-out day and held-out room splits and checks 3, 4, 6 and 7 remain later work.
- Model performance is not reported in GES-74.

## 8. Decisions before real collection (GES-81)

These decisions were made in Sprint 5 (30 Nov–13 Dec 2026), before the first real session.

- **Recorder code (open question 4).** Added. Contract 1.1.0 stores `recorder_code` in `session.json`, and the held-out participant rule of Section 2.2 uses it. The recording flow asks for it (`--recorder`), and the session validator checks it.
- **Receivers.** Every Sprint 5 session uses one receiver (`rx1`). A second receiver is added only in a sprint in which two working ESP32-S3 receivers are available on all its recording days; this is decided in that sprint's planning.
- **Rooms.** The residential rooms are the team members' own rooms, one per member (five residential rooms), and the campus rooms are added to them. This replaces the four residential rooms of the recording procedure (GES-73, Section 4), which is updated to match. The number of campus rooms is decided with open question 2.
- **Sprint 5 sessions.** The first iteration records one residential and one campus room. GES-83 and GES-84 use this list as their target.

| Story | Room | Recording days | Participants | Sessions |
|---|---|---|---|---|
| GES-83 | One residential room (a team member's own room) | 1 | 1 | 1 `cued_trials` session |
| GES-84 | One campus room | 1 | 1, not the GES-83 participant | 1 `cued_trials` session |

Both rooms have `room_role: dataset`. The story owners choose the room code, the date and the participant from the private lists (contract Section 4). No 10-minute `continuous_no_gesture` recording is made in Sprint 5, because the recording flow does not support it yet ([collection README](../src/gestura/app/collection/README.md), "Not yet included").

- **What the Sprint 5 result means.** With one participant per room, the held-out participant comparison has two folds, and each fold also changes the room. Its result checks the pipeline from recording to report; it is not a measurement against the targets of Section 2.
- **No validation in Sprint 5.** The training side of each fold has one participant, so the validation set is empty (Section 3). Models are trained without validation and no model selection is made; the settings are fixed in advance (decided 8–9 Dec).

## Open questions

Question 4 was decided in GES-81 (Section 8). The others are decided in Sprint 6, before the sessions they affect are recorded.

1. **Held-out day:** is the combined rule of Section 2.1 acceptable, and will the recording schedule avoid the date overlap described there? *Decided in:* Sprint 6, when the recording days of the remaining rooms are scheduled.
2. **Held-out room:** the recording procedure (GES-73, Section 4) keeps the final demonstration room out of training. With five residential rooms and the campus rooms (Section 8), is the final demonstration room one of the dataset rooms or an additional room, and how many campus rooms are recorded? The number of folds in Section 2.3 follows from this. *Decided in:* Sprint 6, before the remaining rooms are recorded.
3. **Held-out day:** a room's second day (validation) can fall on the same date as another room's first day (training), which puts validation and training sessions on the same date. Should such training sessions be left out of the inner training set during model selection, as is done for the test dates? *Decided in:* Sprint 6, with question 1.
4. **Recorder identity (held-out participant):** decided in GES-81. `recorder_code` is added (contract 1.1.0; Sections 2.2 and 8).
5. **Combining folds:** the held-out participant and held-out room comparisons have several folds, but each has one SoW target. Is the reported value computed from the pooled test predictions of all folds, or as the mean of the fold results, and how is the confidence interval resampled in that case? *Decided in:* Sprint 6.
6. **Sample count (NFR-04):** NFR-04 asks for at least 432 accepted samples per gesture and 864 `no_gesture` samples. Does the room plan of Section 8 reach this once failed trials and the final demonstration room are left out, and does the target also apply to the training data of each fold (Section 6)? *Decided in:* Sprint 6, with question 2.
