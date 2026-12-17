# Sprint 6 test plan and results

Jira: GES-107. Sprint 6 (14-27 December 2026). Contract:
[`csi-session-contract-v1.md`](csi-session-contract-v1.md). Splits:
[`evaluation-splits-v1.md`](evaluation-splits-v1.md), with the Sprint 6 answers to open questions
1, 2, 3, 5 and 6 on Confluence ("CSI Evaluation Splits", GES-98).

> **Status: draft.** The checks, testers and commands are filled in. Board pairs and dates are
> filled in as each check is run; the results are completed at the end of the sprint.

This plan extends the [Sprint 5 test plan](sprint5-test-plan.md) (GES-91) with the Sprint 6
checks: the fixed two-table recording setup and the board link checks (GES-98), the table layout
field (GES-99), the check of the first sessions and the campus reference session (GES-103), the
new dataset version `csi-v3` (GES-104), the held-out day and room splits with the remaining
leakage checks (GES-100), the Sprint 5 follow-ups (GES-101), the recognizer comparison on
`csi-v3` (GES-105), the replay of a recorded session into commands (GES-102) and the recognizer
output in the setup application (GES-106). Check IDs continue from the Sprint 5 plan.

The rules of the Sprint 4 and Sprint 5 plans apply unchanged: outcomes are **pass**, **fail**,
**blocked** or **not run** (with the reason); a hardware check passes only on a run with physical
boards; a failure links to the story that fixes it; raw recordings, participant data, session ids
and signed consent forms are never in this repository, and only non-sensitive summaries and counts
are recorded here.

Requirement traces follow the Jira issues: GES-98 F5.1, UC20, UC22, FR-30, FR-31, NFR-01, NFR-04;
GES-99 F2.1, UC20, FR-18 to FR-21; GES-100 F5.1, UC22, FR-31; GES-101 D10, D12, FR-30; GES-102 D5,
F4.1, F4.2, UC10 to UC12, FR-26 to FR-29; GES-103 D6, F2.1, UC20, UC21, NFR-09; GES-104 D6, F2.1,
F5.1, UC20, UC22, FR-30, NFR-04, NFR-09; GES-105 D4, D7, F3.2, F5.2, UC23, UC24, FR-32, NFR-01 to
NFR-03; GES-106 D3, D9, F2.5, UC10, UC13, FR-15 to FR-17, FR-29.

## Recording setup and board pairs

Recording plan agreed in GES-98: every member records 2 sessions in their own home on different
days, with the two-table setup (each board on its own table at the inner edge, open space under
the line between them, 1.0 m apart, both boards 0.45 m high) and their own board pair flashed with
firmware 4d7d4f2. Efecan Cengiz also records the campus reference session (GES-103) in any free
classroom; each classroom used is a separate room. No day-by-day schedule is fixed: a recorder's
two home sessions only have to be on different dates (GES-98). This gives 11 sessions in Sprint 6
and at least 6 rooms (5 residential rooms and at least one classroom). The checklist before each
session is in the recording procedure (GES-73, Section 6).

All pairs use one receiver, channel 11, 20 MHz (HT20), ESP-NOW at a configured 100 packets/s and
921600 baud on the receiver's CH343 port (firmware/README.md), as in Sprint 5.

| ID | Recorder | Room type | Board pair | Firmware | Link check (C20) |
|---|---|---|---|---|---|
| HW-S6-EC | Efecan Cengiz | Home, campus (reference) | Sender B1, receiver B2 (the HW-C1 pair of Sprint 5, returned by Mert Aydul); _to confirm that the 2026-12-16 link check used this pair_ | 4d7d4f2 | 2026-12-16 |
| HW-S6-MA | Mert Aydul | Home | A different pair from Sprint 5 (B1 and B2 went back to Efecan Cengiz); _IDs to fill_ | 4d7d4f2 | _before first session_ |
| HW-S6-MBD | Mustafa Batu Demir | Home | _to fill_ | 4d7d4f2 | _before first session_ |
| HW-S6-MD | Muhammet Demir | Home | _to fill_ | 4d7d4f2 | _before first session_ |
| HW-S6-SG | Sadıkhan Görmüş | Home | _to fill_ | 4d7d4f2 | _before first session_ |

Room and participant codes are kept in the private folder only.

## Checks

| ID | Check | Issue / trace | Input or setup | Expected outcome | Type | Tester | Board pair | Planned |
|---|---|---|---|---|---|---|---|---|
| C20 | Link check of each board pair | GES-98; NFR-09 | Each recorder's pair, firmware 4d7d4f2, before their first Sprint 6 session (signal check of the recording flow) | At least 80 packets/s and loss below 5 %, measured | Hardware | Each recorder | Own pair | Before each first session |
| C21 | `placement.layout` in the contract and the validator | GES-99; FR-18 to FR-21 | Validator tests with a valid layout, a missing and an unknown one, and a schema 1.1.0 session read through the private mapping file | New schema: missing or unknown layout rejected; 1.1.0 sessions stay valid and get their layout from the mapping; the version summary shows the layout of every session and warns on a mix | Synthetic + hardware recording | Muhammet Demir | n/a | With the GES-99 PR |
| C22 | Check of each recorder's first session | GES-103; UC20, UC21, NFR-09 | Each first session, on the day it is recorded | Validator PASS; NFR-09 met; recorded placement (layout, distance, heights in `session.json`) matches the checklist; problems reported to the recorder before the next session | Hardware recording | Efecan Cengiz | Recorder's pair | Day of each first session |
| C23 | Campus reference session | GES-103; UC20 | One session with the fixed setup in a free classroom by Efecan Cengiz, who also records at home | Passes the same checks as C22 | Hardware | Efecan Cengiz | HW-S6-EC | Not scheduled (no day-by-day plan, GES-98); date recorded when run |
| C24 | Dataset version `csi-v3` | GES-104; FR-30, NFR-04 | `python -m gestura.dataset.version` on the Sprint 6 sessions, the campus reference and the 12 December two-table session | Only two-table sessions; failed sessions listed with the reason and left out; summary in `docs/dataset-versions/csi-v3.md` with samples per class against NFR-04 and sessions per participant, room and day, without ids or codes; `--check csi-v3` passes. NFR-04 is not expected to be met: the 11 Sprint 6 sessions give at most 110 accepted samples per gesture and 220 `no_gesture` (targets 432 and 864); the rest is collected in Sprint 7 (GES-98, question 6) | Hardware recording | Sadıkhan Görmüş | n/a | After the last session |
| C25 | Held-out day and held-out room folds | GES-100; UC22, FR-31 | Synthetic sessions with several days and rooms in `tests/evaluation` | Day folds: each room's last recording day is its test day and earlier days are training; a session is left out of training only when it is in the same room and on the test date; rooms with one recording day are left out of the day comparison (GES-98, questions 1 and 3). Room folds as in Section 2.3, one per room; the final demonstration room never in training or validation | Synthetic | Sadıkhan Görmüş | n/a | With the GES-100 PR |
| C26 | Leakage checks 3, 4, 6 and 7 | GES-100; UC22 | A leaking synthetic fold for each new check | Every leaking fold rejected with its check number; every fold of every split passes all checks before a result is reported | Synthetic | Sadıkhan Görmüş | n/a | With the GES-100 PR |
| C27 | Split command on `csi-v3` | GES-100, GES-104; UC22 | `python -m gestura.evaluation.splits` on the private folder with `csi-v3` | Participant, day and room folds built; the campus room is not in the day comparison (one recording day); at least 6 room folds; all folds pass checks 0 to 7, or a rejected fold is listed with its check number | Hardware recording | Sadıkhan Görmüş | n/a | After C24 |
| C28 | Mantis tolerance on Windows | GES-101 | The Mantis frozen-mode test against the scikit-learn reference, Windows, torch 2.15.0 CPU | Passes with `atol=1e-3` (the solver's stopping tolerance), with a comment giving the reason; failed on Windows before | Repository check | Mustafa Batu Demir | n/a | With the GES-101 PR |
| C29 | Model tests in CI | GES-101; D10, D12 | `.github/workflows/tests.yml` job with the pinned CPU torch 2.15.0 on a pull request | The tests that need torch run on every pull request, including on Windows, and pass | Repository check | Mustafa Batu Demir | n/a | With the GES-101 PR |
| C30 | `csi-v2` summary | GES-101; FR-30 | `docs/dataset-versions/csi-v2.md` generated with `python -m gestura.dataset.version` | Content SHA-256 equals the one recorded in the GES-89 models (7b5506d3…); the summary states that the version mixes the single-table and two-table setups | Hardware recording | Mustafa Batu Demir | n/a | With the GES-101 PR |
| C31 | Recognizer comparison on `csi-v3` | GES-105; FR-32, NFR-01 to NFR-03 | `python -m gestura.evaluation.compare --dataset-version csi-v3` with the three splits and torch 2.15.0 | For each recognizer and split: confusion matrix, macro-F1 from the pooled test predictions of all folds with a 95 % interval that resamples complete test sessions (paired for NFR-03), the difference from the threshold reference, and each fold's result (GES-98, question 5); fixed Sprint 5 settings, validation sessions added to training and listed, no recognizer selected (GES-98); notes derived from the sessions; NFR-01 to NFR-03 not claimed unless measured; `csi-v1` result shown next to it | Hardware recording | Mustafa Batu Demir | n/a | After C24 and C27 |
| C32 | Replay of a recorded session into commands | GES-102; FR-26 to FR-29, UC10 to UC12 | Tests with synthetic sessions and a fake recognizer; one run on a recorded session with a saved GES-89 recognizer | Gestures reported only above the fixed threshold written in the log; each gesture mapped to the command of the chosen mode; a gesture with no command sends nothing (UC12); the log records the end of each cued trial; no key is sent to the computer | Synthetic + hardware recording | Muhammet Demir | n/a | With the GES-102 PR |
| C33 | Recognizer output in the setup application | GES-106; FR-15 to FR-17, FR-29 | `python -m gestura.app.setup` with the replay source (GES-102 command log) and with the simulated source | The Listening screen shows the last gesture and its command; pausing listening stops the commands; the simulation still works without a recognizer; tests cover the replay source and the pause | Synthetic + manual UI | Mert Aydul | n/a | With the GES-106 PR |

If the GES-102 replay is not ready by the end of the sprint, C33 is run with the simulated source
and the documented replay interface only, and the connection to the real replay moves to Sprint 7
(GES-106 acceptance criteria).

## How to repeat the checks

From the repository root, with `src` on the Python path, as in the earlier plans. The private
folder is the "Gestura CSI Recordings" folder (contract Section 4); its paths are never committed.

| Checks | Command |
|---|---|
| C20, C22, C23 (boards) | `python -m gestura.app.collection.record_session` with the options in `src/gestura/app/collection/README.md`; the signal check runs before the first trial |
| C21 | `python -m pytest tests/dataset`; `python -m gestura.dataset.validate "<private folder>\Gestura CSI Recordings"` |
| C22, C23 (validator) | `python -m gestura.dataset.validate "<private folder>\Gestura CSI Recordings\sessions\<session dir>"` |
| C24, C30 | `python -m gestura.dataset.version "<private folder>\Gestura CSI Recordings" --name <version> --sessions <folders> --summary docs/dataset-versions/<version>.md`, then `--check <version>` |
| C25, C26 | `python -m pytest tests/evaluation` |
| C27 | `python -m gestura.evaluation.splits "<private folder>\Gestura CSI Recordings"` |
| C28 | `python -m pytest tests/models` on Windows with torch 2.15.0 CPU |
| C29 | Open a pull request to main; the "Tests" checks appear on it |
| C31 | `python -m gestura.evaluation.compare "<private folder>\Gestura CSI Recordings" --dataset-version csi-v3` (options in `src/gestura/evaluation/README.md`) |
| C32 | The GES-102 command-line tool (see its README); `python -m pytest` on its tests |
| C33 | `python -m gestura.app.setup` (see `src/gestura/app/setup/README.md` for the replay option); `python -m pytest tests/app_setup` |

## Results

| ID | Outcome | Date | Configuration | Result |
|---|---|---|---|---|
| C20 | in progress: 1 of 5 pairs pass | 2026-12-16 | HW-S6-EC | Efecan Cengiz's pair: 90.4 packets/s, 0.66 % loss (GES-98 comment). The other four pairs: not run yet, due before each recorder's first session. |
| C21 | not run | | | GES-99 not started. |
| C22 | not run | | | No Sprint 6 session recorded yet. |
| C23 | not run | | | |
| C24 | not run | | | Waits for the Sprint 6 sessions. |
| C25 | not run | | | GES-100 not started. |
| C26 | not run | | | GES-100 not started. |
| C27 | not run | | | Waits for C24. |
| C28 | not run | | | GES-101 not started. |
| C29 | not run | | | GES-101 not started. |
| C30 | not run | | | GES-101 not started. |
| C31 | not run | | | Waits for C24 and C27. |
| C32 | not run | | | GES-102 not started. |
| C33 | not run | | | GES-106 not started. |

## Platform differences found in Sprint 6

| Platform | Difference | Check | Resolution |
|---|---|---|---|
| Windows, torch 2.15.0 CPU | The Mantis frozen-mode test against the scikit-learn reference failed with the old tolerance | C28 | Tolerance set to the solver's stopping tolerance (`atol=1e-3`) in GES-101 |

## Problems found by these checks

| Found in | Problem | Resolution |
|---|---|---|
| | | |

## Open items of the Sprint 5 plan

| Sprint 5 open item | Status in Sprint 6 |
|---|---|
| Split on the two recorded sessions (C18) | Done in the GES-90 official run on `csi-v1` (2026-12-13): two held-out participant folds, both passing leakage checks 1, 2 and 5 (GES-90 Jira comment; Confluence "Sprint 5 Recognizer Comparison (GES-90)"). |
| Model comparison (GES-90) | Merged in PR #29. Repeated on `csi-v3` with all three splits in C31. |
| CI: CPU torch job, required status check, run on push to main | CPU torch job: C29 (GES-101). Required check and earlier pull requests: GES-108. |
| Cue beeps on Windows | Documented in the collection README (GES-95, PR #27). |
