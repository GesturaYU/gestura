# Sprint 6 test plan and results

Jira: GES-107. Sprint 6 (14-27 December 2026). Contract:
[`csi-session-contract-v1.md`](csi-session-contract-v1.md). Splits:
[`evaluation-splits-v1.md`](evaluation-splits-v1.md), with the Sprint 6 answers to open questions
1, 2, 3, 5 and 6 on Confluence ("CSI Evaluation Splits", GES-98).

> **Status: end of Sprint 6 (27 December 2026).** The checks, testers and commands are filled in,
> and the results of every check run in Sprint 6 are recorded below. The checks that wait for the
> last sessions (the dataset version `csi-v3`, the splits on it and the comparison) were not run
> in Sprint 6; they are listed under "Carried over to Sprint 7".

This plan extends the [Sprint 5 test plan](sprint5-test-plan.md) (GES-91) with the Sprint 6
checks: the fixed two-table recording setup and the board link checks (GES-98), the table layout
field (GES-99), the check of the first sessions and the campus reference session (GES-103), the
new dataset version `csi-v3` (GES-104), the held-out day and room splits with the remaining
leakage checks (GES-100), the Sprint 5 follow-ups (GES-101), the recognizer comparison on
`csi-v3` (GES-105), the replay of a recorded session into commands (GES-102) and the recognizer
output in the setup application (GES-106), and the 10-minute continuous recording added to the
recording flow during the sprint (GES-109). Check IDs continue from the Sprint 5 plan.

The rules of the Sprint 4 and Sprint 5 plans apply unchanged: outcomes are **pass**, **fail**,
**blocked** or **not run** (with the reason); a hardware check passes only on a run with physical
boards; a failure links to the story that fixes it; raw recordings, participant data, session ids
and signed consent forms are never in this repository, and only non-sensitive summaries and counts
are recorded here.

Requirement traces follow the Jira issues: GES-98 F5.1, UC20, UC22, FR-30, FR-31, NFR-01, NFR-04;
GES-99 F2.1, UC20, FR-18 to FR-21; GES-100 F5.1, UC22, FR-31; GES-101 D10, D12, FR-30; GES-102 D5,
F4.1, F4.2, UC10 to UC12, FR-26 to FR-29; GES-103 D6, F2.1, UC20, UC21, NFR-09; GES-104 D6, F2.1,
F5.1, UC20, UC22, FR-30, NFR-04, NFR-09; GES-105 D4, D7, F3.2, F5.2, UC23, UC24, FR-32, NFR-01 to
NFR-03; GES-106 D3, D9, F2.5, UC10, UC13, FR-15 to FR-17, FR-29; GES-109 NFR-05 (unintended
triggers).

## Recording setup and board pairs

Recording plan agreed in GES-98: every member records 2 sessions in their own home on different
days, with the two-table setup (each board on its own table at the inner edge, open space under
the line between them, about 1.0 m apart, both boards at the same height) and their own board pair
flashed with firmware 4d7d4f2. The height is not fixed: it is the height of the recorder's tables,
measured to the antenna, and a recorder keeps it in all of their sessions (recording procedure v8,
Section 6). Each member also records one 10-minute continuous recording at the end of one home
session, without moving the boards (5 in total; procedure Section 4, GES-109). Efecan Cengiz also records the campus reference session (GES-103) in any free
classroom; each classroom used is a separate room. No day-by-day schedule is fixed: a recorder's
two home sessions only have to be on different dates (GES-98). This gives 11 sessions in Sprint 6
and at least 6 rooms (5 residential rooms and at least one classroom). The checklist before each
session is in the recording procedure (GES-73, Section 6).

All pairs use one receiver, channel 11, 20 MHz (HT20), ESP-NOW at a configured 100 packets/s and
921600 baud on the receiver's CH343 port (firmware/README.md), as in Sprint 5.

| ID | Recorder | Room type | Board pair | Height | Firmware | Link check (C20) |
|---|---|---|---|---|---|---|
| HW-S6-EC | Efecan Cengiz | Home, campus (reference) | Sender B1, receiver B2 | 0.79 m (home, 1.04 m apart; GES-103) | 4d7d4f2 | 2026-12-16 (home), 2026-12-21 (campus) |
| HW-S6-MA | Mert Aydul | Home | Sender B5, receiver B6 (USB serial 5D28131290), new boards; flashed with the firmware of 4d7d4f2 (ESP-IDF v5.5.6, built at e657a56, firmware files unchanged) | 0.38 m | 4d7d4f2 | 2026-12-20 |
| HW-S6-MBD | Mustafa Batu Demir's pair, recorded by Mert Aydul | Home (Mert Aydul's room) | Sender B7, receiver B8 (USB serial 5D28133000); flashed and checked by Mert Aydul on 24 Dec. A first receiver (USB serial 5D28131878) failed C20 and is not used | 0.38 m | 4d7d4f2 | 2026-12-24 |
| HW-S6-MD | Muhammet Demir | Home | Sender B4, receiver B3 | 0.55 m | 83af062 (recorded in `session.json`; the firmware files are identical to 4d7d4f2) | 2026-12-19 |
| HW-S6-SG | Sadıkhan Görmüş | Home | _to fill_ | _to fill_ | 4d7d4f2 | _before first session_ |

Room and participant codes are kept in the private folder only.

## Checks

| ID | Check | Issue / trace | Input or setup | Expected outcome | Type | Tester | Board pair | Planned |
|---|---|---|---|---|---|---|---|---|
| C20 | Link check of each board pair | GES-98; NFR-09 | Each recorder's pair, firmware 4d7d4f2, before their first Sprint 6 session (signal check of the recording flow) | At least 80 packets/s and loss below 5 %, measured | Hardware | Each recorder | Own pair | Before each first session |
| C21 | `placement.layout` in the contract and the validator | GES-99; FR-18 to FR-21 | Validator tests with a valid layout, a missing and an unknown one, and a schema 1.1.0 session read through the private mapping file | New schema: missing or unknown layout rejected; 1.1.0 sessions stay valid and get their layout from the mapping; the version summary shows the layout of every session and warns on a mix | Synthetic + hardware recording | Muhammet Demir | n/a | With the GES-99 PR |
| C22 | Check of each recorder's first session | GES-103; UC20, UC21, NFR-09 | Each first session, on the day it is recorded | Validator PASS; NFR-09 met; recorded placement (layout, distance, heights in `session.json`) matches the checklist; problems reported to the recorder before the next session | Hardware recording | Efecan Cengiz | Recorder's pair | Day of each first session |
| C23 | Campus reference session | GES-103; UC20 | One session with the fixed setup in a free classroom by Efecan Cengiz, who also records at home | Passes the same checks as C22 | Hardware | Efecan Cengiz | HW-S6-EC | Not scheduled (no day-by-day plan, GES-98); date recorded when run |
| C24 | Dataset version `csi-v3` | GES-104; FR-30, NFR-04 | `python -m gestura.dataset.version` on the Sprint 6 sessions, the campus reference and the 12 December two-table session | Only two-table sessions; failed sessions listed with the reason and left out; summary in `docs/dataset-versions/csi-v3.md` with samples per class against NFR-04 and sessions per participant, room and day, without ids or codes; `--check csi-v3` passes. NFR-04 is not expected to be met: the 11 Sprint 6 sessions give at most 110 accepted samples per gesture and 220 `no_gesture` (targets 432 and 864); the rest is collected in Sprint 7 (GES-98, question 6) | Hardware recording | Sadıkhan Görmüş | n/a | After the last session |
| C25 | Held-out day and held-out room folds | GES-100; UC22, FR-31 | Synthetic sessions with several days and rooms in `tests/evaluation` | Day folds: each room's last recording day is its test day and earlier days are training; no training session is left out because of its date, as dates are compared only within a room; rooms with one recording day are left out of the day comparison (GES-98, questions 1 and 3). Room folds as in Section 2.3, one per room; the final demonstration room never in training or validation | Synthetic | Sadıkhan Görmüş | n/a | With the GES-100 PR |
| C26 | Leakage checks 3, 4, 6 and 7 | GES-100; UC22 | A leaking synthetic fold for each new check | Every leaking fold rejected with its check number; every fold of every split passes all checks before a result is reported | Synthetic | Sadıkhan Görmüş | n/a | With the GES-100 PR |
| C27 | Split command on `csi-v3` | GES-100, GES-104; UC22 | `python -m gestura.evaluation.splits` on the private folder with `csi-v3` | Participant, day and room folds built; the campus room is not in the day comparison (one recording day); at least 6 room folds; all folds pass checks 0 to 7, or a rejected fold is listed with its check number | Hardware recording | Sadıkhan Görmüş | n/a | After C24 |
| C28 | Mantis tolerance on Windows | GES-101 | The Mantis frozen-mode test against the scikit-learn reference, Windows, torch 2.15.0 CPU | Passes with `atol=1e-3` (the solver's stopping tolerance), with a comment giving the reason; failed on Windows before | Repository check | Mustafa Batu Demir | n/a | With the GES-101 PR |
| C29 | Model tests in CI | GES-101; D10, D12 | `.github/workflows/tests.yml` job with the pinned CPU torch 2.15.0 on a pull request | The tests that need torch run on every pull request, including on Windows, and pass | Repository check | Mustafa Batu Demir | n/a | With the GES-101 PR |
| C30 | `csi-v2` summary | GES-101; FR-30 | `docs/dataset-versions/csi-v2.md` generated with `python -m gestura.dataset.version` | Content SHA-256 equals the one recorded in the GES-89 models (7b5506d3…); the summary states that the version mixes the single-table and two-table setups | Hardware recording | Mustafa Batu Demir | n/a | With the GES-101 PR |
| C31 | Recognizer comparison on `csi-v3` | GES-105; FR-32, NFR-01 to NFR-03 | `python -m gestura.evaluation.compare --dataset-version csi-v3 --mantis-weights <folder>` with the three splits and torch 2.15.0 | For each recognizer and split: confusion matrix, macro-F1 from the pooled test predictions of all folds with a 95 % interval that resamples complete test sessions (paired for NFR-03), the difference from the threshold reference, and each fold's result (GES-98, question 5); fixed Sprint 5 settings, validation sessions added to training and listed, no recognizer selected (GES-98); notes derived from the sessions; NFR-01 to NFR-03 not claimed unless measured; `csi-v1` result shown next to it | Hardware recording | Mustafa Batu Demir | n/a | After C24 and C27 |
| C32 | Replay of a recorded session into commands | GES-102; FR-26 to FR-29, UC10 to UC12 | Tests with synthetic sessions and a fake recognizer; one run on a recorded session with a saved GES-89 recognizer | Gestures reported only at or above the fixed threshold written in the log; one movement gives one gesture (hold-off, default 3 s); each gesture mapped to the command of the chosen mode; a gesture with no command sends nothing (UC12); the log records the end of each cued trial; no key is sent to the computer | Synthetic + hardware recording | Muhammet Demir | n/a | With the GES-102 PR |
| C33 | Recognizer output in the setup application | GES-106; FR-15 to FR-17, FR-29 | `python -m gestura.app.setup --replay <command log>` (format gestura-command-log, version 1, GES-102) and without `--replay` (simulated source) | The Listening screen shows the last gesture, its command, time and confidence; the room's own mapping gives the command; pausing listening stops the commands; the simulation still works without a recognizer; a log that cannot be replayed stops the app with the reason; tests cover the replay source and the pause | Synthetic + manual UI | Mert Aydul | n/a | With the GES-106 PR |
| C34 | 10-minute continuous recording | GES-109; NFR-05 | `record_session --session-type continuous_no_gesture` at the end of one home session of each member, boards not moved | Signal check passes; 10 minutes of everyday activity recorded from the end of the signal check, no `trials.csv`; pauses of 1 s or longer listed; validator PASS (it warns about a recording shorter than 10 minutes); a recording stopped early is deleted and recorded again | Hardware | Each recorder | Own pair | At the end of one home session |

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
| C31 | `python -m gestura.evaluation.compare "<private folder>\Gestura CSI Recordings" --dataset-version csi-v3 --mantis-weights "<folder of the Mantis-8M weights>"` (Mantis runs by default and the command stops with exit code 2 without this option; options in `src/gestura/evaluation/README.md`) |
| C32 | `python -m gestura.runtime.replay "<session folder>" --model "<saved run folder>" --out "<private folder>\commands.ndjson"` (`src/gestura/runtime/README.md`); `python -m pytest tests/runtime` |
| C33 | `python -m gestura.app.setup --replay "<private folder>\commands.ndjson"` (`src/gestura/app/setup/README.md`); `python -m pytest tests/app_setup` |
| C34 | `python -m gestura.app.collection.record_session --session-type continuous_no_gesture` with the options of the cued session (`src/gestura/app/collection/README.md`, "Continuous recording") |

## Results

Results recorded up to 27 December 2026. Session ids are given only where they are already in
Jira; participant and room codes stay in the private folder.

| ID | Outcome | Date | Configuration | Result |
|---|---|---|---|---|
| C20 | 4 of 5 pairs pass; 1 not reported | 2026-12-16 to 2026-12-24 | HW-S6-EC, HW-S6-MD, HW-S6-MA, HW-S6-MBD | HW-S6-EC: 90.4 packets/s, 0.66 % loss (home, 16 Dec); 90.9 packets/s, 0.11 % loss (campus, 21 Dec). HW-S6-MD: 90.9 packets/s, 0.13 % loss, no disconnects. HW-S6-MA: 91.03 packets/s, 0.0 % loss (0 of 5462 ids missing over 60 s), measured with the reader and `gestura.acquisition.metrics`. HW-S6-MBD (60 s each, in Mert Aydul's room, 1.0 m, same sender): the first receiver (5D28131878) gave 84.13 packets/s and 7.56 % loss (fail), then 86.67 packets/s and 4.78 % loss (just below the limit, with 10 s windows up to 8.8 %), so it was set aside; with receiver B8: 90.97 packets/s, 0.05 % loss (3 of 5461 ids missing), pass. The same sender in both runs, so the loss came from the first receiver. HW-S6-SG: not reported in GES-98. |
| C21 | pass | 2026-12-18 | PR #30 at main fe274b5 | Schema 1.2.0 with `placement.layout` (`two_tables_open_line`, `single_table`); the validator rejects a missing or unknown layout in 1.2.0 sessions; 1.1.0 sessions stay valid with the private mapping file. Windows: 415 passed; macOS and Ubuntu in CI (GES-99 comment). |
| C22 | 4 pairs: pass; 1 not run yet | 2026-12-19 to 2026-12-27 | HW-S6-MD, HW-S6-MA, HW-S6-EC, HW-S6-MBD | HW-S6-MD: both home sessions pass the validator (GES-98 comment). HW-S6-MA: S20261220-192311 validator PASS, alignment OK, 90.78 packets/s, 0.24 % loss, `placement` as in the checklist (two_tables_open_line, 1.0 m, both 0.38 m), 48 of 50 trials accepted (2 `wrong_gesture`); second session S20261222-082038 validator PASS, 90.98 packets/s, 0.02 % loss, 50 of 50 accepted (GES-103 comments). HW-S6-MBD, recorded by Mert Aydul as the participant in his own room with B7/B8, in place of the recorder's home sessions: 24 Dec validator PASS, alignment OK, 90.89 packets/s, 0.12 % loss, 49 of 50 accepted (1 `wrong_gesture`); 27 Dec validator PASS, alignment OK, 90.94 packets/s, 0.06 % loss, 50 of 50 accepted. Because they add no new participant or room, GES-104 decides how they are used in `csi-v3`. HW-S6-EC: first home session on 23 Dec validator PASS, 90.07 packets/s, 1.01 % loss, 50 of 50 accepted; second home session on 26 Dec validator PASS, alignment OK, 90.33 packets/s, 0.73 % loss, 50 of 50 accepted (GES-103). HW-S6-SG: first session not in the shared folder yet (GES-103, 26 Dec). |
| C23 | pass | 2026-12-21 | HW-S6-EC | Validator PASS, 90.96 packets/s, 0.04 % loss, 45 of 50 trials accepted: 1 `cue_missed`, and 4 marked `other` after the recording because the cue beeps were sometimes late and the signal check showed no movement in those trials (reported by the recorder in the PR #38 review). |
| C24 | not run | | | Waits for the Sprint 6 sessions of two members (GES-104 in progress at the end of the sprint). Carried over to Sprint 7. |
| C25 | pass | 2026-12-22, merged 2026-12-24 | PR #34, main 27f8bf6 | Held-out day and room folds added; reviewed and approved in PR #34 and merged on 24 Dec (GES-100 done). |
| C26 | pass | 2026-12-22, merged 2026-12-24 | PR #34, main 27f8bf6 | Leakage checks 3, 4, 6 and 7 added; check 6 compares only the major schema version (1.1.0 and 1.2.0 together), confirmed in the review. |
| C27 | partly run | 2026-12-22 | PR #34, HW-S6-MD sessions | The split tool on one member's Sprint 6 sessions: the held-out day fold trains on the first day and tests on the second; the continuous recording is left out (GES-100 review). The run on `csi-v3` waits for C24. |
| C28 | pass | 2026-12-22 | PR #32, main 1134c80 | `atol=1e-3` with a comment giving the solver tolerance (torch 2.15.0+cpu on Windows: probabilities differ by 2.8e-4); the Windows `models` job, which runs `tests/models`, passed on PR #35. |
| C29 | pass | 2026-12-22 | PR #32, PR #36; PR #35 checks | New `models` job (Python 3.13, CPU torch 2.15.0) runs `pytest tests/models` on Ubuntu and Windows on every pull request; both passed on PR #35. Since PR #36 (GES-110, 22 Dec) the job also runs the CNN replay test, which passes on Ubuntu and Windows. Since 22 Dec the `pytest` and `models` checks on Ubuntu and Windows are required for a merge to main (GES-108). |
| C30 | pass | 2026-12-22 | PR #32 | `docs/dataset-versions/csi-v2.md`: content SHA-256 7b5506d3…, as in the GES-89 models; the summary states that the version mixes the single-table and two-table setups. |
| C31 | not run | | | Waits for C24 and C27. Carried over to Sprint 7. |
| C32 | pass (synthetic); recorded sessions: replay runs, recognition weak | 2026-12-20 to 2026-12-22 | PR #31, main c5c0b8d | Synthetic sessions and a fake recognizer: tests pass, CI on Windows, macOS and Ubuntu. Replay with the saved CNN (csi-v2) on one member's two home sessions ran without errors; 76 % and 58 % of the cue windows correct, all pushes classified as slow waves; the same errors appear without the replay, so they come from the model (GES-102 comments). The hold-off limit and the broken-line error were added after the review. |
| C33 | pass | 2026-12-22, merged 2026-12-23 | PR #35 at aa33802, main 342915f | 18 new tests (log, player, room mapping, pause, another mode, leaving the screen, simulation without a replay, bad log); one writes a log with the real GES-102 replay of a synthetic session. `tests/app_setup` and `tests/runtime`: 87 passed on Windows (Python 3.14); full suite 531 passed, 8 skipped on Linux (Python 3.13); all 5 CI checks of PR #35 pass. In the review, Muhammet Demir ran the app on two command logs written by the GES-102 replay of recorded sessions with a saved CNN: 93 of 93 and 86 of 86 gestures shown, with the same commands as in the logs. Merged on 23 Dec (GES-106 done). |
| C34 | 4 of 5 pairs: pass; 1 not run yet | 2026-12-20 to 2026-12-26 | HW-S6-MD, HW-S6-MA, HW-S6-EC, HW-S6-MBD | HW-S6-MD: S20261220-200647 validator PASS with 0 warnings, 90.6 packets/s, 0.48 % loss (GES-109). HW-S6-MA: S20261222-082924, recorded right after the second home session, validator PASS, 90.98 packets/s, 0.01 % loss, no pauses of 1 s or longer. HW-S6-MBD, recorded by Mert Aydul with B7/B8 on 24 Dec after the cued session: validator PASS, 90.9 packets/s, 0.11 % loss, no pauses of 1 s or longer. HW-S6-EC: 26 Dec, validator PASS, 89.12 packets/s, 2.06 % loss, one pause of 2.8 s; a first attempt with almost no movement was replaced (GES-103). |

## Platform differences found in Sprint 6

| Platform | Difference | Check | Resolution |
|---|---|---|---|
| Windows, torch 2.15.0 CPU | The Mantis frozen-mode test against the scikit-learn reference failed with the old tolerance (probabilities differ by 2.8e-4) | C28 | Tolerance set to the solver's stopping tolerance (`atol=1e-3`) in GES-101 |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` is refused where running scripts is disabled | C20, C22 | Call `.venv\Scripts\python.exe` directly; no activation needed |
| Windows, global Python 3.12 | The recording tool refuses Python 3.12 on Windows (15 ms host timestamps) | C22 | Use the project's `.venv` (Python 3.13 or newer) |
| macOS (GitHub Actions) | macOS jobs waited 5 to 10 minutes or were cancelled after 15 minutes without running a test (GitHub runner capacity, 22 Dec) | C29 | The macOS check still runs but is not required for a merge until the runners are reliable (GES-108) |

## Problems found by these checks

| Found in | Problem | Resolution |
|---|---|---|
| C22, HW-S6-MD | The session id uses the UTC date, so two sessions recorded on 19 and 20 Dec local time both show 20261219 | Not a problem: the held-out day split uses `recording_date` (local date); confirmed in GES-98. The two sessions are 42 minutes apart across midnight, so GES-105 marks that room's held-out day result as recorded under almost the same conditions |
| C32 | The saved CNN (csi-v2) classifies all pushes of the new home sessions as slow waves; many gestures are reported between trials | Model result, not a replay error (same errors without the replay). Reported in GES-102; the comparison on `csi-v3` is C31 |
| C33, review of PR #31 | The command log reader named no file or line for a broken line | Fixed in GES-102 before the merge (f442c13) |
| C20, HW-S6-MBD | One receiver lost 7.56 % and 4.78 % of the packets with a sender that works with another receiver | Board set aside and replaced by B8 (0.05 % loss) before any session was recorded with it |

## Open items of the Sprint 5 plan

| Sprint 5 open item | Status in Sprint 6 |
|---|---|
| Split on the two recorded sessions (C18) | Done in the GES-90 official run on `csi-v1` (2026-12-13): two held-out participant folds, both passing leakage checks 1, 2 and 5 (GES-90 Jira comment; Confluence "Sprint 5 Recognizer Comparison (GES-90)"). |
| Model comparison (GES-90) | Merged in PR #29. Repeated on `csi-v3` with all three splits in C31. |
| CI: CPU torch job, required status check, run on push to main | CPU torch job: done (C29, GES-101). Since 22 Dec a merge to main needs one approval, a branch up to date with main and the four required checks (GES-108); macOS is not required for now. The CNN replay test runs in CI (GES-110, PR #36). |
| Cue beeps on Windows | Documented in the collection README (GES-95, PR #27). |

## Carried over to Sprint 7

| Check | What is left | Issue |
|---|---|---|
| C20, C22, C34 | Link check, sessions and continuous recording of HW-S6-SG; its board pair | GES-98, GES-103 |
| C24 | Dataset version `csi-v3` | GES-104 |
| C27 | Split command on `csi-v3` | GES-100, GES-104 |
| C31 | Recognizer comparison on `csi-v3` | GES-105 |
