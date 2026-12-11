# Sprint 5 test plan and results

Jira: GES-91. Sprint 5 (30 November-13 December 2026). Contract:
[`csi-session-contract-v1.md`](csi-session-contract-v1.md) (1.1.0). Splits:
[`evaluation-splits-v1.md`](evaluation-splits-v1.md).

This plan extends the [Sprint 4 acquisition test plan](sprint4-acquisition-test-plan.md) (GES-75)
with the Sprint 5 checks: the recording flow with a real receiver (the hardware part of C10,
GES-80, GES-83, GES-84), the held-out participant split and its leakage checks (GES-86), and the
automatic test run on pull requests (GES-94). It also updates the open items of the Sprint 4 plan.
Check IDs continue from the Sprint 4 plan; C10 and C12 are Sprint 4 checks whose remaining part was
run in Sprint 5.

The rules of the Sprint 4 plan apply unchanged: outcomes are **pass**, **fail**, **blocked** or
**not run**; a hardware check passes only on a run with physical boards; raw recordings,
participant data and signed consent forms are never in this repository, and only non-sensitive
summaries are recorded here.

Requirement traces follow the Jira issues: GES-80 FR-18 to FR-21 and NFR-09 (with GES-70),
GES-83 and GES-84 FR-18 to FR-21, GES-86 UC22, GES-94 D10 and D12.

## Board configurations

| ID | Used in | Host | Boards |
|---|---|---|---|
| HW-W2 | GES-80 hardware check (Muhammet Demir, 2026-12-06) | Windows, Python 3.13 | One receiver (`rx1`), one sender. Details in the GES-80 Jira comment. |
| HW-C1 | GES-84 session S20261208-162456 (Mert Aydul, 2026-12-08) | Windows 10 laptop, Python 3.14 | Sender B1 and receiver B2 (`rx1`, CH343 USB serial 5C37270507 on COM5), both firmware 4d7d4f2 (main), gain `forced_after_100_packets`. Campus room R6, boards on a desk, 0.75 m high, 1.0 m apart, antennas facing. |
| HW-R1 | GES-83 session S20261210-160835 (Sadıkhan Görmüş, 2026-12-10) | Not recorded in GES-83 | Sender B4 and receiver B3 (`rx1`, CH343 USB serial 5D2F052124), both firmware 83af062 (firmware files unchanged in 4d7d4f2). Residential room R5, about 1 m apart at 0.75 m, antennas facing. |

All configurations use one receiver (GES-81 decision), channel 11, 20 MHz (HT20), ESP-NOW at a
configured 100 packets/s and 921600 baud on the receiver's CH343 port (firmware/README.md).

## Checks

| ID | Check | Issue / trace | Input or setup | Expected outcome | Type | Evidence |
|---|---|---|---|---|---|---|
| C10 | Trial labels and timing, hardware part | GES-80, GES-83, GES-84; FR-18, FR-19 | The recording flow with the host reader and one real receiver, 50 cued trials (`python -m gestura.app.collection.record_session`, collection README) | 50 trials covering the four classes; every trial has its label and cue times; labels align with packets by `host_monotonic_ns`; each accepted 3 s window holds the packets of its cue interval | Hardware | GES-80, GES-83, GES-84 Jira comments; [PR #17](https://github.com/GesturaYU/gestura/pull/17) |
| C12 | Required metadata validation on real sessions | GES-72, GES-83, GES-84; FR-20, FR-21 | Session validator on each recorded session (`python -m gestura.dataset.validate <session dir>`) | PASS with 0 errors; warnings, if any, are explained | Hardware recording | GES-83, GES-84 Jira comments |
| C14 | Signal check and packet metrics of a real session | GES-80, GES-70; FR-05, FR-06, NFR-09 | The recording flow's signal check before the first trial and the final `packet_metrics` in `session.json` | Signal check passes before trials start; `provisional: false`; rate and loss compared with NFR-09 (at least 80 packets/s, loss below 5 %), not claimed unless measured | Hardware | `session.json` (private folder); GES-80, GES-83, GES-84 Jira comments |
| C15 | Disconnect during a recording | GES-80; FR-04 | Receiver unplugged and plugged back during a session, then Ctrl+C | The disconnect is shown and logged; finished trials are kept; the next trial waits for the gain warm-up; final metrics are written and the validator passes | Hardware | GES-80 Jira comment; PR #17 |
| C16 | Held-out participant folds | GES-86; UC22 | Synthetic sessions in `tests/evaluation/test_splits.py`: five participants, the Sprint 5 case of two self-recorded participants, the recorder rule, `final_demo` and `continuous_no_gesture` sessions | One fold per participant; a session is never divided; validation is the cyclic next participant, empty with two participants; a session in which the held-out participant was the recorder in the room is left out of that fold only | Synthetic | `tests/evaluation/test_splits.py` |
| C17 | Leakage checks 1, 2 and 5 | GES-86; UC22 | Synthetic folds built by the code and by hand, including leaking folds, a failed trial, a test trial used in training and window trials moved to another side | Every leaking fold is rejected with its check number; only passed folds may give a result; check 5 is run on the trials the windows actually hold | Synthetic | `tests/evaluation/test_splits.py` |
| C18 | Split command on the recorded sessions | GES-86, GES-85; UC22 | `python -m gestura.evaluation.splits "<private folder>\Gestura CSI Recordings"` on the recorded dataset | With the two Sprint 5 sessions (P2 in R6, P5 in R5, both self-recorded): two folds, each training on one session and testing on the other, validation empty, both passing checks 1, 2 and 5. With fewer than two participants the fold is rejected by check 0 | Hardware recording | Command output; GES-85, GES-90 |
| C19 | Tests on every pull request | GES-94 | `.github/workflows/tests.yml` on a pull request to main | `python -m pytest` runs on Ubuntu, Windows and macOS with Python 3.13 from `requirements.txt`; tests that need a receiver, a specific system or torch are skipped with a reason; the pull request shows the result | Repository check | [PR #21](https://github.com/GesturaYU/gestura/pull/21); CONTRIBUTING.md, "Continuous integration" |

## How to repeat the checks

From the repository root, with `src` on the Python path, as in the Sprint 4 plan. The private
folder is the "Gestura CSI Recordings" folder (contract Section 4); its paths are never committed.

| Checks | Command |
|---|---|
| C10, C14, C15 (boards) | `python -m gestura.app.collection.record_session` with the options in `src/gestura/app/collection/README.md`; for C15 unplug the receiver during a trial, plug it back, then press Ctrl+C |
| C12 | `python -m gestura.dataset.validate "<private folder>\Gestura CSI Recordings"` |
| C16, C17 | `python -m pytest tests/evaluation` |
| C18 | `python -m gestura.evaluation.splits "<private folder>\Gestura CSI Recordings"` |
| C19 | Open a pull request to main; the "Tests" checks appear on it. Locally: `python -m pytest -rs` |

## Results

| ID | Outcome | Date | Configuration | Result |
|---|---|---|---|---|
| C10 | hardware: pass | 2026-12-06, 2026-12-08, 2026-12-10 | HW-W2, HW-C1, HW-R1 | HW-W2: 50 trials aligned with packets, 271-274 packets per 3 s window. HW-C1: 50 trials (push 10, slow wave 10, fast wave 10, no gesture 20), 1 marked failed during the session (trial 5, fast wave, wrong gesture), 49 accepted; alignment OK. HW-R1: 50 trials with the same class counts, 1 marked failed (trial 37, slow wave, cue missed), 49 accepted; alignment OK, 273-274 packets per accepted 3 s window. |
| C12 | pass | 2026-12-08, 2026-12-10 | HW-C1, HW-R1 | Both sessions: PASS, 0 errors, 0 warnings, schema 1.1.0. HW-C1 was also validated again after its placeholder codes were corrected (see Problems). |
| C14 | pass; NFR-09 met (measured) | 2026-12-06, 2026-12-08, 2026-12-10 | HW-W2, HW-C1, HW-R1 | HW-W2: 90.93 packets/s, 0.07 % loss, `provisional: false`. HW-C1: signal check passed (91.1 packets/s over 10 s); 90.99 packets/s, 0.01 % loss (3 of 45,194 ids missing), 0 disconnects, 0 sender restarts, 1 malformed line. HW-R1: 90.91 packets/s, 0.02 % loss (7 of 38,414 ids missing), 0 disconnects, 0 sender restarts, 1 malformed line (the last line, cut when the capture stopped). All above 80 packets/s and below 5 % loss. |
| C15 | pass | 2026-12-06 | HW-W2 | Disconnect shown and logged, finished trials kept, final metrics written, validator PASS. The run found that the trial after a reconnect did not wait for the gain warm-up; fixed in PR #17 before the merge. |
| C16 | pass | 2026-12-12 | Linux, Python 3.13.18, main afd52bd | `tests/evaluation`: 48 passed. |
| C17 | pass | 2026-12-12 | Linux, Python 3.13.18, main afd52bd | Included in the 48 tests of C16. |
| C18 | one session: pass (rejected as expected); two sessions: not run | 2026-12-10, 2026-12-12 | HW-C1 session; split code at main afd52bd | With only the GES-84 session (P2): 1 fold, rejected by check 0 (no training sessions); test side 49 accepted trials (push 10, slow wave 10, fast wave 9, no gesture 20). The run with both sessions waits for the dataset version (GES-85). |
| C19 | pass | 2026-12-10 | GitHub Actions, PR #21 at c449912 | All three jobs passed: ubuntu 84 s, macOS 91 s, windows 115 s. Full suite on main afd52bd locally (Linux, Python 3.13.18): 274 passed, 2 skipped (the Windows drive-letter tests). |

## Problems found by these checks

| Found in | Problem | Resolution |
|---|---|---|
| C15, HW-W2 | The trial after a reconnect did not wait for the gain warm-up | Fixed in PR #17 before the merge |
| C10, HW-C1 | On the Windows 10 laptop the 150 ms cue beeps were not heard at the start: the audio device was asleep. Two attempts were stopped at the start and deleted; they are not part of the dataset | Quiet background audio during the session fixed it. Reported for the recording flow; to be documented in the collection README |
| C12, HW-C1 | The private code lists did not exist on the recording day, so the session was recorded with placeholder codes (R99, P1) | Corrected to R6 and P2 in `session.json`, with a backup of the original; the validator passes. The code lists were made afterwards and proposed to the team (private folder "Gestura Signed Consent") |
| C19, review | CNN and Mantis tests never run in CI, because `requirements.txt` has no torch; a test that needed CUDA (PR #24) passed only on a machine with a GPU | The CUDA test was fixed in PR #24. A CI job with CPU torch is later work |
| C19, review | The workflow runs only for pull requests to main, so pull requests based on another branch (#23, #24) get no CI until their base is main | Change the base to main after the pull request they build on is merged, then update the branch |

## Open items of the Sprint 4 plan

| Sprint 4 open item | Status after Sprint 5 |
|---|---|
| Two receivers on boards (C5) | Not needed in Sprint 5: every Sprint 5 session uses one receiver (GES-81, splits Section 8). C5 hardware stays blocked until a sprint with two working receivers on all its recording days. |
| Recording flow with real receivers (C10) | Done: C10 hardware pass (GES-80, GES-83, GES-84). |
| Metadata validation (C12) | Done: the validator (GES-72) is on main and both real sessions pass. |
| Stall events in the contract | Done: `receiver_stalled` and `receiver_resumed` are in the contract's events table (PR #10). |
| Timestamps on Windows | The team uses Python 3.13 (CONTRIBUTING.md, Setup), and CI runs Python 3.13. The Windows sessions were recorded with Python 3.13 or newer (HW-W2, HW-C1). |

## Open items for Sprint 6

- **Split on the two recorded sessions (C18):** run when GES-85 has versioned the dataset.
- **Model comparison (GES-90):** the recognizers (GES-88, GES-89, GES-92) have tests on synthetic
  sessions and GES-87 windows; their results on the recorded sessions are GES-90. Sprint 5 has no
  validation sessions, so the settings were fixed in advance (Confluence: "Sprint 5 Fixed Model
  Settings") and no model is selected. The threshold reference picks its thresholds on the
  training session, so its fit score is optimistic, and its rule expects fast waves at about
  3 Hz while the first recorded fast waves were mostly below 0.5 Hz (PR #22); GES-90 should report
  both. Mantis is used in frozen mode, without fine-tuning (PR #24).
- **CI:** a job with CPU torch for the model tests, a required status check on main, and running
  on push to main (PR #21 review).
- **Cue beeps on Windows:** document the sleeping audio device in the collection README.
