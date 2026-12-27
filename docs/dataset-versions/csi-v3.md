# Dataset version `csi-v3`

Built on 2026-12-27 with `python -m gestura.dataset.version` (GES-85) at commit `d4c8337`. The version file `versions/csi-v3.json` in the private dataset folder lists each session with its `session_id`, schema version and the SHA-256 of every file. Session ids, recording dates and participant and room codes are not given here.

- Content SHA-256: `c6e02a0a82b2747a763ecf5c39fa62f9903c9b25823d6571373075f93f5c57fb`
- Schema version: 1.1.0, 1.2.0
- Sessions: 16 used (11 `cued_trials`, 5 `continuous_no_gesture`), 0 left out; chosen with `--sessions`

Check a copy of the dataset with `python -m gestura.dataset.version "<Gestura CSI Recordings>" --check csi-v3`.

## Sessions per room, participant and day

| Group | Number | Sessions in each |
|---|---|---|
| Rooms | 5 (4 residential, 1 campus) | 6, 3, 3, 3, 1 |
| Participants | 5 | 4, 3, 3, 3, 3 |
| Recording days | 9 | 3, 3, 2, 2, 2, 1, 1, 1, 1 |

Room role: 16 sessions in `dataset` rooms, 0 in the `final_demo` room.

## Board setup per session

Table layout, board heights and the distance from the sender, from `placement` in `session.json`. The layout of a session recorded before schema 1.2.0 comes from the private `session-layouts.json` (marked "mapping file"). The free-text placement description stays in the private version file. A version holds the sessions of one setup.

**The board heights or distances differ between the sessions of this version.**

| Session | Room type | Layout | Sender height | Receiver | Receiver height | Distance |
|---|---|---|---|---|---|---|
| 1 | residential | `two_tables_open_line` (mapping file) | 0.45 m | rx1 | 0.45 m | 1 m |
| 2 | residential | `two_tables_open_line` | 0.55 m | rx1 | 0.55 m | 1 m |
| 3 | residential | `two_tables_open_line` | 0.55 m | rx1 | 0.55 m | 1 m |
| 4 | residential | `two_tables_open_line` | 0.38 m | rx1 | 0.38 m | 1 m |
| 5 | residential | `two_tables_open_line` | 0.55 m | rx1 | 0.55 m | 1 m |
| 6 | campus | `two_tables_open_line` | 0.75 m | rx1 | 0.75 m | 1 m |
| 7 | residential | `two_tables_open_line` | 0.38 m | rx1 | 0.38 m | 1 m |
| 8 | residential | `two_tables_open_line` | 0.38 m | rx1 | 0.38 m | 1 m |
| 9 | residential | `two_tables_open_line` | 0.79 m | rx1 | 0.79 m | 1.04 m |
| 10 | residential | `two_tables_open_line` | 0.38 m | rx1 | 0.38 m | 1 m |
| 11 | residential | `two_tables_open_line` | 0.38 m | rx1 | 0.38 m | 1 m |
| 12 | residential | `two_tables_open_line` | 0.79 m | rx1 | 0.79 m | 1.04 m |
| 13 | residential | `two_tables_open_line` | 0.79 m | rx1 | 0.79 m | 1.04 m |
| 14 | residential | `two_tables_open_line` | 0.38 m | rx1 | 0.38 m | 1 m |
| 15 | residential | `two_tables_open_line` | 0.45 m | rx1 | 0.45 m | 1 m |
| 16 | residential | `two_tables_open_line` | 0.45 m | rx1 | 0.45 m | 1 m |

## Accepted samples per class (NFR-04)

Counted from the trial labels in `trials.csv`; failed trials are left out.

| Class | Accepted | Failed | NFR-04 target | Reached |
|---|---|---|---|---|
| `push` | 105 | 5 | 432 | 24 % |
| `slow_wave` | 108 | 2 | 432 | 25 % |
| `fast_wave` | 107 | 3 | 432 | 25 % |
| `no_gesture` | 220 | 0 | 864 | 25 % |
| Total | 540 | 10 | 2160 | 25 % |

## Packet rate and loss per session (NFR-09)

Sessions are numbered by start time. NFR-09: at least 80 packets/s and loss below 5 %, from the final packet metrics in `session.json` (GES-70).

| Session | Type | Room type | Accepted trials | Receiver | Packets/s | Loss | NFR-09 |
|---|---|---|---|---|---|---|---|
| 1 | `cued_trials` | residential | 50 | rx1 | 90.91 | 0.01 % | met |
| 2 | `cued_trials` | residential | 49 | rx1 | 90.68 | 0.34 % | met |
| 3 | `cued_trials` | residential | 50 | rx1 | 90.87 | 0.14 % | met |
| 4 | `cued_trials` | residential | 48 | rx1 | 90.78 | 0.24 % | met |
| 5 | `continuous_no_gesture` | residential | 0 | rx1 | 90.56 | 0.48 % | met |
| 6 | `cued_trials` | campus | 45 | rx1 | 90.96 | 0.04 % | met |
| 7 | `cued_trials` | residential | 50 | rx1 | 90.98 | 0.02 % | met |
| 8 | `continuous_no_gesture` | residential | 0 | rx1 | 90.98 | 0.01 % | met |
| 9 | `cued_trials` | residential | 50 | rx1 | 90.07 | 1.01 % | met |
| 10 | `cued_trials` | residential | 49 | rx1 | 90.89 | 0.12 % | met |
| 11 | `continuous_no_gesture` | residential | 0 | rx1 | 90.9 | 0.11 % | met |
| 12 | `cued_trials` | residential | 50 | rx1 | 90.33 | 0.73 % | met |
| 13 | `continuous_no_gesture` | residential | 0 | rx1 | 89.12 | 2.06 % | met |
| 14 | `cued_trials` | residential | 50 | rx1 | 90.94 | 0.06 % | met |
| 15 | `cued_trials` | residential | 49 | rx1 | 90.7 | 0.24 % | met |
| 16 | `continuous_no_gesture` | residential | 0 | rx1 | 90.73 | 0.24 % | met |

## Sessions left out

None: every session passed the session validator and meets NFR-09.

## Notes (GES-104)

- **Sessions.** The Sprint 6 home sessions and continuous recordings of the five recorders, the campus reference session (GES-103) and the 12 December two-table session, as agreed in GES-98. The two earlier single-table sessions are not in this version (not chosen with `--sessions`), so the version holds only the two-table layout.
- **Board heights.** Each recorder keeps their own table height in all of their sessions (GES-98); the heights therefore differ between rooms, and the warning above is expected. The layout and the distance of about 1 m are the same in every session.
- **Rooms.** One participant recorded in another member's home room, so the version has 5 rooms, not the at least 6 of GES-98 (question 2). The held-out room comparison has 5 folds.
- **NFR-04.** Not met, as expected for Sprint 6 (GES-98, question 6); the remaining samples are collected in Sprint 7.
- **Splits.** `python -m gestura.evaluation.splits` on the sessions of this version (GES-100): 1 held-out day fold (the campus room has one recording day and is left out), 5 held-out participant folds and 5 held-out room folds. All 11 folds pass the leakage checks.
