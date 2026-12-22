# Dataset version `csi-v2`

Built on 2026-12-13 with `python -m gestura.dataset.version` (GES-85) at commit `cff4431`. The version file `versions/csi-v2.json` in the private dataset folder lists each session with its `session_id`, schema version and the SHA-256 of every file. Session ids, recording dates and participant and room codes are not given here.

- Content SHA-256: `7b5506d303554779ffe49e4203aeb1f8f2d0c080ce07bdb9902294230e0c942d`
- Schema version: 1.1.0
- Sessions: 3 used (3 `cued_trials`, 0 `continuous_no_gesture`), 0 left out; chosen with `--sessions`

Check a copy of the dataset with `python -m gestura.dataset.version "<Gestura CSI Recordings>" --check csi-v2`.

## Sessions per room, participant and day

| Group | Number | Sessions in each |
|---|---|---|
| Rooms | 2 (1 residential, 1 campus) | 2, 1 |
| Participants | 2 | 2, 1 |
| Recording days | 3 | 1, 1, 1 |

Room role: 3 sessions in `dataset` rooms, 0 in the `final_demo` room.

## Board setup per session

Table layout, board heights and the distance from the sender, from `placement` in `session.json`. The layout of a session recorded before schema 1.2.0 comes from the private `session-layouts.json` (marked "mapping file"). The free-text placement description stays in the private version file. A version holds the sessions of one setup.

**The table layout of 3 sessions is unknown: add them to `session-layouts.json`.**

**The board heights or distances differ between the sessions of this version.**

| Session | Room type | Layout | Sender height | Receiver | Receiver height | Distance |
|---|---|---|---|---|---|---|
| 1 | campus | **unknown** | 0.75 m | rx1 | 0.75 m | 1 m |
| 2 | residential | **unknown** | 0.75 m | rx1 | 0.75 m | 1 m |
| 3 | residential | **unknown** | 0.45 m | rx1 | 0.45 m | 1 m |

## Accepted samples per class (NFR-04)

Counted from the trial labels in `trials.csv`; failed trials are left out.

| Class | Accepted | Failed | NFR-04 target | Reached |
|---|---|---|---|---|
| `push` | 30 | 0 | 432 | 7 % |
| `slow_wave` | 29 | 1 | 432 | 7 % |
| `fast_wave` | 29 | 1 | 432 | 7 % |
| `no_gesture` | 60 | 0 | 864 | 7 % |
| Total | 148 | 2 | 2160 | 7 % |

## Packet rate and loss per session (NFR-09)

Sessions are numbered by start time. NFR-09: at least 80 packets/s and loss below 5 %, from the final packet metrics in `session.json` (GES-70).

| Session | Type | Room type | Accepted trials | Receiver | Packets/s | Loss | NFR-09 |
|---|---|---|---|---|---|---|---|
| 1 | `cued_trials` | campus | 49 | rx1 | 90.99 | 0.01 % | met |
| 2 | `cued_trials` | residential | 49 | rx1 | 90.91 | 0.02 % | met |
| 3 | `cued_trials` | residential | 50 | rx1 | 90.91 | 0.01 % | met |

## Sessions left out

None: every session passed the session validator and meets NFR-09.

## Note (GES-101)

This version mixes the single-table and two-table setups: session 3 (0.45 m) was recorded with the two-table setup (`two_tables_open_line`), sessions 1 and 2 (0.75 m) with the earlier single-table setup. The layouts above are shown as unknown because the version was built before GES-99 stored the table layout in the version file; a version cannot be rebuilt under the same name. The layout of session 3 is recorded in the private `session-layouts.json`. Use `csi-v3` for results on one setup.
