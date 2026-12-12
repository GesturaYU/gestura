# Dataset version `csi-v1`

Built on 2026-12-12 with `python -m gestura.dataset.version` (GES-85) at commit `042b735`. The version file `versions/csi-v1.json` in the private dataset folder lists each session with its `session_id`, schema version and the SHA-256 of every file. Session ids, recording dates and participant and room codes are not given here.

- Content SHA-256: `727c012a37ba6e84999165fad29cb6c016bc4755934de2c0f0f066c37b4f423b`
- Schema version: 1.1.0
- Sessions: 2 used (2 `cued_trials`, 0 `continuous_no_gesture`), 0 left out

Check a copy of the dataset with `python -m gestura.dataset.version "<Gestura CSI Recordings>" --check csi-v1`.

## Sessions per room, participant and day

| Group | Number | Sessions in each |
|---|---|---|
| Rooms | 2 (1 residential, 1 campus) | 1, 1 |
| Participants | 2 | 1, 1 |
| Recording days | 2 | 1, 1 |

Room role: 2 sessions in `dataset` rooms, 0 in the `final_demo` room.

## Accepted samples per class (NFR-04)

Counted from the trial labels in `trials.csv`; failed trials are left out.

| Class | Accepted | Failed | NFR-04 target | Reached |
|---|---|---|---|---|
| `push` | 20 | 0 | 432 | 5 % |
| `slow_wave` | 19 | 1 | 432 | 4 % |
| `fast_wave` | 19 | 1 | 432 | 4 % |
| `no_gesture` | 40 | 0 | 864 | 5 % |
| Total | 98 | 2 | 2160 | 5 % |

## Packet rate and loss per session (NFR-09)

Sessions are numbered by start time. NFR-09: at least 80 packets/s and loss below 5 %, from the final packet metrics in `session.json` (GES-70).

| Session | Type | Room type | Accepted trials | Receiver | Packets/s | Loss | NFR-09 |
|---|---|---|---|---|---|---|---|
| 1 | `cued_trials` | campus | 49 | rx1 | 90.99 | 0.01 % | met |
| 2 | `cued_trials` | residential | 49 | rx1 | 90.91 | 0.02 % | met |

## Sessions left out

None: every session passed the session validator and meets NFR-09.
