# Cued-trial recording flow (GES-71, real receivers GES-80)

Records one session of scripted trials: push, slow wave, fast wave and no gesture, with the label
and the cue times saved automatically. The files follow
[`docs/csi-session-contract-v1.md`](../../../../docs/csi-session-contract-v1.md) (Section 3) and the
[recording procedure](https://gestura-se4910.atlassian.net/wiki/spaces/GP/pages/23101469/Recording+Procedure+and+Consent+Form) (GES-73).

## What a session does

1. Creates `sessions/<YYYY-MM-DD>_<session_id>/session.json` before capture.
2. Waits for the gain warm-up: 100 records from every receiver, counted from the session start
   and again from every receiver restart or reconnect. On Windows opening the port does not reset
   the receiver, so no header row arrives (reader README, "Receiver resets"); the receiver was
   already running, and after 100 records its gain is fixed in any case.
3. Signal check (10 s): every receiver connected, at least 80 packets/s and loss below 5 % of the
   sender ids in the interval (NFR-09, GES-70 method). The result is stored in `session.json`
   (`estimated_loss_percent` per receiver); the session stops if the check fails.
4. 50 trials in random order: 10 push, 10 slow wave, 10 fast wave, 20 no gesture. For each trial
   the class is shown, a high beep starts a 3 s cue window and a low beep ends it. The recorder then
   presses Enter (OK), or types `f` and picks a reason, or types `f1`-`f4` to give the reason at once
   (failed trials stay in the file with `failed=true`). Any other answer is asked again.
   Right before each start beep the warm-up is checked again: if a receiver restarted or
   reconnected during the session (it boots again when its USB cable is plugged back), the start
   beep waits until it has sent 100 records.
5. `trials.csv` is rewritten after every trial, so an interrupted session keeps its trials.
   `end_time_utc` is written at the end.
6. With real receivers: `receivers/<receiver_id>.ndjson` and `events.ndjson` are written by the
   host reader (GES-69) during the session, and the final `packet_metrics` (GES-70, rate over the
   whole capture, `provisional: false`) at the end, also when the session stops early. The tool
   then runs the alignment check and the session validator (GES-72).

Labels are matched to packets by `host_monotonic_ns`; the cue times are taken just before each beep.

## Real receivers

Use Python 3.13 or newer on Windows: Python 3.12 gives host timestamps in about 15 ms steps there
(Sprint 4 test plan, C9), and the tool refuses to record with it. Install the packages with
`python -m pip install -r requirements.txt` (the reader needs `pyserial`).

1. Copy `recording-setup.example.json` to the private folder and fill it in for the room: the
   USB serial numbers (`python -m gestura.acquisition.reader --list-ports`), the firmware commits
   and the coded placement. Channel and bandwidth are taken from `link`. The example has the
   Sprint 6 layout `two_tables_open_line` (recording procedure, Section 6). The distance and the
   heights are `null` on purpose: measure them with a tape (distance about 1 m between the PCB
   antennas; both boards at the same height, the height of your tables, from the floor to the
   antenna) and enter the measured values. The tool refuses a setup file in which one is missing.
   `placement.layout` in the setup file is optional; when it is given, it must match `--layout`.
2. Connect the receiver(s) and power the sender, then run, from the repository root:

```
$env:PYTHONPATH = "src"
py -m gestura.app.collection.record_session --setup "<private folder>\setup-R1.json" --out "<private folder>\Gestura CSI Recordings" --participant P1 --recorder P1 --room R1 --room-type campus --layout two_tables_open_line --other-people 0
```

Here the participant records themselves (GES-83, GES-84): `--recorder` is the participant's own
code and nobody else is in the room. When another member records from inside the room, use
`--recorder P2 --other-people 1 --recorder-in-room` (the recorder counts as another person).

`--layout` is required for every session and is written to `placement.layout` in `session.json`
(schema 1.2.0, GES-99): `two_tables_open_line` when each board stands on its own table at the inner
edge with open space under the line between them (the Sprint 6 setup, GES-98), `single_table` when
both boards stand on one table. If the setup file also gives `placement.layout`, the two must agree.

`--out` is the dataset root; the session goes to `sessions/<date>_<session_id>/` inside it. The
tool refuses an `--out` inside the repository, so no recording can be committed. A receiver that
is not connected stops the tool before any file is written. During the session a disconnect,
stall, restart or configuration mismatch is shown, so the recorder can mark the affected trial as
failed.

## Dry run (no boards, test data)

From the repository root, with `src` on the Python path:

Windows (PowerShell):

```
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m gestura.app.collection.record_session --dry-run --participant P1 --recorder P2 --room R1 --room-type campus --layout two_tables_open_line --other-people 1 --recorder-in-room
```

macOS:

```
PYTHONPATH=src .venv/bin/python -m gestura.app.collection.record_session --dry-run --participant P1 --recorder P2 --room R1 --room-type campus --layout two_tables_open_line --other-people 1 --recorder-in-room
```

This runs in real time with beeps and prompts (about 6 minutes). Add `--auto` for a run of a few
seconds with no prompts and no waiting. A dry run uses synthetic receivers at 90 packets/s (the rate
measured in GES-68), writes to `data/dry_runs/` (ignored by git), stores `dry-run <commit>` as
`collection_tool_version` and `synthetic` as the firmware commit, and prints the label/timestamp
alignment check at the end. Its output is test data, never a participant recording.

On macOS the cue tones need `sounddevice` (installed from `requirements.txt`); they then start about
30 ms after the recorded cue time, a fixed offset. Without it they fall back to `afplay`, which can
start 0.3-0.9 s late, and a warning is printed.

On Windows the cue tones use `winsound.Beep` (150 ms). On some laptops the audio device sleeps
while nothing is playing, and the short beeps are then not heard (GES-84, Windows 10). Play quiet
audio in the background for the whole session. If the first beeps are not heard, stop the session
at once, delete it and record it again; it is not part of the dataset.

A dry run writes no `receivers/*.ndjson` or `events.ndjson`, and its `packet_metrics` stay
placeholders with `provisional: true`.

## Not yet included

- Continuous `continuous_no_gesture` sessions (10 minutes, no trials).
- A restart or reconnect inside a cue window is not marked by the flow: the recorder is told and
  marks the trial failed. The events are in `events.ndjson`, so processing (GES-87) can also
  leave out the 100 records after them.

## Choices to confirm in review

- Cue window 3 s for every class (slow wave lasts 2-3 s), 2 s lead-in, 2 s rest.
- Signal check: 10 s, every receiver connected, at least 80 packets/s and loss below 5 %.
- `trial_id` is a number from 1; failure reasons are `cue_missed`, `hand_not_through_line`,
  `wrong_gesture`, `other` (examples from the procedure, Section 7).

## Tests

```
python -m pip install -r requirements.txt
python -m pytest tests
```

`tests/test_recording_with_reader.py` runs whole sessions through the host reader with fake serial
ports (with and without a header row, 10 % loss, a missing receiver), so no board is needed.
