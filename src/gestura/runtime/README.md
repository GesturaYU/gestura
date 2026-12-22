# Runtime

The real-time service (receivers -> model -> commands) will live here. For now this folder has
its first step: the **replay of a recorded session** (GES-102).

## Replay of a recorded session (GES-102)

`replay.py` replays a recorded session through a saved recognizer in time order and turns the
recognized gestures into the commands of a mode. Trace: SoW D5 (first step), F4.1, F4.2, UC10 to
UC12, FR-26 to FR-29.

**This is a replay, not the live service.** The packets come from the session's files, not from
the receivers, and **no key is sent to the computer**: the commands are only written to a command
log. The live service, with packets from the receivers, is later work.

```powershell
python -m gestura.runtime.replay "<recordings>\sessions\<session folder>" --model "<saved run folder>" --out "<private folder>\commands.ndjson"
```

| Option | Meaning |
|---|---|
| `--model` | Folder of a saved `cnn` or `mantis` run (`run.json`, `model.pt`, GES-89). Needs the packages of `requirements-models.txt`. The threshold rule has no saved form. |
| `--out` | New command log file. It must be outside the repository (it comes from a recorded session), and an existing file is never overwritten. |
| `--mode` | `presentation` (default), `document` or `media`. |
| `--threshold` | Confidence threshold, default 0.8. |
| `--step` | Seconds between window starts, default 0.5. |
| `--hold-off` | Seconds after a gesture in which no other gesture is reported, default the window length (3 s). |

### How it works

1. A window of the length the model was trained on (3 s at 50 Hz for the Sprint 5 models) slides
   over the packets in time order (host monotonic clock), `--step` apart, from the first time
   every receiver has a packet to the last one. It is made with the shared window step
   (`processing.window_at`), with the settings the models were trained on (`WindowConfig`
   defaults, no `Normalizer`). Windows that cannot be trusted (gain warm-up, missing ids, sender
   restart) are left out and counted in the summary.
2. The model gives the class probabilities of each window. A gesture is reported only when its
   probability is **at least the threshold**; `no_gesture` is never reported. A gesture is known
   when its window is complete, so its time is the end of the window.
3. After a reported gesture, no other gesture is reported for `--hold-off` seconds, so that one
   movement seen by several overlapping windows gives one command. The limit of this rule: of two
   real gestures less than the hold-off (3 s by default) apart, only the first one may be
   reported. The trials of a cued session are further apart, so this matters for the live service
   (for example two quick "next slide" gestures), not for the replay of a cued session.
4. The gesture is turned into the command of the mode with the default mapping of the SoW (the
   same mapping the setup application starts from, `app/setup/model.py`):

   | Gesture | Presentation | Document | Media |
   |---|---|---|---|
   | Push | Next slide | Next step | Next track |
   | Slow wave | Previous slide | Previous step | Previous track |
   | Fast wave | (none) | (none) | Play / pause |

   **A gesture with no command in the mode sends nothing (UC12).** It is still logged, with
   `"command": null`.
5. The end of every cued trial is logged with its cue, so that the commands can be compared with
   the cues.

### The threshold

The threshold is a **fixed value set before the run** and written in the log. It is not chosen on
the replayed session: a threshold tuned on the session it is then tested on would overstate how
well the commands work. **Choosing the threshold on validation data (FR-27) is later work.** In
the same way, replaying a session the model was trained on says nothing about new sessions.

### Command log

The command log (format `gestura-command-log`, version 1) is a UTF-8 text file with one JSON object
per line, in time order. `read_command_log(path)` returns `(header, events, summary)` and refuses
other files, other versions and a log whose replay did not finish; for a broken line it names the
file and the line number. The setup application (GES-106) uses only the gestures of the log and
turns them into commands with the room's own mapping; the commands in the log belong to the
`--mode` of the replay.

**First line, `"kind": "replay_started"`:**

| Key | Value |
|---|---|
| `format`, `version` | `"gestura-command-log"`, `1` |
| `created_utc` | When the log was written |
| `replay`, `keys_sent` | Always `true` and `false`: a replay, no key sent |
| `session_id`, `receivers` | The replayed session and its receivers |
| `model` | `model`, `dataset_version`, `seed`, `code_commit`, `created_utc` of the saved run |
| `mode`, `mapping` | The mode and its gesture -> command mapping (`null`: no command) |
| `threshold`, `threshold_note` | The confidence threshold, fixed before the run |
| `window` | `rate_hz`, `length_s`, `step_s`, `per_packet_gain`, `relative` |
| `hold_off_s` | Seconds after a gesture in which no other gesture is reported |

**Events.** Every event has `kind`, `host_monotonic_ns` (session's host monotonic clock) and `t_s`
(seconds since the session's first packet).

| `kind` | Other keys |
|---|---|
| `gesture` | `gesture` (`push`, `slow_wave`, `fast_wave`), `confidence` (0 to 1), `command` (the command sent, or `null` when the gesture has none in the mode), `window_start_monotonic_ns` |
| `trial_end` | `trial_id`, `cue` (the class label of the trial), `failed`, `cue_start_monotonic_ns` |

**Comparing commands with cues:** a gesture is logged at the end of its window, so the gesture of
a trial can come shortly after that trial's `trial_end`. Compare the gesture's window
(`window_start_monotonic_ns` to `host_monotonic_ns`) with the cue window
(`cue_start_monotonic_ns` to the `host_monotonic_ns` of `trial_end`), not only the line order.

Events at the same time are ordered gesture first. A continuous session (no `trials.csv`) has no
`trial_end` events.

**Last line, `"kind": "replay_finished"`:** `windows`, `windows_used`, `windows_skipped` (per
reason), `gestures`, `commands`, `gestures_without_command`, `held_by_hold_off`, `trials`.

Example (shortened):

```json
{"kind": "replay_started", "format": "gestura-command-log", "version": 1, "replay": true, "keys_sent": false, "session_id": "S20261201-090000", "mode": "Presentation", "mapping": {"push": "Next slide", "slow_wave": "Previous slide", "fast_wave": null}, "threshold": 0.8, "...": "..."}
{"kind": "gesture", "host_monotonic_ns": 1007533333333, "window_start_monotonic_ns": 1004533333333, "gesture": "slow_wave", "confidence": 0.94, "command": "Previous slide", "t_s": 7.5}
{"kind": "trial_end", "host_monotonic_ns": 1008000000000, "trial_id": 1, "cue": "slow_wave", "failed": false, "cue_start_monotonic_ns": 1005000000000, "t_s": 7.967}
{"kind": "gesture", "host_monotonic_ns": 1014533333333, "window_start_monotonic_ns": 1011533333333, "gesture": "fast_wave", "confidence": 0.94, "command": null, "t_s": 14.5}
{"kind": "replay_finished", "windows": 112, "windows_used": 109, "windows_skipped": {"warm_up": 3}, "gestures": 4, "commands": 2, "gestures_without_command": 2, "held_by_hold_off": 8, "trials": 8}
```

### Tests

`tests/runtime/test_replay.py` uses synthetic sessions (`processing/synthetic.py`) and a fake
recognizer, so it needs neither torch nor a saved model nor participant data. `test_replay_with_cnn.py`
saves and replays a tiny real CNN run; it is skipped without torch. Never report the
commands of a synthetic session as a result.
