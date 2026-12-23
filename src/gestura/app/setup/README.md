# Setup application prototype (GES-93, recognizer output GES-106)

A clickable prototype of the setup application for the core flows of the three happy paths
(SoW, Happy Paths section): Murat sets up a classroom and changes slides, Elif opens her ready
living room and controls music, Zeynep follows a recipe in the Document mode. It is written in
PySide6, the technology the README gives for the setup application, so the screens and rules can
grow into the real application instead of being drawn twice.
Trace: D3, D9; F2.2 to F2.5; UC1 to UC9; FR-07 to FR-17 (and FR-29).

## Run

PySide6 (`PySide6-Essentials`, about 80 MB; Windows, macOS and Linux) is in `requirements.txt`.
From the repository root:

```
python -m pip install -r requirements.txt
python -m gestura.app.setup
```

With `src` on the Python path (`PYTHONPATH=src` on macOS and Linux, `set PYTHONPATH=src` on
Windows). The saved rooms are kept in the user's application data folder (`rooms.json`), not in
the repository; `--rooms <file>.json` uses another file, for example for a demonstration.

**Show a recorded session (GES-106).** With `--replay` the Listening screen takes its gestures
from a recorded session instead of the "Prototype: simulate" buttons:

```
python -m gestura.runtime.replay "<recordings>\sessions\<session folder>" --model "<saved run folder>" --out "<private folder>\commands.ndjson"
python -m gestura.app.setup --replay "<private folder>\commands.ndjson"
```

The first command (GES-102, `src/gestura/runtime/README.md`) replays the session through a saved
recognizer and writes a command log; the second plays the log's gestures in their recorded time
order when listening starts. The screen shows each gesture with its time in the session and the
recognizer's confidence, the progress of the replay, and "Replay again". Only the gestures are
taken from the log: the room's own mapping gives the command (so a swapped gesture is followed),
a gesture with no command in the mode sends nothing (FR-29), and nothing is sent while listening is
paused (FR-16). If the log was made in another mode, the screen says so; its commands are not
used. A log that cannot be read (another format or version, a replay that did not finish, an
unknown gesture, gestures out of time order) stops the application with the reason before the
window opens. **This is a replay, not the live service:** no key is sent to the computer. Without
`--replay` the simulate buttons work as before.

**A damaged rooms file** does not stop the application. A file that is not valid JSON or does
not hold a list of rooms is read as empty; a room without a name, or a second room with the same
name, is skipped; an unknown mode becomes Presentation, and a mode whose mapping has an unknown
gesture or one gesture on two commands goes back to its default mapping. In each of these cases
the original file is copied next to it as `rooms.json.broken-<UTC time>` and the Rooms screen
says what happened.

## Screens and the happy-path steps they serve

Each screen shows its steps at the bottom.

| Screen | What it shows | Happy-path steps | Requirements |
|---|---|---|---|
| Rooms | The saved rooms, each "Ready" with its mode and gesture set; "Set up new room" and "Open". | HP-M1, HP-E1 | FR-07, FR-10 |
| Set up new room | Where to place the two devices (on either side of the area where the user stands), whether each is connected, and the room name. Next saves the room. | HP-M1, HP-M2 | FR-08, FR-09 |
| Mode and gestures | Whether both devices are connected (UC3, which UC4 includes when a saved room is opened); Start is enabled only when they are. The mode (Presentation, Document, Media) and the gesture of each command, starting from the default mapping. A gesture already used by another command of the mode is refused, with a "Swap" button. Start begins listening. | HP-M3, HP-E1, HP-Z1, HP-Z2 | FR-11 to FR-14, UC3 |
| Listening (room name) | The "Listening" indicator, what the commands control (slide, recipe step or track), the last recognized gesture and its command, "Pause listening" / "Start listening". | HP-M3 to HP-M6, HP-E2 to HP-E5, HP-Z2 to HP-Z4 | FR-15 to FR-17, FR-29 |

Default mapping (SoW, Happy Paths): Presentation push = Next slide, slow wave = Previous slide;
Document push = Next step, slow wave = Previous step; Media push = Next track, slow wave =
Previous track, fast wave = Play / pause. A gesture without a command in the mode (fast wave in
Presentation and Document) sends nothing (FR-29); the mode screen says so.

**Swap.** In the Media mode all three gestures have a command, so with FR-14 alone no gesture
could be changed there (FR-13). A change to a used gesture is therefore offered as a swap: the
two commands exchange their gestures, and no gesture triggers two commands.

## What is simulated

| Part | In the prototype | Later |
|---|---|---|
| Device connection | "Prototype: connect" buttons (`SimulatedDevices`) | The host reader's receiver check (GES-69) |
| Recognizer | "Prototype: simulate" buttons for push, slow wave and fast wave, or the gestures of a recorded session replayed through a saved model (`--replay`, GES-106) | The real-time service (runtime/) with a trained model and live receivers |
| Controlled application | A text: slide number, recipe step or track (`SimulatedTarget`) | Key presses to the active application (pynput, FR-28) |

The rules (rooms, modes, mapping, pause, gesture without a command) are in `model.py`, which has
no Qt code; the real application keeps them and replaces only the simulated parts. The simulated
device connection and target are in `simulated.py` and are passed into the window
(`SetupWindow(rooms_path, devices=..., target=...)`), so the switch is made where the window is
created, not in the screens.
The later-stage steps (calibration, personal gestures: HP-M2a to HP-M2c, HP-E1a to HP-E1d,
HP-Z0a, HP-Z0b) are not part of this prototype.

## Files

- `model.py`: rooms and their JSON file (with the checks for a damaged file), modes, default
  mapping, mapping changes (FR-13, FR-14), listening (FR-15 to FR-17, FR-29).
- `simulated.py`: the simulated device connection and controlled application.
- `sources.py`: the replay of a command log (GES-106): `load_replay` and `ReplayPlayer`, without Qt.
- `window.py`: the four screens.
- `__main__.py`: `python -m gestura.app.setup`.
- Tests: `tests/app_setup/test_setup_model.py` (rules, without Qt) and
  `tests/app_setup/test_setup_window.py` (the three happy paths through the screens; Qt runs
  offscreen, skipped where PySide6 is not installed).
- Tests of the replay (GES-106): `tests/app_setup/test_setup_sources.py` (the log, the player and the
  room mapping, without Qt; one test writes a log with the real GES-102 replay of a synthetic
  session) and `tests/app_setup/test_setup_window_replay.py` (the Listening screen with a replay:
  gestures and commands, pause, another mode, leaving the screen, the simulation without a replay,
  and a log that cannot be replayed).
