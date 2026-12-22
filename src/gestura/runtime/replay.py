r"""Replay a recorded session through a saved recognizer and turn its gestures into commands (GES-102).

    python -m gestura.runtime.replay <session folder> --model <saved run folder>
        --out "<private folder>\commands.ndjson" [--mode presentation|document|media]
        [--threshold 0.8] [--step 0.5] [--hold-off 3.0]

This is a replay of a recorded session, not the live service: the packets come from the session's
files, not from the receivers, and no key is sent to the computer. The commands are only written
to a time-stamped command log, so that the step from recognition to commands can be built and
checked before the real-time service exists. Trace: SoW D5 (first step), F4.1, F4.2, UC10 to
UC12, FR-26 to FR-29.

1. The session is read with the shared window step (processing/windows.py). A window of the
   length the recognizer was trained on slides over the packets in time order (host monotonic
   clock), `step_s` apart, from the first time every receiver has a packet to the last one.
   Windows that cannot be trusted (gain warm-up, missing ids, ...) are left out and counted.
2. The saved recognizer (GES-89: `cnn` or `mantis`, models/*.py `save`/`load`) gives the class
   probabilities of each window. A gesture is reported only when its probability is at least the
   confidence threshold. `no_gesture` is never reported.
3. After a reported gesture, no other gesture is reported for `hold_off_s` (default: the window
   length), so that one movement seen by several overlapping windows gives one command.
4. Each gesture is turned into the command of the chosen mode with the default mapping of the SoW
   (app/setup/model.py, the same mapping the setup application starts from). A gesture with no
   command in the mode sends nothing (UC12): it is logged with `"command": null`.
5. The end of every cued trial is logged too, with its cue, so that the commands can be compared
   with the cues.

The confidence threshold is a fixed value set before the run (default DEFAULT_THRESHOLD) and
written in the log. It is not chosen on the replayed session; choosing it on validation data
(FR-27) is later work. The command log format is described in README.md ("Command log").
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from gestura.app.setup.model import DEFAULT_MAPPING, GESTURES, MODES
from gestura.models.threshold import CLASS_LABELS  # column order of predict_proba; no torch needed
from gestura.processing.windows import SUBCARRIERS, WindowConfig, load_session, session_dirs, window_at

LOG_FORMAT = "gestura-command-log"
LOG_VERSION = 1
NO_GESTURE = "no_gesture"
SAVED_MODELS = ("cnn", "mantis")  # the recognizers with a saved form (GES-89, GES-92)
DEFAULT_MODE = "Presentation"
DEFAULT_THRESHOLD = 0.8  # fixed before any replay; not chosen on a replayed session (FR-27 is later work)
DEFAULT_STEP_S = 0.5
BATCH = 256  # windows per predict_proba call
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


# -- settings -------------------------------------------------------------------------------
def check_threshold(threshold):
    """The confidence threshold as a float in (0, 1]."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) \
            or not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError(f"the confidence threshold must be a number above 0 and at most 1, "
                         f"got {threshold!r}")
    return float(threshold)


def _positive_seconds(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of seconds, got {value!r}")
    return float(value)


def gesture_commands(mode):
    """Gesture -> command of a mode with the SoW default mapping; None where the gesture has none."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; the modes are {', '.join(MODES)}")
    by_gesture = {g: c for c, g in DEFAULT_MAPPING[mode].items()}
    return {g: by_gesture.get(g) for g in GESTURES}


# -- the saved recognizer -------------------------------------------------------------------
def load_recognizer(path):
    """A recognizer saved with save() (cnn or mantis) and its run record.

    torch is imported only here, so the rest of the replay and its tests run without it.
    """
    path = Path(path)
    record_path = path / "run.json"
    if not record_path.is_file():
        raise FileNotFoundError(f"no saved run in {path}: run.json is missing")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{record_path} is not valid JSON: {error}") from None
    name = record.get("model") if isinstance(record, dict) else None
    if name not in SAVED_MODELS:
        raise ValueError(f"{record_path}: the replay needs a saved run of {' or '.join(SAVED_MODELS)}, "
                         f"got model {name!r} (the threshold rule has no saved form)")
    try:
        if name == "cnn":
            from gestura.models.cnn import CnnRecognizer as cls
        else:
            from gestura.models.mantis import MantisRecognizer as cls
    except ModuleNotFoundError as error:
        raise RuntimeError(f"loading a saved {name} run needs {error.name} "
                           "(pip install -r requirements-models.txt)") from None
    return cls.load(path), record


def window_config_for(recognizer):
    """The window settings the recognizer was trained with.

    The saved models were trained on WindowConfig defaults without the Normalizer (models/fixed.py):
    50 Hz, relative amplitude, no per-packet gain. The rate and the window length come from the
    model itself, so a model trained on other windows is not given the wrong size.
    """
    rate, steps = recognizer.rate_hz, recognizer.n_time_samples_
    if recognizer.n_subcarriers_ != len(SUBCARRIERS):
        raise ValueError(f"the model was trained on {recognizer.n_subcarriers_} subcarriers, "
                         f"the windows have {len(SUBCARRIERS)}")
    cfg = WindowConfig(rate_hz=float(rate), length_s=steps / rate, step_s=None)
    if cfg.n_steps != steps:
        raise ValueError(f"a window of {steps} samples at {rate} Hz cannot be made")
    return cfg


# -- the replay -----------------------------------------------------------------------------
def decide(probabilities, threshold):
    """(gesture, confidence) of one window, gesture None when nothing is reported."""
    top = int(np.argmax(probabilities))
    label, confidence = CLASS_LABELS[top], float(probabilities[top])
    if label == NO_GESTURE or confidence < threshold:
        return None, confidence
    return label, confidence


def _time_span(session):
    """(first, last) host time at which every receiver has a packet; first packet of the session."""
    streams = list(session.receivers.values())
    if not streams or any(len(s.host_ns) == 0 for s in streams):
        raise ValueError(f"session {session.session_id}: a receiver has no packets")
    first = max(int(s.host_ns[0]) for s in streams)
    last = min(int(s.host_ns[-1]) for s in streams)
    return first, last, min(int(s.host_ns[0]) for s in streams)


def _trial_ends(session):
    ends = []
    for t in session.trials:
        ends.append({"kind": "trial_end", "host_monotonic_ns": int(t["cue_end_monotonic_ns"]),
                     "trial_id": int(t["trial_id"]), "cue": t["class_label"],
                     "failed": t["failed"].strip().lower() == "true",
                     "cue_start_monotonic_ns": int(t["cue_start_monotonic_ns"])})
    return ends


def replay(session, recognizer, *, mode=DEFAULT_MODE, threshold=DEFAULT_THRESHOLD,
           step_s=DEFAULT_STEP_S, hold_off_s=None, cfg=None):
    """Replay one loaded session; return (events in time order, summary, settings used).

    `recognizer` needs predict_proba(X) -> (windows, 4) in CLASS_LABELS order and the attributes
    of a saved model (rate_hz, n_receivers_, n_time_samples_, n_subcarriers_). Every event has
    "kind" ("gesture" or "trial_end"), "host_monotonic_ns" and "t_s" (seconds since the session's
    first packet).
    """
    commands = gesture_commands(mode)
    threshold = check_threshold(threshold)
    step_s = _positive_seconds("the window step", step_s)
    cfg = cfg or window_config_for(recognizer)
    hold_off_s = cfg.window_s if hold_off_s is None else _positive_seconds("the hold-off", hold_off_s)
    if recognizer.n_receivers_ != len(session.receivers):
        raise ValueError(f"the model was trained on {recognizer.n_receivers_} receiver(s), session "
                         f"{session.session_id} has {len(session.receivers)}")

    first, last, origin = _time_span(session)
    length, step = int(round(cfg.window_s * 1e9)), int(round(step_s * 1e9))
    starts = range(first, last + 2 - length, step)  # every window ends by the last packet
    xs, used, skipped = [], [], Counter()
    for a in starts:
        x, reason = window_at(session, a, a + length, cfg)
        if reason:
            skipped[reason] += 1
            continue
        xs.append(x)
        used.append(a)
    probabilities = np.zeros((0, len(CLASS_LABELS)))
    if xs:
        X = np.stack(xs).astype(np.float32)
        probabilities = np.concatenate([np.asarray(recognizer.predict_proba(X[i:i + BATCH]))
                                        for i in range(0, len(X), BATCH)])
        if not np.isfinite(probabilities).all():  # NaN compares false and would pass the threshold
            raise ValueError("the recognizer gave probabilities that are not finite numbers")
        if probabilities.shape != (len(X), len(CLASS_LABELS)):
            raise ValueError(f"the recognizer gave probabilities of shape {probabilities.shape}, "
                             f"expected ({len(X)}, {len(CLASS_LABELS)})")

    gestures, held, blocked_until = [], 0, None
    for a, p in zip(used, probabilities):
        end = a + length  # the gesture is known when its window is complete
        gesture, confidence = decide(p, threshold)
        if gesture is None:
            continue
        if blocked_until is not None and end < blocked_until:
            held += 1
            continue
        blocked_until = end + int(round(hold_off_s * 1e9))
        gestures.append({"kind": "gesture", "host_monotonic_ns": end,
                         "window_start_monotonic_ns": a, "gesture": gesture,
                         "confidence": round(confidence, 4), "command": commands[gesture]})

    trial_ends = _trial_ends(session)
    events = sorted(gestures + trial_ends,
                    key=lambda e: (e["host_monotonic_ns"], e["kind"] == "trial_end"))
    for e in events:
        e["t_s"] = round((e["host_monotonic_ns"] - origin) / 1e9, 3)
    summary = {"windows": len(starts), "windows_used": len(used),
               "windows_skipped": dict(sorted(skipped.items())),
               "gestures": len(gestures),
               "commands": sum(1 for g in gestures if g["command"] is not None),
               "gestures_without_command": sum(1 for g in gestures if g["command"] is None),
               "held_by_hold_off": held, "trials": len(trial_ends)}
    settings = {"mode": mode, "mapping": commands, "threshold": threshold,
                "window": {"rate_hz": cfg.rate_hz, "length_s": cfg.window_s, "step_s": step_s,
                           "per_packet_gain": cfg.per_packet_gain, "relative": cfg.relative},
                "hold_off_s": hold_off_s}
    return events, summary, settings


# -- the command log ------------------------------------------------------------------------
def command_log(session, record, events, summary, settings):
    """The lines of the command log: a header, the events in time order and a summary."""
    model = {k: record.get(k) for k in ("model", "dataset_version", "seed", "code_commit", "created_utc")}
    header = {"kind": "replay_started", "format": LOG_FORMAT, "version": LOG_VERSION,
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "replay": True, "keys_sent": False,
              "session_id": session.session_id, "receivers": list(session.receivers),
              "model": model, **settings,
              "threshold_note": "fixed before the run, not chosen on this session"}
    return [header, *events, {"kind": "replay_finished", **summary}]


def write_command_log(path, lines):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(json.dumps(line, allow_nan=False) + "\n")


def read_command_log(path):
    """(header, events, summary) of a command log written by this module (for GES-106 and checks)."""
    lines = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}, line {line_no}: not valid JSON ({err})") from err
            if not isinstance(entry, dict):
                raise ValueError(f"{path}, line {line_no}: not a JSON object")
            lines.append(entry)
    if not lines or lines[0].get("kind") != "replay_started" or lines[0].get("format") != LOG_FORMAT:
        raise ValueError(f"{path} is not a {LOG_FORMAT} file")
    if lines[0].get("version") != LOG_VERSION:
        raise ValueError(f"{path} is a {LOG_FORMAT} of version {lines[0].get('version')!r}, "
                         f"this code reads version {LOG_VERSION}")
    if len(lines) < 2 or lines[-1].get("kind") != "replay_finished":
        raise ValueError(f"{path} has no replay_finished line (the replay did not finish)")
    return lines[0], lines[1:-1], lines[-1]


# -- command line ---------------------------------------------------------------------------
def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives on Windows
        return False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="folder of one recorded session")
    p.add_argument("--model", required=True, help="folder of a saved cnn or mantis run (run.json, model.pt)")
    p.add_argument("--out", required=True,
                   help="new command log file (.ndjson) outside the repository")
    p.add_argument("--mode", default=DEFAULT_MODE.lower(), choices=[m.lower() for m in MODES],
                   help=f"mode whose commands are used (default {DEFAULT_MODE.lower()})")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help=f"confidence threshold, fixed before the run (default {DEFAULT_THRESHOLD})")
    p.add_argument("--step", type=float, default=DEFAULT_STEP_S,
                   help=f"seconds between window starts (default {DEFAULT_STEP_S})")
    p.add_argument("--hold-off", type=float, default=None,
                   help="seconds after a gesture in which no other gesture is reported "
                        "(default: the window length)")
    args = p.parse_args(argv)
    mode = next(m for m in MODES if m.lower() == args.mode)
    if _inside(args.out, REPO_ROOT):
        p.error("--out must be outside the repository: the command log comes from a recorded session")
    if os.path.exists(args.out):
        p.error(f"--out {args.out} already exists; give a new file")
    if not os.path.isdir(os.path.dirname(os.path.abspath(args.out))):  # before the long replay
        p.error(f"the folder of --out {args.out} does not exist")
    try:
        check_threshold(args.threshold)
        dirs = session_dirs(args.session) if os.path.isdir(args.session) else []
        if len(dirs) != 1 or os.path.realpath(dirs[0]) != os.path.realpath(args.session):
            raise ValueError(f"{args.session} is not the folder of one session (no session.json)")
        recognizer, record = load_recognizer(args.model)
        session = load_session(args.session)
        events, summary, settings = replay(session, recognizer, mode=mode, threshold=args.threshold,
                                           step_s=args.step, hold_off_s=args.hold_off)
        write_command_log(args.out, command_log(session, record, events, summary, settings))
    except (ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Replay of {session.session_id} with the saved {record['model']} run, mode {mode}, "
          f"threshold {settings['threshold']} (not sent to the computer).")
    print(f"  windows: {summary['windows_used']} used, "
          f"{summary['windows'] - summary['windows_used']} left out {summary['windows_skipped'] or ''}")
    print(f"  gestures: {summary['gestures']}, commands: {summary['commands']}, "
          f"without a command in {mode}: {summary['gestures_without_command']}, "
          f"held by the hold-off: {summary['held_by_hold_off']}")
    print(f"  trials: {summary['trials']}")
    print(f"Command log: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
