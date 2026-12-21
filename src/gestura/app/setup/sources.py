"""Where the setup application gets its recognized gestures from (GES-106).

Two sources feed the Listening screen:

- the simulation of the GES-93 prototype: the "Prototype: simulate" buttons (no recognizer);
- the replay of a recorded session: the gestures of a command log written by
  `python -m gestura.runtime.replay` (GES-102), played in their recorded time order.

This module has no Qt code, so the replay can be tested without a screen. The window drives a
`ReplayPlayer` with a timer; every gesture it returns goes through `Listening.on_gesture`
(model.py), exactly like a simulated one. So the room's own mapping decides the command, a
gesture with no command in the mode sends nothing (FR-29), and nothing is sent while listening
is paused (FR-16). The command written in the log is not used: it belongs to the mode that the
replay was run with, not necessarily the room's mode or its swapped gestures.

This is still not the live service: the gestures come from a file, and no key is sent to the
computer. Trace: SoW D3, D9; F2.5; UC10, UC13; FR-15 to FR-17, FR-29.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from gestura.app.setup.model import GESTURES


class ReplayError(ValueError):
    """A command log that cannot be replayed in the setup application."""


@dataclass(frozen=True)
class ReplayGesture:
    t_s: float                    # seconds since the session's first packet (log key `t_s`)
    gesture: str                  # push, slow_wave or fast_wave
    confidence: Optional[float]   # recognizer probability, if the log has it


@dataclass(frozen=True)
class ReplayLog:
    path: str
    session_id: str
    mode: Optional[str]           # the mode the replay was run with (not used for the commands)
    threshold: Optional[float]
    gestures: tuple               # ReplayGesture, in time order
    duration_s: float             # time of the last event in the log


def load_replay(path) -> ReplayLog:
    """Read a command log (format gestura-command-log, version 1) for the Listening screen.

    The format checks are those of `gestura.runtime.replay.read_command_log`: other files,
    other versions and a replay that did not finish are refused. Here every gesture event must
    also have a gesture of the standard set and a time that is not before the previous one.
    Raises ReplayError with the reason.
    """
    try:
        from gestura.runtime.replay import read_command_log
    except ImportError as e:  # the replay module and its packages (numpy) come with GES-102
        raise ReplayError(f"the replay reader is not available ({e})") from e
    try:
        header, events, _summary = read_command_log(path)
    except (OSError, ValueError) as e:  # a bad JSON line is a ValueError too
        raise ReplayError(f"{path} cannot be replayed: {e}") from e

    gestures, last_t, end_s = [], 0.0, 0.0
    for line, event in enumerate(events, start=2):  # line 1 is the header
        t = event.get("t_s")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ReplayError(f"{path}, line {line}: the event has no valid time (t_s)")
        end_s = max(end_s, float(t))
        if event.get("kind") != "gesture":
            continue
        gesture = event.get("gesture")
        if gesture not in GESTURES:
            raise ReplayError(f"{path}, line {line}: unknown gesture {gesture!r}")
        if t < last_t:
            raise ReplayError(f"{path}, line {line}: the gestures are not in time order")
        confidence = event.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            confidence = None
        gestures.append(ReplayGesture(float(t), gesture, confidence))
        last_t = float(t)

    threshold = header.get("threshold")
    return ReplayLog(path=str(path), session_id=str(header.get("session_id") or "unknown session"),
                     mode=header.get("mode") if isinstance(header.get("mode"), str) else None,
                     threshold=threshold if isinstance(threshold, (int, float)) else None,
                     gestures=tuple(gestures), duration_s=end_s)


class ReplayPlayer:
    """Plays the gestures of a replay log in their recorded time order.

    `advance(t_s)` moves the replay clock forward to `t_s` seconds and returns the gestures
    that became due, each once. The window calls it from a timer with the time since the replay
    started; the tests call it directly.
    """

    def __init__(self, log: ReplayLog):
        self.log = log
        self.restart()

    def restart(self):
        self.position_s = 0.0
        self.played = 0

    def advance(self, to_s: float):
        self.position_s = min(max(self.position_s, float(to_s)), self.log.duration_s)
        due = []
        gestures = self.log.gestures
        while self.played < len(gestures) and gestures[self.played].t_s <= to_s:
            due.append(gestures[self.played])
            self.played += 1
        return due

    @property
    def finished(self) -> bool:
        return self.played >= len(self.log.gestures) and self.position_s >= self.log.duration_s

    def status(self) -> str:
        n = len(self.log.gestures)
        if self.finished:
            return f"Replay of {self.log.session_id} finished: {n} gestures in {self.log.duration_s:.0f} s"
        return (f"Replay of {self.log.session_id}: {self.position_s:.0f} s of "
                f"{self.log.duration_s:.0f} s, gesture {self.played} of {n}")
