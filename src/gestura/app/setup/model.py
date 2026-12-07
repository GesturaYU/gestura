"""Rooms, modes, gesture mappings and listening of the setup application (GES-93 prototype).

This module has no Qt code, so the rules of the happy paths can be tested without a screen and
reused by the real application later. Trace: SoW F2.2 to F2.5, UC1 to UC9, FR-07 to FR-17.

What the prototype simulates: the receiver connection (`SimulatedDevices`), the recognizer
(the window's "Simulate gesture" buttons) and the controlled application (`SimulatedTarget`).
The real-time service (runtime/) replaces them later; the rules below stay the same.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

GESTURES = ("push", "slow_wave", "fast_wave")  # the standard gesture set (SoW, Happy Paths)
GESTURE_NAMES = {"push": "Push", "slow_wave": "Slow wave", "fast_wave": "Fast wave"}
GESTURE_SET = "Standard"

MODES = ("Presentation", "Document", "Media")
COMMANDS = {
    "Presentation": ("Next slide", "Previous slide"),
    "Document": ("Next step", "Previous step"),
    "Media": ("Next track", "Previous track", "Play / pause"),
}
# Default gesture-to-command mapping of the SoW (Happy Paths section): command -> gesture.
DEFAULT_MAPPING = {
    "Presentation": {"Next slide": "push", "Previous slide": "slow_wave"},
    "Document": {"Next step": "push", "Previous step": "slow_wave"},
    "Media": {"Next track": "push", "Previous track": "slow_wave", "Play / pause": "fast_wave"},
}

RECEIVER_IDS = ("rx1", "rx2")  # the two devices, one on each side of the area (FR-08)


class MappingError(ValueError):
    """A mapping change that the rules do not allow (FR-13, FR-14)."""


@dataclass
class Room:
    name: str
    mode: str = "Presentation"
    gesture_set: str = GESTURE_SET
    mappings: dict = field(default_factory=lambda: {m: dict(DEFAULT_MAPPING[m]) for m in MODES})
    created_utc: str = ""

    def mapping(self, mode: Optional[str] = None) -> dict:
        """Command -> gesture of a mode (default: the room's mode), starting from the default (FR-12)."""
        return dict(self.mappings[mode or self.mode])

    def set_mode(self, mode: str):  # FR-11
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode

    def assign(self, command: str, gesture: str, mode: Optional[str] = None, swap: bool = False):
        """Give `command` another gesture of the standard set (FR-13).

        A gesture that already triggers another command of the same mode is refused (FR-14).
        With `swap=True` the two commands exchange their gestures instead, so no gesture
        triggers two commands. In the Media mode all three gestures are used, so a change there
        is always a swap.
        """
        mode = mode or self.mode
        if command not in COMMANDS[mode]:
            raise MappingError(f"{command!r} is not a command of the {mode} mode")
        if gesture not in GESTURES:
            raise MappingError(f"{gesture!r} is not a gesture of the standard set")
        mapping = self.mappings[mode]
        other = self.conflict(command, gesture, mode)
        if other is not None:
            if not swap:
                raise MappingError(f"{GESTURE_NAMES[gesture]} already triggers {other}. "
                                   "One gesture cannot trigger two commands.")
            mapping[other] = mapping[command]
        mapping[command] = gesture

    def conflict(self, command: str, gesture: str, mode: Optional[str] = None) -> Optional[str]:
        """The other command of the mode that `gesture` already triggers, if any."""
        for other, g in self.mappings[mode or self.mode].items():
            if other != command and g == gesture:
                return other
        return None

    def command_for(self, gesture: str) -> Optional[str]:
        """The command a gesture triggers in the room's mode, or None if it has none (FR-29)."""
        for command, g in self.mappings[self.mode].items():
            if g == gesture:
                return command
        return None

    def to_dict(self):
        return {"name": self.name, "mode": self.mode, "gesture_set": self.gesture_set,
                "mappings": self.mappings, "created_utc": self.created_utc}

    @classmethod
    def from_dict(cls, d):
        mappings = {m: dict(DEFAULT_MAPPING[m]) for m in MODES}
        for m, mapping in (d.get("mappings") or {}).items():
            if m in mappings:
                mappings[m].update({c: g for c, g in mapping.items() if c in COMMANDS[m]})
        return cls(d["name"], d.get("mode", "Presentation"), d.get("gesture_set", GESTURE_SET),
                   mappings, d.get("created_utc", ""))


class RoomStore:
    """The saved rooms, kept in one JSON file on the user's computer (FR-07, FR-09)."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self.rooms = []
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.rooms = [Room.from_dict(d) for d in json.load(f).get("rooms", [])]

    def names(self):
        return [r.name for r in self.rooms]

    def get(self, name):
        return next(r for r in self.rooms if r.name == name)

    def add(self, name, now=None):
        """Save a new room and add it to the list (FR-09)."""
        name = name.strip()
        if not name:
            raise ValueError("Give the room a name.")
        if name.casefold() in (n.casefold() for n in self.names()):
            raise ValueError(f"A room named {name!r} already exists.")
        now = now or datetime.now(timezone.utc)
        room = Room(name, created_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"))
        self.rooms.append(room)
        self.save()
        return room

    def save(self):
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"rooms": [r.to_dict() for r in self.rooms]}, f, indent=1)
        os.replace(tmp, self.path)


class SimulatedDevices:
    """Receiver connection for the prototype: each device connects when the user clicks it."""

    def __init__(self, connected=()):
        self.connected = {rid: rid in connected for rid in RECEIVER_IDS}

    def connect(self, rid):
        self.connected[rid] = True

    def all_connected(self):
        return all(self.connected.values())


class SimulatedTarget:
    """What the commands control in the prototype: slides, recipe steps or music (HP end states)."""

    def __init__(self):
        self.slide, self.slides = 1, 12
        self.step, self.steps = 4, 9
        self.recipe = ("Croissant recipe", ["Mix the dough", "Rest the dough", "Roll out the dough",
                                            "Fold in the butter", "Fold again", "Chill",
                                            "Cut the triangles", "Proof", "Bake"])
        self.track, self.tracks, self.playing = 1, 8, True

    def apply(self, command):
        if command == "Next slide":
            self.slide = min(self.slide + 1, self.slides)
        elif command == "Previous slide":
            self.slide = max(self.slide - 1, 1)
        elif command == "Next step":
            self.step = min(self.step + 1, self.steps)
        elif command == "Previous step":
            self.step = max(self.step - 1, 1)
        elif command == "Next track":
            self.track = self.track % self.tracks + 1
        elif command == "Previous track":
            self.track = (self.track - 2) % self.tracks + 1
        elif command == "Play / pause":
            self.playing = not self.playing

    def describe(self, mode):
        if mode == "Presentation":
            return f"Slide {self.slide} of {self.slides}"
        if mode == "Document":
            title, steps = self.recipe
            return f"{title}, step {self.step} of {self.steps}: {steps[self.step - 1]}"
        return f"Track {self.track} of {self.tracks}, {'playing' if self.playing else 'paused'}"


@dataclass
class Recognition:
    gesture: str
    command: Optional[str]   # None: the gesture has no command in this mode, nothing is sent
    sent: bool

    def text(self):
        name = GESTURE_NAMES[self.gesture]
        if self.command is None:
            return f"{name} recognized: no command in this mode, nothing sent"
        return f"{name} recognized: {self.command}"


class Listening:
    """Start and pause listening, and turn recognized gestures into commands (FR-15 to FR-17).

    `send` is called with each command; in the prototype it drives the SimulatedTarget, in the
    real application the real-time service sends the key press.
    """

    def __init__(self, room: Room, send):
        self.room = room
        self.send = send
        self.active = False
        self.last: Optional[Recognition] = None

    def start(self):   # FR-15
        self.active = True

    def pause(self):   # FR-16: no command is sent until listening is started again
        self.active = False

    def on_gesture(self, gesture) -> Optional[Recognition]:
        """A gesture from the recognizer. While paused it is ignored and nothing is shown."""
        if not self.active:
            return None
        command = self.room.command_for(gesture)
        if command is not None:
            self.send(command)
        self.last = Recognition(gesture, command, command is not None)  # FR-17
        return self.last
