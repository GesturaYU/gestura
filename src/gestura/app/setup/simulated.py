"""The simulated parts of the setup application prototype (GES-93).

The window gets a device connection and a controlled application from outside
(`SetupWindow(rooms_path, devices=..., target=...)`), so the real receiver check and the real-time
service can later replace these two classes without changes to the screens. They only need the
same methods:

    devices: connected (receiver id -> bool), connect(rid), all_connected()
    target:  apply(command), describe(mode)
"""
from __future__ import annotations

from gestura.app.setup.model import RECEIVER_IDS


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
