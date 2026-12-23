"""The screens of the setup application prototype (GES-93), in PySide6.

Four screens in one window, each linked to the happy-path steps it serves (shown at the bottom
of the screen and in README.md):

    Rooms         FR-07, FR-10              HP-M1, HP-E1
    Placement     FR-08, FR-09              HP-M1, HP-M2
    Mode          FR-11 to FR-14 (and UC3)  HP-M3, HP-E1, HP-Z1, HP-Z2
    Listening     FR-15 to FR-17, FR-29     HP-M3 to HP-M6, HP-E2 to HP-E5, HP-Z2 to HP-Z4

The rules are in model.py; this module only shows them. The device connection and the controlled
application are passed in (simulated.py in the prototype), so the real ones can replace them.
The recognized gestures come from the "Prototype: simulate" buttons or, with a replay log
(GES-106, sources.py), from a recorded session replayed in time order.
"""
from __future__ import annotations

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPalette, QPen
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QPushButton,
                               QRadioButton, QStackedWidget, QVBoxLayout, QWidget)

from gestura.app.setup.model import (COMMANDS, GESTURE_NAMES, GESTURES, MODES, RECEIVER_IDS, Listening,
                                     MappingError, RoomStore)
from gestura.app.setup.simulated import SimulatedDevices, SimulatedTarget
from gestura.app.setup.sources import ReplayPlayer

TITLE_FONT = QFont()
TITLE_FONT.setPointSize(16)
TITLE_FONT.setBold(True)


def _title(text):
    label = QLabel(text)
    label.setFont(TITLE_FONT)
    return label


def _steps(text):
    """The happy-path steps and requirements a screen serves (GES-93 acceptance criterion)."""
    label = QLabel(text)
    label.setObjectName("steps")
    label.setStyleSheet("color: gray;")
    return label


class Screen(QWidget):
    def __init__(self, title, steps):
        super().__init__()
        self.layout_ = QVBoxLayout(self)
        self.title = _title(title)
        self.layout_.addWidget(self.title)
        self.body = QVBoxLayout()
        self.layout_.addLayout(self.body, 1)
        self.steps_label = _steps(steps)
        self.layout_.addWidget(self.steps_label)


class RoomsScreen(Screen):
    """FR-07: the saved rooms and "Set up new room". FR-10: a saved room shows as ready."""

    def __init__(self, app):
        super().__init__("Rooms", "Happy-path steps: HP-M1, HP-E1  |  FR-07, FR-10")
        self.app = app
        self.list = QListWidget()
        self.empty = QLabel("No rooms yet. Set up the room you are in.")
        self.warning = QLabel(app.store.problem)  # a rooms file that could not be read in full
        self.warning.setStyleSheet("color: #b00020;")
        self.warning.setWordWrap(True)
        self.warning.setVisible(bool(app.store.problem))
        self.new_button = QPushButton("Set up new room")
        self.open_button = QPushButton("Open")
        self.open_button.setEnabled(False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.new_button)
        buttons.addStretch(1)
        buttons.addWidget(self.open_button)
        self.body.addWidget(self.warning)
        self.body.addWidget(self.empty)
        self.body.addWidget(self.list, 1)
        self.body.addLayout(buttons)
        self.new_button.clicked.connect(app.show_placement)
        self.open_button.clicked.connect(self._open)
        self.list.itemSelectionChanged.connect(
            lambda: self.open_button.setEnabled(bool(self.list.selectedItems())))
        self.list.itemDoubleClicked.connect(lambda _: self._open())

    def refresh(self):
        self.list.clear()
        for room in self.app.store.rooms:
            item = QListWidgetItem(f"{room.name}    Ready: {room.mode} mode, {room.gesture_set} gestures")
            item.setData(Qt.UserRole, room.name)
            self.list.addItem(item)
        self.empty.setVisible(not self.app.store.rooms)
        self.open_button.setEnabled(False)

    def _open(self):
        items = self.list.selectedItems()
        if items:
            self.app.show_mode(self.app.store.get(items[0].data(Qt.UserRole)))


class PlacementDrawing(QWidget):
    """FR-08: the two devices on either side of the area where the user will stand."""

    def __init__(self, devices):
        super().__init__()
        self.devices = devices
        self.setMinimumSize(420, 200)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        text = self.palette().color(QPalette.WindowText)  # readable in light and dark themes
        area = QRectF(w * 0.3, h * 0.15, w * 0.4, h * 0.7)
        p.setPen(QPen(QColor("gray"), 1, Qt.DashLine))
        p.drawRect(area)
        p.drawText(area, Qt.AlignCenter, "You stand here\n(hand moves through\nthe line between\nthe devices)")
        p.setPen(QPen(QColor("gray"), 1, Qt.DotLine))
        p.drawLine(QPointF(w * 0.15, h / 2), QPointF(w * 0.85, h / 2))
        for rid, x in zip(RECEIVER_IDS, (w * 0.15, w * 0.85)):
            on = self.devices.connected[rid]
            p.setPen(QPen(text, 1))
            p.setBrush(QColor("#3a9d5d") if on else QColor("#bbbbbb"))
            p.drawEllipse(QPointF(x, h / 2), 14, 14)
            p.drawText(QRectF(x - 60, h / 2 + 18, 120, 36), Qt.AlignHCenter,
                       f"Device {rid[-1]}\n{'connected' if on else 'not connected'}")
        p.end()


class PlacementScreen(Screen):
    """HP-M1, HP-M2: placement, both devices connected, then the room is saved (FR-09)."""

    def __init__(self, app):
        super().__init__("Set up new room", "Happy-path steps: HP-M1, HP-M2  |  FR-08, FR-09")
        self.app = app
        self.devices = app.devices
        self.body.addWidget(QLabel("Place the two devices on either side of the area where you "
                                   "will stand, at about table height, facing each other."))
        self.drawing = PlacementDrawing(self.devices)
        self.body.addWidget(self.drawing, 1)
        connect_row = QHBoxLayout()
        connect_row.addWidget(QLabel("Prototype: connect"))
        self.connect_buttons = {}
        for rid in RECEIVER_IDS:
            b = QPushButton(f"Device {rid[-1]}")
            b.clicked.connect(lambda _=False, r=rid: self._connect(r))
            self.connect_buttons[rid] = b
            connect_row.addWidget(b)
        connect_row.addStretch(1)
        self.body.addLayout(connect_row)
        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("for example Classroom B204")
        form.addRow("Room name", self.name)
        self.body.addLayout(form)
        self.error = QLabel("")
        self.error.setStyleSheet("color: #b00020;")
        self.body.addWidget(self.error)
        buttons = QHBoxLayout()
        self.back = QPushButton("Back")
        self.next = QPushButton("Next")
        buttons.addWidget(self.back)
        buttons.addStretch(1)
        buttons.addWidget(self.next)
        self.body.addLayout(buttons)
        self.back.clicked.connect(app.show_rooms)
        self.next.clicked.connect(self._save)
        self.name.textChanged.connect(self._update)

    def reset(self):
        self.name.clear()
        self.error.clear()
        self._update()

    def _connect(self, rid):
        self.devices.connect(rid)
        self._update()

    def _update(self):
        for rid, b in self.connect_buttons.items():
            b.setEnabled(not self.devices.connected[rid])
        self.next.setEnabled(self.devices.all_connected() and bool(self.name.text().strip()))
        self.drawing.update()

    def _save(self):
        try:
            room = self.app.store.add(self.name.text())
        except ValueError as e:
            self.error.setText(str(e))
            return
        self.app.show_mode(room)


class ModeScreen(Screen):
    """FR-11: choose the mode. FR-12 to FR-14: see and change the mapping of the mode.

    UC3 (included in UC4, opening a saved room): the connection of both devices is shown here
    too, and listening starts only when both are connected.
    """

    def __init__(self, app):
        super().__init__("Mode and gestures",
                         "Happy-path steps: HP-M3, HP-E1, HP-Z1, HP-Z2  |  FR-11 to FR-14, UC3")
        self.app = app
        self.room = None
        self.room_label = QLabel("")
        self.body.addWidget(self.room_label)
        devices_row = QHBoxLayout()  # UC3
        self.devices_label = QLabel("")
        devices_row.addWidget(self.devices_label)
        self.connect_buttons = {}
        for rid in RECEIVER_IDS:
            b = QPushButton(f"Prototype: connect Device {rid[-1]}")
            b.clicked.connect(lambda _=False, r=rid: self._connect(r))
            self.connect_buttons[rid] = b
            devices_row.addWidget(b)
        devices_row.addStretch(1)
        self.body.addLayout(devices_row)
        mode_row = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.mode_buttons = {}
        for mode in MODES:
            b = QRadioButton(mode)
            self.mode_group.addButton(b)
            self.mode_buttons[mode] = b
            mode_row.addWidget(b)
            b.toggled.connect(lambda on, m=mode: on and self._set_mode(m))
        mode_row.addStretch(1)
        self.body.addLayout(mode_row)
        self.mapping_box = QFormLayout()
        self.body.addLayout(self.mapping_box)
        self.combos = {}
        self.unused = QLabel("")
        self.unused.setStyleSheet("color: gray;")
        self.body.addWidget(self.unused)
        self.error = QLabel("")
        self.error.setStyleSheet("color: #b00020;")
        self.error.setWordWrap(True)
        error_row = QHBoxLayout()
        error_row.addWidget(self.error, 1)
        self.swap = QPushButton("")
        self.swap.hide()
        self.swap.clicked.connect(self._swap)
        error_row.addWidget(self.swap)
        self.body.addLayout(error_row)
        self.pending = None
        self.body.addStretch(1)
        buttons = QHBoxLayout()
        self.back = QPushButton("Rooms")
        self.start = QPushButton("Start")
        buttons.addWidget(self.back)
        buttons.addStretch(1)
        buttons.addWidget(self.start)
        self.body.addLayout(buttons)
        self.back.clicked.connect(app.show_rooms)
        self.start.clicked.connect(lambda: app.show_listening(self.room))

    def load(self, room):
        self.room = room
        self.room_label.setText(f"{room.name}: ready, {room.mode} mode, {room.gesture_set} gestures")
        self.mode_buttons[room.mode].setChecked(True)
        self._show_mapping()
        self._show_devices()

    def _connect(self, rid):
        self.app.devices.connect(rid)
        self._show_devices()

    def _show_devices(self):
        devices = self.app.devices
        states = [f"Device {rid[-1]} {'connected' if devices.connected[rid] else 'not connected'}"
                  for rid in RECEIVER_IDS]
        ready = devices.all_connected()
        self.devices_label.setText(", ".join(states) + ("" if ready else ". Connect both to start."))
        self.devices_label.setStyleSheet("" if ready else "color: #b00020;")
        for rid, b in self.connect_buttons.items():
            b.setVisible(not devices.connected[rid])
        self.start.setEnabled(ready)

    def _set_mode(self, mode):
        if self.room is None or self.room.mode == mode and self.combos:
            return
        self.room.set_mode(mode)
        self.app.store.save()
        self.room_label.setText(f"{self.room.name}: ready, {mode} mode, {self.room.gesture_set} gestures")
        self._show_mapping()

    def _show_mapping(self):
        while self.mapping_box.rowCount():
            self.mapping_box.removeRow(0)
        self.combos = {}
        self._clear_error()
        mapping = self.room.mapping()
        for command in COMMANDS[self.room.mode]:
            combo = QComboBox()
            for g in GESTURES:
                combo.addItem(GESTURE_NAMES[g], g)
            combo.setCurrentIndex(GESTURES.index(mapping[command]))
            combo.currentIndexChanged.connect(lambda _=0, c=command: self._assign(c))
            self.combos[command] = combo
            self.mapping_box.addRow(command, combo)
        self._show_unused()

    def _show_unused(self):
        used = set(self.room.mapping().values())
        free = [GESTURE_NAMES[g] for g in GESTURES if g not in used]
        self.unused.setText(f"No command: {', '.join(free)} (nothing is sent)" if free else "")

    def _assign(self, command):
        combo = self.combos[command]
        gesture = combo.currentData()
        try:
            self.room.assign(command, gesture)
        except MappingError as e:  # FR-14: put the previous gesture back, say why, offer a swap
            other = self.room.conflict(command, gesture)
            old = self.room.mapping()[command]
            combo.blockSignals(True)
            combo.setCurrentIndex(GESTURES.index(old))
            combo.blockSignals(False)
            self.error.setText(str(e))
            if other is not None:  # the list went back to the old gesture: say what Swap does
                self.error.setText(f"{GESTURE_NAMES[gesture]} already triggers {other}, so nothing "
                                   "changed. Press Swap to exchange their gestures.")
                self.pending = (command, gesture)
                self.swap.setText(f"Swap: {other} gets {GESTURE_NAMES[old]}")
                self.swap.show()
            return
        self._clear_error()
        self.app.store.save()
        self._show_unused()

    def _swap(self):
        command, gesture = self.pending
        self.room.assign(command, gesture, swap=True)
        self.app.store.save()
        self._show_mapping()

    def _clear_error(self):
        self.error.clear()
        self.swap.hide()
        self.pending = None


class ListeningScreen(Screen):
    """FR-15: "Listening" indicator. FR-16: pause. FR-17: the gesture and its command."""

    def __init__(self, app):
        super().__init__("Listening", "Happy-path steps: HP-M3 to HP-M6, HP-E2 to HP-E5, "
                                      "HP-Z2 to HP-Z4  |  FR-15 to FR-17, FR-29")
        self.app = app
        self.listening = None
        self.target = app.target
        self.indicator = QLabel("")
        self.indicator.setFont(TITLE_FONT)
        self.body.addWidget(self.indicator)
        self.content = QLabel("")
        self.content.setStyleSheet("font-size: 20px; padding: 16px; border: 1px solid gray;")
        self.content.setAlignment(Qt.AlignCenter)
        self.body.addWidget(self.content, 1)
        self.recognized = QLabel("Waiting for a gesture ...")
        self.body.addWidget(self.recognized)
        self.mapping = QLabel("")
        self.mapping.setStyleSheet("color: gray;")
        self.body.addWidget(self.mapping)
        sim_row = QHBoxLayout()
        self.sim_label = QLabel("Prototype: simulate")
        sim_row.addWidget(self.sim_label)
        self.gesture_buttons = {}
        for g in GESTURES:
            b = QPushButton(GESTURE_NAMES[g])
            b.clicked.connect(lambda _=False, gesture=g: self.on_gesture(gesture))
            self.gesture_buttons[g] = b
            sim_row.addWidget(b)
        sim_row.addStretch(1)
        self.body.addLayout(sim_row)
        # GES-106: gestures from a recorded session (sources.py), instead of the buttons above.
        self.replay = app.replay
        self.player = ReplayPlayer(self.replay) if self.replay is not None else None
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)
        replay_row = QHBoxLayout()
        self.replay_status = QLabel("")
        self.replay_restart = QPushButton("Replay again")
        self.replay_restart.clicked.connect(self._restart_replay)
        replay_row.addWidget(self.replay_status, 1)
        replay_row.addWidget(self.replay_restart)
        self.body.addLayout(replay_row)
        self.replay_note = QLabel("")
        self.replay_note.setWordWrap(True)
        self.replay_note.setStyleSheet("color: gray;")
        self.body.addWidget(self.replay_note)
        for w in [self.sim_label, *self.gesture_buttons.values()]:
            w.setVisible(self.replay is None)
        for w in (self.replay_status, self.replay_restart, self.replay_note):
            w.setVisible(self.replay is not None)
        buttons = QHBoxLayout()
        self.back = QPushButton("Mode and gestures")
        self.toggle = QPushButton("")
        buttons.addWidget(self.back)
        buttons.addStretch(1)
        buttons.addWidget(self.toggle)
        self.body.addLayout(buttons)
        self.back.clicked.connect(self._back)
        self.toggle.clicked.connect(self._toggle)

    def start(self, room):
        self.listening = Listening(room, self.target.apply)
        self.listening.start()
        self.title.setText(room.name)
        self.recognized.setText("Waiting for a gesture ...")
        names = [f"{GESTURE_NAMES[g]}: {c}" for c, g in room.mapping().items()]
        self.mapping.setText(f"{room.name}, {room.mode} mode.  " + "   ".join(names))
        if self.replay is not None:
            note = (f"Replay of a recorded session ({self.replay.session_id}), not the live service: "
                    "no key is sent to the computer. The commands follow this room's mapping.")
            if self.replay.mode and self.replay.mode != room.mode:
                note += f" The log was made in the {self.replay.mode} mode; its commands are not used."
            self.replay_note.setText(note)
            self._restart_replay()
        self._update()

    def on_gesture(self, gesture, event=None):
        """A recognized gesture: from a simulate button, or `event` (ReplayGesture) of a replay."""
        result = self.listening.on_gesture(gesture)
        if result is not None:
            text = result.text()
            if event is not None:
                text += f"   (replay, {event.t_s:.1f} s"
                text += f", confidence {event.confidence:.2f})" if event.confidence is not None else ")"
            self.recognized.setText(text)
        self._update()

    def advance_replay(self, to_s):
        """Play the replay up to `to_s` seconds (called by the timer; the tests call it directly)."""
        for event in self.player.advance(to_s):
            self.on_gesture(event.gesture, event)
        self.replay_status.setText(self.player.status())
        if self.player.finished:
            self.timer.stop()

    def _tick(self):
        self.advance_replay(self.clock.elapsed() / 1000.0)

    def _restart_replay(self):
        self.player.restart()
        self.recognized.setText("Waiting for a gesture ...")
        self.replay_status.setText(self.player.status())
        self.clock.start()
        self.timer.start()

    def _toggle(self):
        if self.listening.active:
            self.listening.pause()
        else:
            self.listening.start()
        self._update()

    def _back(self):
        self.listening.pause()
        self.timer.stop()
        self.app.show_mode(self.listening.room)

    def _update(self):
        on = self.listening.active
        self.indicator.setText("Listening" if on else "Paused: gestures are ignored")
        self.indicator.setStyleSheet(f"color: {'#3a9d5d' if on else 'gray'};")
        self.toggle.setText("Pause listening" if on else "Start listening")
        self.content.setText(self.target.describe(self.listening.room.mode))


class SetupWindow(QMainWindow):
    """The four screens. `devices` and `target` default to the simulated ones (simulated.py).

    With `replay` (a ReplayLog from sources.load_replay, GES-106) the Listening screen takes its
    gestures from a recorded session instead of the "Prototype: simulate" buttons.
    """

    def __init__(self, rooms_path, devices=None, target=None, replay=None):
        super().__init__()
        self.replay = replay
        self.setWindowTitle("Gestura setup (prototype)")
        self.resize(640, 480)
        self.store = RoomStore(rooms_path)
        self.devices = devices if devices is not None else SimulatedDevices()
        self.target = target if target is not None else SimulatedTarget()
        self.stack = QStackedWidget()
        self.rooms = RoomsScreen(self)
        self.placement = PlacementScreen(self)
        self.mode = ModeScreen(self)
        self.listening = ListeningScreen(self)
        for screen in (self.rooms, self.placement, self.mode, self.listening):
            self.stack.addWidget(screen)
        self.setCentralWidget(self.stack)
        self.show_rooms()

    def show_rooms(self):
        self.rooms.refresh()
        self.stack.setCurrentWidget(self.rooms)

    def show_placement(self):
        self.placement.reset()
        self.stack.setCurrentWidget(self.placement)

    def show_mode(self, room):
        self.mode.load(room)
        self.stack.setCurrentWidget(self.mode)

    def show_listening(self, room):
        self.listening.start(room)
        self.stack.setCurrentWidget(self.listening)
