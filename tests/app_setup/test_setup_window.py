"""GES-93: the three happy paths (core flows) through the prototype's screens, without a display.

Skipped where PySide6 is not installed. Qt runs with the offscreen platform, so the tests also
run on a computer or CI without a screen.
"""
import os

import pytest

pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from gestura.app.setup import __main__ as entry  # noqa: E402
from gestura.app.setup.__main__ import main  # noqa: E402
from gestura.app.setup.simulated import SimulatedDevices, SimulatedTarget  # noqa: E402
from gestura.app.setup.window import SetupWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, tmp_path):
    w = SetupWindow(tmp_path / "rooms.json")
    yield w
    w.close()


def _set_up_room(w, name):
    """HP-M1, HP-M2: Rooms -> Set up new room -> both devices connected -> Next."""
    w.rooms.new_button.click()
    assert w.stack.currentWidget() is w.placement
    assert not w.placement.next.isEnabled()
    for button in w.placement.connect_buttons.values():
        button.click()
    w.placement.name.setText(name)
    assert w.placement.next.isEnabled()
    w.placement.next.click()


def _open_room(w, name):
    w.show_rooms()
    item = next(w.rooms.list.item(i) for i in range(w.rooms.list.count())
                if w.rooms.list.item(i).text().startswith(name))
    item.setSelected(True)
    w.rooms.open_button.click()


def test_murat_sets_up_a_classroom_and_changes_slides(window):
    w = window
    assert w.stack.currentWidget() is w.rooms and w.rooms.empty.isVisibleTo(w.rooms)  # HP-M1
    _set_up_room(w, "Classroom B204")
    assert w.stack.currentWidget() is w.mode                      # HP-M3: mode choice and Start
    assert w.store.names() == ["Classroom B204"]                  # FR-09
    w.mode.mode_buttons["Presentation"].setChecked(True)
    w.mode.start.click()
    listening = w.listening
    assert w.stack.currentWidget() is listening
    assert listening.indicator.text() == "Listening"              # FR-15
    assert listening.content.text() == "Slide 1 of 12"
    listening.gesture_buttons["push"].click()                     # HP-M4
    assert listening.content.text() == "Slide 2 of 12"
    assert listening.recognized.text() == "Push recognized: Next slide"   # FR-17
    listening.gesture_buttons["slow_wave"].click()                # HP-M5
    assert listening.content.text() == "Slide 1 of 12"
    listening.gesture_buttons["fast_wave"].click()                # FR-29: no command
    assert listening.content.text() == "Slide 1 of 12"
    assert "nothing sent" in listening.recognized.text()
    listening.toggle.click()                                      # HP-M6: pause
    assert listening.indicator.text().startswith("Paused")
    listening.gesture_buttons["push"].click()                     # FR-16: ignored
    assert listening.content.text() == "Slide 1 of 12"


def test_elif_opens_her_ready_living_room_and_controls_music(qapp, tmp_path):
    path = tmp_path / "rooms.json"
    first = SetupWindow(path)
    _set_up_room(first, "Living room")
    first.mode.mode_buttons["Media"].setChecked(True)
    first.close()

    w = SetupWindow(path)                                         # another day
    assert "Living room    Ready: Media mode, Standard gestures" == w.rooms.list.item(0).text()  # FR-10
    _open_room(w, "Living room")                                  # HP-E1
    assert w.mode.room_label.text() == "Living room: ready, Media mode, Standard gestures"
    assert not w.mode.start.isEnabled()                           # UC3: devices not connected yet
    for button in w.mode.connect_buttons.values():
        button.click()
    w.mode.start.click()                                          # HP-E2
    listening = w.listening
    assert listening.content.text() == "Track 1 of 8, playing"
    listening.gesture_buttons["fast_wave"].click()                # HP-E3
    assert listening.content.text() == "Track 1 of 8, paused"
    assert listening.recognized.text() == "Fast wave recognized: Play / pause"
    listening.gesture_buttons["push"].click()                     # HP-E4
    assert listening.content.text().startswith("Track 2 of 8")
    listening.gesture_buttons["slow_wave"].click()                # HP-E5
    assert listening.content.text().startswith("Track 1 of 8")
    w.close()


def test_zeynep_follows_a_recipe_in_the_document_mode(window):
    w = window
    _set_up_room(w, "Kitchen")
    w.mode.mode_buttons["Document"].setChecked(True)              # HP-Z1
    assert list(w.mode.combos) == ["Next step", "Previous step"]  # FR-12: default mapping
    assert w.mode.combos["Next step"].currentData() == "push"
    assert w.mode.combos["Previous step"].currentData() == "slow_wave"
    assert "Fast wave" in w.mode.unused.text()
    w.mode.start.click()                                          # HP-Z2
    listening = w.listening
    assert listening.content.text() == "Croissant recipe, step 4 of 9: Fold in the butter"
    listening.gesture_buttons["push"].click()                     # HP-Z3
    assert listening.content.text().startswith("Croissant recipe, step 5 of 9")
    listening.gesture_buttons["slow_wave"].click()                # HP-Z4
    assert listening.content.text().startswith("Croissant recipe, step 4 of 9")


def test_the_mapping_screen_refuses_a_gesture_used_twice_and_offers_a_swap(window):  # FR-13, FR-14
    w = window
    _set_up_room(w, "Office")
    w.mode.mode_buttons["Media"].setChecked(True)
    combo = w.mode.combos["Play / pause"]
    combo.setCurrentIndex(combo.findData("push"))
    assert "Push already triggers Next track" in w.mode.error.text()
    assert combo.currentData() == "fast_wave"                     # put back
    assert w.mode.swap.isVisibleTo(w.mode) and "Next track gets Fast wave" in w.mode.swap.text()
    w.mode.swap.click()
    assert w.mode.combos["Play / pause"].currentData() == "push"
    assert w.mode.combos["Next track"].currentData() == "fast_wave"
    assert w.mode.error.text() == "" and not w.mode.swap.isVisibleTo(w.mode)
    w.mode.mode_buttons["Presentation"].setChecked(True)          # free gesture: a plain change
    combo = w.mode.combos["Next slide"]
    combo.setCurrentIndex(combo.findData("fast_wave"))
    assert w.mode.error.text() == ""
    assert w.store.get("Office").mapping("Presentation")["Next slide"] == "fast_wave"


def test_every_screen_names_its_happy_path_steps(window):  # GES-93 acceptance criterion
    w = window
    for screen in (w.rooms, w.placement, w.mode, w.listening):
        assert screen.steps_label.text().startswith("Happy-path steps: HP-")


def test_a_duplicate_room_name_is_shown_on_the_placement_screen(window):
    w = window
    _set_up_room(w, "Lab")
    w.show_rooms()
    w.rooms.new_button.click()
    for button in w.placement.connect_buttons.values():
        button.click()
    w.placement.name.setText("lab")
    w.placement.next.click()
    assert w.stack.currentWidget() is w.placement and "already exists" in w.placement.error.text()


def test_the_command_line_help(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "--rooms" in capsys.readouterr().out


def test_opening_a_saved_room_shows_the_device_connection(qapp, tmp_path):  # UC4 includes UC3
    path = tmp_path / "rooms.json"
    first = SetupWindow(path)
    _set_up_room(first, "Studio")
    assert first.mode.devices_label.text() == "Device 1 connected, Device 2 connected"
    assert first.mode.start.isEnabled()                           # connected during the set-up
    first.close()

    w = SetupWindow(path, devices=SimulatedDevices(connected=("rx1",)))
    _open_room(w, "Studio")
    mode = w.mode
    assert mode.devices_label.text() == "Device 1 connected, Device 2 not connected. Connect both to start."
    assert not mode.start.isEnabled()
    assert not mode.connect_buttons["rx1"].isVisibleTo(mode) and mode.connect_buttons["rx2"].isVisibleTo(mode)
    mode.connect_buttons["rx2"].click()
    assert mode.devices_label.text() == "Device 1 connected, Device 2 connected"
    assert mode.start.isEnabled()
    w.close()


def test_a_broken_rooms_file_opens_the_app_with_a_message(qapp, tmp_path):
    path = tmp_path / "rooms.json"
    path.write_text('{"rooms": [{"name": "Lab", "mode": "Games"}, {"mode": "Media"}]}', encoding="utf-8")
    w = SetupWindow(path)
    rooms = w.rooms
    assert w.stack.currentWidget() is rooms
    assert rooms.warning.isVisibleTo(rooms) and "unknown mode 'Games'" in rooms.warning.text()
    assert "was kept as" in rooms.warning.text()
    assert rooms.list.item(0).text().startswith("Lab    Ready: Presentation mode")
    _open_room(w, "Lab")                                          # the room with the unknown mode opens
    assert w.stack.currentWidget() is w.mode and w.mode.mode_buttons["Presentation"].isChecked()
    w.close()

    path.write_text("{not json", encoding="utf-8")
    w = SetupWindow(path)
    assert "not valid JSON" in w.rooms.warning.text() and w.rooms.empty.isVisibleTo(w.rooms)
    w.close()


def test_a_good_rooms_file_shows_no_warning(window):
    assert not window.rooms.warning.isVisibleTo(window.rooms)


def test_the_window_uses_the_devices_and_target_it_is_given(qapp, tmp_path):
    devices, target = SimulatedDevices(connected=("rx1", "rx2")), SimulatedTarget()
    w = SetupWindow(tmp_path / "rooms.json", devices=devices, target=target)
    assert w.placement.devices is devices and w.listening.target is target
    w.store.add("Hall")
    _open_room(w, "Hall")
    w.mode.start.click()
    w.listening.gesture_buttons["push"].click()
    assert target.slide == 2
    w.close()


def test_the_rooms_file_is_not_put_in_the_working_folder_without_an_app_data_folder(monkeypatch, tmp_path):
    from PySide6.QtCore import QStandardPaths
    monkeypatch.setattr(QStandardPaths, "writableLocation", staticmethod(lambda _: ""))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert entry.default_rooms_path() == os.path.join(str(tmp_path), ".gestura-setup", "rooms.json")
