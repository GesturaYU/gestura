"""GES-106: the Listening screen with a replayed session, without a display.

Skipped where PySide6 is not installed; Qt runs offscreen. The replay clock is driven by
`advance_replay(seconds)` instead of waiting for the timer.
"""
import json
import os

import pytest

pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("numpy")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from gestura.app.setup.__main__ import main  # noqa: E402
from gestura.app.setup.sources import load_replay  # noqa: E402
from gestura.app.setup.window import SetupWindow  # noqa: E402

from test_setup_sources import EVENTS, FINISHED, HEADER, write_log  # noqa: E402  (same folder)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _listen(w, name, mode):
    """Set up a room, choose its mode and start listening (HP-M1 to HP-M3)."""
    w.rooms.new_button.click()
    for button in w.placement.connect_buttons.values():
        button.click()
    w.placement.name.setText(name)
    w.placement.next.click()
    w.mode.mode_buttons[mode].click()
    w.mode.start.click()
    assert w.stack.currentWidget() is w.listening
    return w.listening


@pytest.fixture
def replay(tmp_path):
    return load_replay(write_log(tmp_path / "commands.ndjson", [HEADER, *EVENTS, FINISHED]))


def test_the_listening_screen_shows_the_replayed_gestures_and_their_commands(qapp, tmp_path, replay):
    w = SetupWindow(tmp_path / "rooms.json", replay=replay)
    screen = _listen(w, "Lecture hall", "Presentation")
    assert not screen.gesture_buttons["push"].isVisibleTo(screen)   # no simulate buttons
    assert screen.replay_status.isVisibleTo(screen)
    assert "not the live service" in screen.replay_note.text()
    assert screen.content.text() == "Slide 1 of 12"

    screen.advance_replay(7.5)                                      # slow wave at 7.5 s
    assert screen.recognized.text() == "Slow wave recognized: Previous slide   (replay, 7.5 s, confidence 0.94)"
    screen.advance_replay(14.5)                                     # fast wave: no command (FR-29)
    assert screen.recognized.text().startswith("Fast wave recognized: no command in this mode, nothing sent")
    assert screen.content.text() == "Slide 1 of 12"
    screen.advance_replay(21.0)                                     # push
    assert screen.recognized.text().startswith("Push recognized: Next slide")
    assert screen.content.text() == "Slide 2 of 12"
    screen.advance_replay(60.0)
    assert screen.replay_status.text() == "Replay of S20261201-090000 finished: 3 gestures in 22 s"
    assert not screen.timer.isActive()
    w.close()


def test_pausing_listening_stops_the_commands_of_the_replay(qapp, tmp_path, replay):  # FR-16
    w = SetupWindow(tmp_path / "rooms.json", replay=replay)
    screen = _listen(w, "Kitchen", "Document")
    start = screen.content.text()
    screen.toggle.click()                                           # Pause listening
    assert screen.indicator.text().startswith("Paused")
    screen.advance_replay(60.0)                                     # the whole replay, while paused
    assert screen.content.text() == start
    assert screen.recognized.text() == "Waiting for a gesture ..."
    screen.replay_restart.click()                                   # Replay again, still paused
    screen.toggle.click()                                           # Start listening
    screen.advance_replay(7.5)
    assert screen.recognized.text().startswith("Slow wave recognized: Previous step")
    w.close()


def test_a_log_made_in_another_mode_uses_the_room_mapping(qapp, tmp_path, replay):
    w = SetupWindow(tmp_path / "rooms.json", replay=replay)
    screen = _listen(w, "Living room", "Media")
    assert "made in the Presentation mode; its commands are not used" in screen.replay_note.text()
    screen.advance_replay(7.5)                                      # slow wave: Previous track
    assert screen.content.text() == "Track 8 of 8, playing"
    screen.advance_replay(14.5)                                     # fast wave is Play / pause in Media
    assert screen.recognized.text().startswith("Fast wave recognized: Play / pause")
    assert screen.content.text() == "Track 8 of 8, paused"
    w.close()


def test_leaving_the_listening_screen_stops_the_replay(qapp, tmp_path, replay):
    w = SetupWindow(tmp_path / "rooms.json", replay=replay)
    screen = _listen(w, "Lab", "Presentation")
    assert screen.timer.isActive()
    screen.back.click()
    assert w.stack.currentWidget() is w.mode and not screen.timer.isActive()
    w.close()


def test_without_a_replay_the_simulation_still_works(qapp, tmp_path):
    w = SetupWindow(tmp_path / "rooms.json")
    screen = _listen(w, "Studio", "Presentation")
    assert screen.gesture_buttons["push"].isVisibleTo(screen)
    assert not screen.replay_status.isVisibleTo(screen)
    screen.gesture_buttons["push"].click()
    assert screen.recognized.text() == "Push recognized: Next slide"
    w.close()


def test_the_command_line_refuses_a_log_that_cannot_be_replayed(tmp_path, capsys):
    bad = tmp_path / "bad.ndjson"
    bad.write_text(json.dumps(HEADER) + "\n", encoding="utf-8")      # no replay_finished line
    with pytest.raises(SystemExit) as e:
        main(["--rooms", str(tmp_path / "rooms.json"), "--replay", str(bad)])
    assert "cannot be replayed" in str(e.value) and "did not finish" in str(e.value)
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "--replay" in capsys.readouterr().out
