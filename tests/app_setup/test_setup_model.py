"""GES-93: rules of the setup application (rooms, modes, mappings, listening), without Qt."""
import json

import pytest

from gestura.app.setup.model import (COMMANDS, DEFAULT_MAPPING, GESTURES, MODES, Listening, MappingError,
                                     Room, RoomStore, SimulatedTarget)


def test_default_mapping_is_the_one_of_the_sow():
    assert DEFAULT_MAPPING["Presentation"] == {"Next slide": "push", "Previous slide": "slow_wave"}
    assert DEFAULT_MAPPING["Document"] == {"Next step": "push", "Previous step": "slow_wave"}
    assert DEFAULT_MAPPING["Media"] == {"Next track": "push", "Previous track": "slow_wave",
                                        "Play / pause": "fast_wave"}
    for mode in MODES:  # every command has a gesture, and no gesture is used twice
        assert set(DEFAULT_MAPPING[mode]) == set(COMMANDS[mode])
        assert len(set(DEFAULT_MAPPING[mode].values())) == len(DEFAULT_MAPPING[mode])


def test_a_new_room_is_saved_and_listed(tmp_path):  # FR-07, FR-09
    path = tmp_path / "app" / "rooms.json"
    store = RoomStore(path)
    assert store.names() == []
    store.add("  Classroom B204 ")
    again = RoomStore(path)
    assert again.names() == ["Classroom B204"]
    room = again.get("Classroom B204")
    assert room.mode == "Presentation" and room.gesture_set == "Standard"  # FR-10: ready
    with pytest.raises(ValueError, match="already exists"):
        again.add("classroom b204")
    with pytest.raises(ValueError, match="name"):
        again.add("   ")


def test_mode_and_mapping_changes_are_kept_with_the_room(tmp_path):  # FR-10, FR-11, FR-13
    store = RoomStore(tmp_path / "rooms.json")
    room = store.add("Living room")
    room.set_mode("Media")
    room.assign("Next slide", "fast_wave", mode="Presentation")
    store.save()
    loaded = RoomStore(tmp_path / "rooms.json").get("Living room")
    assert loaded.mode == "Media" and loaded.mapping() == DEFAULT_MAPPING["Media"]
    assert loaded.mapping("Presentation") == {"Next slide": "fast_wave", "Previous slide": "slow_wave"}
    with pytest.raises(ValueError):
        loaded.set_mode("Games")


def test_a_command_takes_another_gesture_of_the_standard_set():  # FR-13
    room = Room("Kitchen", mode="Presentation")
    room.assign("Next slide", "fast_wave")
    assert room.mapping() == {"Next slide": "fast_wave", "Previous slide": "slow_wave"}
    assert room.command_for("fast_wave") == "Next slide" and room.command_for("push") is None
    with pytest.raises(MappingError, match="standard set"):
        room.assign("Next slide", "circle")
    with pytest.raises(MappingError, match="not a command"):
        room.assign("Next track", "push")


def test_the_same_gesture_for_two_commands_is_refused():  # FR-14
    room = Room("Kitchen", mode="Media")
    with pytest.raises(MappingError, match="Push already triggers Next track"):
        room.assign("Play / pause", "push")
    assert room.mapping() == DEFAULT_MAPPING["Media"]  # nothing changed
    assert room.conflict("Play / pause", "push") == "Next track"


def test_a_swap_exchanges_the_gestures_so_none_is_used_twice():  # FR-13 with FR-14 kept
    room = Room("Living room", mode="Media")
    room.assign("Play / pause", "push", swap=True)
    assert room.mapping() == {"Next track": "fast_wave", "Previous track": "slow_wave",
                              "Play / pause": "push"}
    assert len(set(room.mapping().values())) == 3


def test_mappings_are_per_mode():
    room = Room("Office")
    room.assign("Next slide", "fast_wave")
    assert room.mapping("Document") == DEFAULT_MAPPING["Document"]


def test_listening_sends_the_mapped_command_and_nothing_while_paused():  # FR-15, FR-16, FR-17, FR-29
    sent = []
    room = Room("Classroom", mode="Presentation")
    listening = Listening(room, sent.append)
    assert listening.on_gesture("push") is None  # not started yet
    listening.start()
    assert listening.on_gesture("push").text() == "Push recognized: Next slide"
    assert listening.on_gesture("slow_wave").command == "Previous slide"
    none = listening.on_gesture("fast_wave")  # no command in the Presentation mode
    assert none.command is None and not none.sent and "nothing sent" in none.text()
    listening.pause()
    assert listening.on_gesture("push") is None
    listening.start()
    listening.on_gesture("push")
    assert sent == ["Next slide", "Previous slide", "Next slide"]


def test_the_simulated_target_follows_the_commands():
    t = SimulatedTarget()
    t.apply("Next slide")
    assert t.describe("Presentation") == "Slide 2 of 12"
    t.apply("Next step")
    assert t.describe("Document") == "Croissant recipe, step 5 of 9: Fold again"
    t.apply("Play / pause")
    t.apply("Previous track")
    assert t.describe("Media") == "Track 8 of 8, paused"


def test_a_rooms_file_with_unknown_entries_still_loads(tmp_path):
    path = tmp_path / "rooms.json"
    path.write_text(json.dumps({"rooms": [{"name": "Old", "mappings": {
        "Media": {"Next track": "fast_wave", "Play / pause": "push", "Shuffle": "push"},
        "Games": {"Jump": "push"}}}]}), encoding="utf-8")
    room = RoomStore(path).get("Old")
    assert room.mode == "Presentation"
    assert room.mapping("Media") == {"Next track": "fast_wave", "Previous track": "slow_wave",
                                     "Play / pause": "push"}
    assert set(GESTURES) >= set(room.mapping("Media").values())
