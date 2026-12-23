"""GES-106: the replay source of the setup application, without Qt.

Most command logs here are written by hand in the format of GES-102 (gestura-command-log,
version 1); the last test writes one with the real replay of a synthetic session. No recorded
session, saved model or torch is needed.
"""
import json

import numpy as np
import pytest

from gestura.app.setup.model import Listening, Room
from gestura.app.setup.sources import ReplayError, ReplayPlayer, load_replay

HEADER = {"kind": "replay_started", "format": "gestura-command-log", "version": 1, "replay": True,
          "keys_sent": False, "session_id": "S20261201-090000", "mode": "Presentation",
          "mapping": {"push": "Next slide", "slow_wave": "Previous slide", "fast_wave": None},
          "threshold": 0.8}
FINISHED = {"kind": "replay_finished", "windows": 40, "windows_used": 40, "windows_skipped": {},
            "gestures": 3, "commands": 2, "gestures_without_command": 1, "held_by_hold_off": 2,
            "trials": 2}


def gesture(t_s, name, confidence=0.9, command=None):
    return {"kind": "gesture", "host_monotonic_ns": int(1e12 + t_s * 1e9),
            "window_start_monotonic_ns": int(1e12 + (t_s - 3) * 1e9), "gesture": name,
            "confidence": confidence, "command": command, "t_s": t_s}


def trial_end(t_s, trial_id, cue):
    return {"kind": "trial_end", "host_monotonic_ns": int(1e12 + t_s * 1e9), "trial_id": trial_id,
            "cue": cue, "failed": False, "cue_start_monotonic_ns": int(1e12 + (t_s - 3) * 1e9),
            "t_s": t_s}


EVENTS = [gesture(7.5, "slow_wave", 0.94, "Previous slide"), trial_end(7.967, 1, "slow_wave"),
          gesture(14.5, "fast_wave", 0.91), trial_end(15.0, 2, "fast_wave"),
          gesture(21.0, "push", 0.85, "Next slide"), trial_end(22.0, 3, "push")]


def write_log(path, lines):
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


@pytest.fixture
def log(tmp_path):
    return load_replay(write_log(tmp_path / "commands.ndjson", [HEADER, *EVENTS, FINISHED]))


def test_a_command_log_gives_its_gestures_in_time_order(log):
    assert log.session_id == "S20261201-090000" and log.mode == "Presentation" and log.threshold == 0.8
    assert [(g.t_s, g.gesture, g.confidence) for g in log.gestures] == [
        (7.5, "slow_wave", 0.94), (14.5, "fast_wave", 0.91), (21.0, "push", 0.85)]
    assert log.duration_s == 22.0  # the last event, a trial end


def test_the_player_returns_each_gesture_once_when_it_is_due(log):
    player = ReplayPlayer(log)
    assert player.advance(7.4) == []
    assert [g.gesture for g in player.advance(7.5)] == ["slow_wave"]
    assert player.advance(10.0) == []                       # not again
    assert [g.gesture for g in player.advance(30.0)] == ["fast_wave", "push"]  # a late timer
    assert player.finished and player.position_s == 22.0
    assert player.status() == "Replay of S20261201-090000 finished: 3 gestures in 22 s"
    player.restart()
    assert not player.finished and player.status().startswith("Replay of S20261201-090000: 0 s of 22 s")


def test_replayed_gestures_follow_the_room_mapping_and_pause(log):
    """The log's commands are not used: the room decides (FR-13, FR-29); pause sends nothing (FR-16)."""
    room = Room("Office", mode="Presentation")
    room.assign("Next slide", "slow_wave", swap=True)        # the user swapped push and slow wave
    sent = []
    listening = Listening(room, sent.append)
    listening.start()
    player = ReplayPlayer(log)
    results = [listening.on_gesture(g.gesture) for g in player.advance(15.0)]
    assert sent == ["Next slide"]                            # slow wave is Next slide in this room
    assert results[1].command is None and "nothing sent" in results[1].text()  # fast wave: no command
    listening.pause()
    assert [listening.on_gesture(g.gesture) for g in player.advance(30.0)] == [None]
    assert sent == ["Next slide"]


@pytest.mark.parametrize("lines, message", [
    ([HEADER, *EVENTS], "did not finish"),
    ([{**HEADER, "version": 2}, FINISHED], "version 2"),
    ([{"kind": "something"}, FINISHED], "is not a gestura-command-log"),
    ([HEADER, gesture(3.0, "wave"), FINISHED], "unknown gesture 'wave'"),
    ([HEADER, gesture(9.0, "push"), gesture(4.0, "push"), FINISHED], "not in time order"),
    ([HEADER, {**gesture(3.0, "push"), "t_s": None}, FINISHED], "line 2: the event has no valid time"),
])
def test_logs_that_cannot_be_replayed_are_refused_with_the_reason(tmp_path, lines, message):
    with pytest.raises(ReplayError, match=message):
        load_replay(write_log(tmp_path / "bad.ndjson", lines))


def test_a_broken_line_or_a_missing_file_is_refused(tmp_path):
    path = tmp_path / "broken.ndjson"
    path.write_text(json.dumps(HEADER) + "\n{not json\n" + json.dumps(FINISHED) + "\n", encoding="utf-8")
    with pytest.raises(ReplayError, match="cannot be replayed"):
        load_replay(path)
    with pytest.raises(ReplayError, match="cannot be replayed"):
        load_replay(tmp_path / "missing.ndjson")


def test_a_log_without_gestures_can_be_replayed(tmp_path):
    log = load_replay(write_log(tmp_path / "quiet.ndjson", [HEADER, trial_end(5.0, 1, "no_gesture"), FINISHED]))
    player = ReplayPlayer(log)
    assert player.advance(10.0) == [] and player.finished


def test_a_log_written_by_the_ges102_replay_is_played_as_written(tmp_path):
    """End to end with the real writer: synthetic session -> runtime.replay -> load_replay."""
    from gestura.processing.synthetic import make_synthetic_session
    from gestura.processing.windows import load_session
    from gestura.runtime.replay import command_log, replay, write_command_log

    session = load_session(make_synthetic_session(tmp_path / "ds", counts={"slow_wave": 2, "fast_wave": 2,
                                                                          "push": 1, "no_gesture": 1}))

    class Waves:  # like the fake recognizer of tests/runtime: a wave when the whole window moves
        rate_hz, n_receivers_, n_subcarriers_, n_time_samples_ = 50.0, 1, 52, 150

        def predict_proba(self, X):
            from gestura.runtime.replay import CLASS_LABELS
            out = []
            for w in X:
                x = w[0] - w[0].mean(axis=0)
                moving = min(float(np.std(x[i * 50:(i + 1) * 50])) for i in range(3)) > 0.05
                p = np.full(len(CLASS_LABELS), 0.02)
                p[CLASS_LABELS.index("slow_wave" if moving else "no_gesture")] = 0.94
                out.append(p)
            return np.array(out)

    events, summary, settings = replay(session, Waves())
    path = tmp_path / "commands.ndjson"
    record = {"model": "cnn", "dataset_version": "synthetic", "seed": 0, "code_commit": "abc",
              "created_utc": "2026-12-21T00:00:00+00:00"}
    write_command_log(path, command_log(session, record, events, summary, settings))

    log = load_replay(path)
    written = [e for e in events if e["kind"] == "gesture"]
    assert written, "the synthetic waves should give at least one gesture"
    assert [(g.t_s, g.gesture, g.confidence) for g in log.gestures] == [
        (e["t_s"], e["gesture"], e["confidence"]) for e in written]
    assert log.session_id == session.session_id and log.mode == "Presentation"
    player = ReplayPlayer(log)
    assert len(player.advance(log.duration_s)) == len(written) and player.finished
