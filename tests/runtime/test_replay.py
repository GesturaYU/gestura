"""GES-102: replay of a recorded session through a recognizer, gestures -> commands -> command log.

Synthetic sessions and a fake recognizer only: no torch, no saved model, no participant data.
"""
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

from gestura.processing.synthetic import make_synthetic_session
from gestura.processing.windows import load_session
from gestura.runtime import replay as rp
from gestura.runtime.replay import (CLASS_LABELS, DEFAULT_THRESHOLD, check_threshold, command_log,
                                    decide, gesture_commands, load_recognizer, main, read_command_log,
                                    replay, window_config_for, write_command_log)

COUNTS = {"slow_wave": 2, "fast_wave": 2, "push": 2, "no_gesture": 2}
WAVES = ("slow_wave", "fast_wave")
RECORD = {"model": "cnn", "dataset_version": "synthetic", "seed": 0, "code_commit": "abc",
          "created_utc": "2026-12-19T00:00:00+00:00"}


def probabilities(label, confidence=0.94):
    p = np.full(len(CLASS_LABELS), (1 - confidence) / (len(CLASS_LABELS) - 1))
    p[CLASS_LABELS.index(label)] = confidence
    return p


class FakeRecognizer:
    """Stands in for a saved model: a wave when the whole window moves, otherwise no gesture.

    A window is a wave when all three of its thirds fluctuate, so only windows that lie (almost)
    inside a wave's cue are recognized; the dominant frequency tells slow from fast. A push (one
    short bump) is never recognized, like a weak model would miss it.
    """
    rate_hz, n_receivers_, n_subcarriers_, n_time_samples_ = 50.0, 1, 52, 150

    def __init__(self, confidence=0.94):
        self.confidence = confidence
        self.calls = 0

    def predict_proba(self, X):
        self.calls += 1
        assert X.ndim == 4 and X.shape[1:] == (1, 150, 52) and X.dtype == np.float32
        out = []
        for w in X:
            x = w[0] - w[0].mean(axis=0)
            thirds = [np.std(x[i * 50:(i + 1) * 50]) for i in range(3)]
            spectrum = np.abs(np.fft.rfft(x, axis=0)).sum(axis=1)
            spectrum[0] = 0
            hz = np.fft.rfftfreq(150, 1 / 50)[spectrum.argmax()]
            label = ("slow_wave" if hz < 2.2 else "fast_wave") if min(thirds) > 0.05 else "no_gesture"
            out.append(probabilities(label, self.confidence))
        return np.array(out)


class AlwaysPush(FakeRecognizer):
    def predict_proba(self, X):
        return np.array([probabilities("push")] * len(X))


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    return load_session(make_synthetic_session(tmp_path_factory.mktemp("ds"), counts=COUNTS))


def gestures(events):
    return [e for e in events if e["kind"] == "gesture"]


def trial_ends(events):
    return [e for e in events if e["kind"] == "trial_end"]


def trial_of(event, session):
    """The trial whose cue window overlaps the gesture's window."""
    for t in session.trials:
        if int(t["cue_start_monotonic_ns"]) < event["host_monotonic_ns"] and \
                event["window_start_monotonic_ns"] < int(t["cue_end_monotonic_ns"]):
            return t
    return None


# -- settings -------------------------------------------------------------------------------
def test_each_mode_uses_the_sow_default_mapping():
    assert gesture_commands("Presentation") == {"push": "Next slide", "slow_wave": "Previous slide",
                                                "fast_wave": None}
    assert gesture_commands("Document") == {"push": "Next step", "slow_wave": "Previous step",
                                            "fast_wave": None}
    assert gesture_commands("Media") == {"push": "Next track", "slow_wave": "Previous track",
                                         "fast_wave": "Play / pause"}
    with pytest.raises(ValueError, match="unknown mode"):
        gesture_commands("Games")


@pytest.mark.parametrize("bad", [0, 0.0, -0.1, 1.01, float("nan"), float("inf"), True, "0.8", None])
def test_the_threshold_must_be_above_0_and_at_most_1(bad):
    with pytest.raises(ValueError, match="confidence threshold"):
        check_threshold(bad)


def test_a_gesture_is_reported_only_at_or_above_the_threshold():
    assert decide(probabilities("push", 0.8), 0.8) == ("push", pytest.approx(0.8))
    assert decide(probabilities("push", 0.79), 0.8)[0] is None
    assert decide(probabilities("no_gesture", 0.99), 0.5)[0] is None  # never a gesture


def test_the_windows_have_the_size_the_model_was_trained_on():
    cfg = window_config_for(FakeRecognizer())
    assert cfg.rate_hz == 50 and cfg.window_s == 3.0 and cfg.n_steps == 150
    assert not cfg.per_packet_gain and cfg.relative  # the Sprint 5 training windows
    other = FakeRecognizer()
    other.n_subcarriers_ = 64
    with pytest.raises(ValueError, match="64 subcarriers"):
        window_config_for(other)


# -- replay ---------------------------------------------------------------------------------
def test_each_wave_gives_one_command_and_a_gesture_without_command_sends_nothing(session):
    events, summary, settings = replay(session, FakeRecognizer(), mode="Presentation")
    found = gestures(events)
    cues = [trial_of(g, session)["class_label"] for g in found]
    assert sorted(cues) == sorted(c for c in COUNTS for _ in range(COUNTS[c]) if c in WAVES)
    for g, cue in zip(found, cues):
        assert g["gesture"] == cue
        # UC12: the fast wave has no command in the Presentation mode, so nothing is sent
        assert g["command"] == {"slow_wave": "Previous slide", "fast_wave": None}[cue]
        assert g["confidence"] == 0.94
    assert summary["gestures"] == 4 and summary["commands"] == 2
    assert summary["gestures_without_command"] == 2
    assert settings["mode"] == "Presentation" and settings["threshold"] == DEFAULT_THRESHOLD


def test_the_media_mode_has_a_command_for_every_gesture(session):
    events, summary, _ = replay(session, FakeRecognizer(), mode="Media")
    assert {g["gesture"]: g["command"] for g in gestures(events)} == {
        "slow_wave": "Previous track", "fast_wave": "Play / pause"}
    assert summary["gestures_without_command"] == 0


def test_the_end_of_every_trial_is_logged_with_its_cue(session):
    events, summary, _ = replay(session, FakeRecognizer())
    ends = trial_ends(events)
    assert [e["trial_id"] for e in ends] == [int(t["trial_id"]) for t in session.trials]
    assert [e["cue"] for e in ends] == [t["class_label"] for t in session.trials]
    assert all(e["host_monotonic_ns"] == int(t["cue_end_monotonic_ns"])
               and e["cue_start_monotonic_ns"] == int(t["cue_start_monotonic_ns"])
               and e["failed"] is False for e, t in zip(ends, session.trials))
    assert summary["trials"] == len(session.trials)


def test_events_are_in_time_order_with_seconds_from_the_first_packet(session):
    events, _, _ = replay(session, FakeRecognizer())
    times = [e["host_monotonic_ns"] for e in events]
    assert times == sorted(times)
    origin = min(int(s.host_ns[0]) for s in session.receivers.values())
    assert all(e["t_s"] == round((e["host_monotonic_ns"] - origin) / 1e9, 3) for e in events)


def test_a_gesture_is_known_when_its_window_is_complete(session):
    events, _, settings = replay(session, FakeRecognizer())
    for g in gestures(events):
        assert g["host_monotonic_ns"] - g["window_start_monotonic_ns"] == int(settings["window"]["length_s"] * 1e9)


def test_the_windows_slide_over_the_whole_session_in_steps(session):
    _, summary, settings = replay(session, FakeRecognizer(), step_s=1.0)
    first = max(int(s.host_ns[0]) for s in session.receivers.values())
    last = min(int(s.host_ns[-1]) for s in session.receivers.values())
    expected = len(range(first, last + 2 - int(3e9), int(1e9)))
    assert summary["windows"] == expected
    assert summary["windows_used"] + sum(summary["windows_skipped"].values()) == expected
    assert summary["windows_skipped"].get("warm_up", 0) > 0  # the first 100 packets
    assert settings["window"]["step_s"] == 1.0


def test_a_threshold_above_the_confidence_reports_no_gesture(session):
    events, summary, _ = replay(session, FakeRecognizer(confidence=0.9), threshold=0.95)
    assert gestures(events) == [] and summary["gestures"] == 0
    assert len(trial_ends(events)) == len(session.trials)  # the cues are still logged


def test_the_hold_off_keeps_one_movement_from_giving_several_commands(session):
    events, summary, settings = replay(session, AlwaysPush(), step_s=0.5)
    times = [g["host_monotonic_ns"] for g in gestures(events)]
    assert settings["hold_off_s"] == 3.0  # default: the window length
    assert all(b - a >= int(3e9) for a, b in zip(times, times[1:]))
    assert summary["held_by_hold_off"] > 0
    shorter, _, _ = replay(session, AlwaysPush(), step_s=0.5, hold_off_s=1.0)
    assert len(gestures(shorter)) > len(times)


def test_failed_and_continuous_trials(tmp_path):
    s = load_session(make_synthetic_session(tmp_path, counts={"slow_wave": 2}, failed={2: "cue_missed"}))
    events, _, _ = replay(s, FakeRecognizer())
    assert [e["failed"] for e in trial_ends(events)] == [False, True]
    s.trials = []  # a continuous recording has no trials.csv
    events, summary, _ = replay(s, FakeRecognizer())
    assert trial_ends(events) == [] and summary["trials"] == 0


def test_windows_of_a_receiver_restart_are_left_out(tmp_path):
    s = load_session(make_synthetic_session(tmp_path, counts=COUNTS, restart_in_trials=(3,)))
    _, summary, _ = replay(s, FakeRecognizer())
    clean = load_session(make_synthetic_session(tmp_path / "clean", counts=COUNTS))
    _, clean_summary, _ = replay(clean, FakeRecognizer())
    assert summary["windows_skipped"]["warm_up"] > clean_summary["windows_skipped"]["warm_up"]


def test_the_model_must_fit_the_session(session):
    two = FakeRecognizer()
    two.n_receivers_ = 2
    with pytest.raises(ValueError, match="2 receiver"):
        replay(session, two)

    class WrongShape(FakeRecognizer):
        def predict_proba(self, X):
            return np.zeros((len(X), 3))
    with pytest.raises(ValueError, match="shape"):
        replay(session, WrongShape())
    for name, kwargs in (("window step", {"step_s": 0}), ("hold-off", {"hold_off_s": -1}),
                         ("confidence threshold", {"threshold": 0})):
        with pytest.raises(ValueError, match=name):
            replay(session, FakeRecognizer(), **kwargs)


def test_probabilities_that_are_not_numbers_stop_the_replay(session):
    class Broken(FakeRecognizer):
        def predict_proba(self, X):
            return np.full((len(X), 4), np.nan)
    with pytest.raises(ValueError, match="not finite"):
        replay(session, Broken())


def test_a_session_with_two_receivers_gives_windows_of_both(session):
    rx1 = session.receivers["rx1"]
    late = replace(rx1, receiver_id="rx2", ids=rx1.ids[200:], host_ns=rx1.host_ns[200:],
                   amplitude=rx1.amplitude[200:], warm_up=rx1.warm_up[200:])
    two = replace(session, receivers={"rx1": rx1, "rx2": late})
    shapes = []

    class TwoReceivers(FakeRecognizer):
        n_receivers_ = 2

        def predict_proba(self, X):
            shapes.append(X.shape[1:])
            return FakeRecognizer.predict_proba(self, X[:, :1])
    events, summary, _ = replay(two, TwoReceivers())
    assert set(shapes) == {(2, 150, 52)} and summary["gestures"] == 4
    # the first window starts when both receivers have packets
    assert all(g["window_start_monotonic_ns"] >= int(late.host_ns[0]) for g in gestures(events))


def test_predictions_are_made_in_batches(session, monkeypatch):
    monkeypatch.setattr(rp, "BATCH", 10)
    fake = FakeRecognizer()
    _, summary, _ = replay(session, fake)
    assert fake.calls == -(-summary["windows_used"] // 10)


# -- command log ----------------------------------------------------------------------------
def test_the_command_log_has_a_header_the_events_and_a_summary(session, tmp_path):
    events, summary, settings = replay(session, FakeRecognizer())
    path = tmp_path / "commands.ndjson"
    write_command_log(path, command_log(session, RECORD, events, summary, settings))
    header, logged, finished = read_command_log(path)
    assert header["format"] == "gestura-command-log" and header["version"] == 1
    assert header["replay"] is True and header["keys_sent"] is False
    assert header["session_id"] == session.session_id and header["receivers"] == ["rx1"]
    assert header["threshold"] == DEFAULT_THRESHOLD and "not chosen" in header["threshold_note"]
    assert header["mapping"] == gesture_commands("Presentation")
    assert header["model"] == RECORD
    assert header["window"] == {"rate_hz": 50.0, "length_s": 3.0, "step_s": 0.5,
                                "per_packet_gain": False, "relative": True}
    assert logged == events
    assert finished == {"kind": "replay_finished", **summary}
    with open(path, encoding="utf-8") as f:
        assert all(json.loads(line) for line in f)  # one JSON object per line
    with pytest.raises(FileExistsError):  # an existing log is never overwritten
        write_command_log(path, [])


@pytest.mark.parametrize("lines, message", [
    ([], "not a gestura-command-log"),
    ([{"kind": "something"}], "not a gestura-command-log"),
    ([{"kind": "replay_started", "format": "gestura-command-log", "version": 2}], "version 2"),
    ([{"kind": "replay_started", "format": "gestura-command-log", "version": 1}], "did not finish"),
])
def test_other_files_are_not_read_as_a_command_log(tmp_path, lines, message):
    path = tmp_path / "log.ndjson"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_command_log(path)


@pytest.mark.parametrize("broken, message", [
    ('{"kind": "gesture", "gest', "not valid JSON"),  # cut off in the middle of a line
    ("[1, 2]", "not a JSON object"),
])
def test_read_command_log_names_the_file_and_the_line_of_a_broken_line(tmp_path, broken, message):
    path = tmp_path / "log.ndjson"
    first = json.dumps({"kind": "replay_started", "format": "gestura-command-log", "version": 1})
    path.write_text(f"{first}\n\n{broken}\n", encoding="utf-8")  # the blank line counts too
    with pytest.raises(ValueError, match=message) as err:
        read_command_log(path)
    assert str(err.value).startswith(f"{path}, line 3: ")


# -- saved recognizer -----------------------------------------------------------------------
def test_load_recognizer_needs_a_saved_cnn_or_mantis_run(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="run.json is missing"):
        load_recognizer(tmp_path)
    (tmp_path / "run.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_recognizer(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps({"model": "threshold"}), encoding="utf-8")
    with pytest.raises(ValueError, match="threshold rule has no saved form"):
        load_recognizer(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps({"model": "cnn"}), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "torch", None)  # as on a computer without torch
    monkeypatch.delitem(sys.modules, "gestura.models.cnn", raising=False)
    with pytest.raises(RuntimeError, match="needs torch"):
        load_recognizer(tmp_path)


# -- command line ---------------------------------------------------------------------------
@pytest.fixture
def cli(session, tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "load_recognizer", lambda path: (FakeRecognizer(), dict(RECORD)))
    out = tmp_path / "out" / "commands.ndjson"
    out.parent.mkdir()
    return session.path, str(out)


def test_cli_writes_the_command_log(cli, capsys):
    folder, out = cli
    assert main([folder, "--model", "saved-run", "--out", out, "--mode", "media",
                 "--threshold", "0.9"]) == 0
    header, events, summary = read_command_log(out)
    assert header["mode"] == "Media" and header["threshold"] == 0.9
    assert summary["commands"] == 4
    printed = capsys.readouterr().out
    assert "not sent to the computer" in printed and "commands: 4" in printed


def test_cli_refuses_a_log_inside_the_repository_or_over_a_file(cli, tmp_path):
    folder, out = cli
    inside = os.path.join(rp.REPO_ROOT, "commands.ndjson")
    with pytest.raises(SystemExit) as e:
        main([folder, "--model", "m", "--out", inside])
    assert e.value.code == 2 and not os.path.exists(inside)
    existing = tmp_path / "existing.ndjson"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit):
        main([folder, "--model", "m", "--out", str(existing)])
    assert existing.read_text(encoding="utf-8") == "keep"
    with pytest.raises(SystemExit):  # a missing folder is found before the replay runs
        main([folder, "--model", "m", "--out", str(tmp_path / "missing" / "log.ndjson")])


def test_cli_reports_errors_without_a_traceback(cli, tmp_path, capsys):
    folder, out = cli
    assert main([folder, "--model", "m", "--out", out, "--threshold", "0"]) == 1
    assert main([str(tmp_path), "--model", "m", "--out", out]) == 1
    assert "not the folder of one session" in capsys.readouterr().err
    assert not os.path.exists(out)
