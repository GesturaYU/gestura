"""GES-80: the recording flow with the host reader, through fake serial ports (no boards).

A feeder thread writes receiver output (optional header row, then CSI_DATA records at a steady
rate) into a fake port that the reader reads with its own thread, as with a real receiver.
"""
import argparse
import json
import os
import queue
import random
import threading
from dataclasses import replace
import time

import pytest

from gestura.acquisition.reader.fake_receiver import HEADER, synthetic_line
from gestura.acquisition.reader.reader import LinkConfig, ReceiverSpec, SessionStartError
from gestura.app.collection.alignment import check_alignment
from gestura.app.collection.flow import AutoUI, FlowConfig, FlowError, RealClock
from gestura.app.collection.record_session import (REPO_ROOT, _inside, load_setup, main, record)
from gestura.app.collection.sources import ReaderSource
from gestura.app.collection.trial_plan import make_trial_plan
from gestura.dataset.validate import WARNING, validate_session

SERIAL = "TEST-B2"
RATE_HZ = 120.0
FAST = FlowConfig(trial_s=0.3, lead_in_s=0.05, rest_s=0.1, signal_check_s=0.5, warmup_timeout_s=5)
EXAMPLE_SETUP = os.path.join(REPO_ROOT, "src", "gestura", "app", "collection",
                             "recording-setup.example.json")


class FeedPort:
    """A transport fed by a thread: like a receiver that keeps sending until stopped."""

    def __init__(self, header=True, skip_every=0, rate_hz=RATE_HZ):
        self._queue = queue.Queue()
        self._stop = threading.Event()
        self.closed = False
        self._thread = threading.Thread(target=self._feed, args=(header, skip_every, rate_hz), daemon=True)
        self._thread.start()

    def _feed(self, header, skip_every, rate_hz):
        rng = random.Random(1)
        if header:  # the receiver boots as the port opens (macOS)
            self._queue.put(b"I (612) csi_recv_ab: ================ CSI RECV ================\n")
            self._queue.put((HEADER + "\n").encode())
        start, sent = time.monotonic(), 0
        while not self._stop.is_set():
            due = int((time.monotonic() - start) * rate_hz)
            lines = []
            while sent < due:
                sent += 1
                if not (skip_every and sent % skip_every == 0):
                    lines.append(synthetic_line(sent, sent * 8000, rng=rng) + "\n")
            if lines:
                self._queue.put("".join(lines).encode())
            time.sleep(0.002)

    def read(self, max_bytes):
        if self.closed:
            raise OSError("port closed")
        try:
            return self._queue.get(timeout=0.01)
        except queue.Empty:
            return b""

    def close(self):
        self.closed = True
        self._stop.set()


def _setup(tmp_path):
    data = json.loads(open(EXAMPLE_SETUP, encoding="utf-8").read())
    data["sender"]["firmware_commit"] = "abc1234"
    data["receivers"][0].update(usb_serial_number=SERIAL, firmware_commit="abc1234")
    data["placement"]["sender_height_m"] = 0.72
    data["placement"]["receivers"]["rx1"].update(distance_from_sender_m=1.02, height_m=0.72)
    data["placement"]["description"] = "test room, synthetic receiver"
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _args(out):
    return argparse.Namespace(participant="P2", recorder="P1", room="R3", room_type="residential", room_role="dataset",
                              layout="two_tables_open_line", other_people=1, recorder_in_room=True, out=str(out),
                              session_type="cued_trials")


def _record(tmp_path, port=None, ports=None, plan_counts=None, opener=None):
    setup, specs, link = load_setup(_setup(tmp_path))
    ports = {SERIAL: ["COM9"]} if ports is None else ports
    port = port or FeedPort()
    notices = []

    def make_source(folder):
        return ReaderSource(folder, specs, link, notify=notices.append,
                            resolver=lambda: ports, opener=opener or (lambda device: port))

    plan = make_trial_plan(random.Random(3), counts=plan_counts or
                           {"push": 1, "slow_wave": 1, "fast_wave": 1, "no_gesture": 1})
    try:
        return record(_args(tmp_path / "dataset"), RealClock(), AutoUI(), lambda f, ms: None, FAST,
                      plan=plan, setup=setup, make_source=make_source, version="test abc1234")
    finally:
        port.close()


def test_session_with_a_receiver_writes_final_metrics_and_passes_the_validator(tmp_path):
    folder, session, trials, log = _record(tmp_path)
    assert sorted(os.listdir(folder)) == ["events.ndjson", "receivers", "session.json", "trials.csv"]
    assert os.listdir(os.path.join(folder, "receivers")) == ["rx1.ndjson"]

    saved = json.loads(open(os.path.join(folder, "session.json"), encoding="utf-8").read())
    assert saved["receivers"][0]["transport_port"] == "COM9"
    assert saved["receivers"][0]["channel"] == 11 and saved["receivers"][0]["bandwidth_mhz"] == 20
    check = saved["signal_check"]["receivers"]["rx1"]
    assert saved["signal_check"]["passed"] and check["estimated_loss_percent"] == 0.0
    pm = saved["packet_metrics"]["rx1"]
    assert pm["provisional"] is False
    assert pm["missing_ids"] == 0 and pm["estimated_loss_percent"] == 0.0
    assert pm["measured_packet_rate_hz"] > 80

    assert len(trials) == 4
    assert check_alignment(trials, log, ["rx1"], pm["measured_packet_rate_hz"]) == []
    report = validate_session(folder)
    assert report.passed, [str(f) for f in report.findings]


def test_without_a_header_the_warm_up_counts_from_the_session_start(tmp_path):
    # Windows: opening the port does not reset the receiver, so no header row arrives.
    _, _, trials, log = _record(tmp_path, port=FeedPort(header=False))
    assert not any(e.kind == "header" for e in log)
    records = sorted(e.host_monotonic_ns for e in log if e.kind == "record")
    assert trials[0].cue_start_monotonic_ns > records[99]


def test_signal_check_fails_when_loss_is_five_percent_or_more(tmp_path):
    with pytest.raises(FlowError, match="Signal check failed"):
        _record(tmp_path, port=FeedPort(skip_every=10))  # 10 % of the ids never arrive
    folder = next((tmp_path / "dataset" / "sessions").iterdir())
    saved = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert saved["signal_check"]["passed"] is False
    assert saved["signal_check"]["receivers"]["rx1"]["estimated_loss_percent"] >= 5
    assert saved["packet_metrics"]["rx1"]["provisional"] is False
    assert not (folder / "trials.csv").exists()


def test_a_missing_receiver_stops_before_the_session_folder_is_created(tmp_path):
    with pytest.raises(SessionStartError, match="receiver not connected"):
        _record(tmp_path, ports={})
    assert not (tmp_path / "dataset").exists()


def test_a_busy_port_leaves_no_session_folder(tmp_path):
    def busy(device):  # e.g. a serial monitor still has the port open
        raise OSError(f"could not open port {device}: access denied")

    with pytest.raises(SessionStartError, match="cannot open COM9"):
        _record(tmp_path, opener=busy)
    sessions = tmp_path / "dataset" / "sessions"
    assert not sessions.exists() or list(sessions.iterdir()) == []


def test_a_placement_typo_stops_before_the_session(tmp_path):
    path = _setup(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["placement"]["receivers"] = {"rx_1": data["placement"]["receivers"]["rx1"]}
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="no entry for rx1"):
        load_setup(path)
    data["placement"]["receivers"] = {"rx1": {"distance_from_sender_m": 1.0, "height_m": 0.75}}
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="antenna_orientation"):
        load_setup(path)


def test_reader_events_are_shown_to_the_recorder(tmp_path):
    notices = []
    source = ReaderSource(tmp_path, [ReceiverSpec("rx1", "B2", SERIAL)], LinkConfig(), notify=notices.append,
                          resolver=lambda: {}, opener=None)
    source._on_event({"receiver_id": "rx1", "kind": "receiver_disconnected", "host_monotonic_ns": 5})
    source._on_event({"receiver_id": "rx1", "kind": "receiver_reconnected", "host_monotonic_ns": 9})
    assert len(notices) == 2 and "disconnected" in notices[0]
    assert [e.kind for e in source.poll()] == ["header"]  # warm-up starts again after a reconnect


def test_example_setup_file_is_complete_once_the_placement_is_measured(tmp_path):
    with pytest.raises(ValueError, match="placement lacks sender_height_m"):
        load_setup(EXAMPLE_SETUP)  # no ready-made height or distance: it must be measured
    with open(EXAMPLE_SETUP, encoding="utf-8") as f:
        data = json.load(f)
    data["placement"]["sender_height_m"] = 0.72
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="rx1 lacks distance_from_sender_m, height_m"):
        load_setup(path)
    data["placement"]["receivers"]["rx1"].update(distance_from_sender_m=1.02, height_m=0.72)
    path.write_text(json.dumps(data), encoding="utf-8")
    setup, specs, link = load_setup(path)
    assert setup["placement"]["layout"] == "two_tables_open_line"
    assert [s.receiver_id for s in specs] == ["rx1"]
    assert setup["sender"]["channel"] == link.channel == 11
    assert setup["receivers"][0]["bandwidth_mhz"] == 20


def test_cli_needs_a_setup_and_an_output_outside_the_repository(tmp_path):
    common = ["--participant", "P1", "--recorder", "P2", "--room", "R1", "--room-type", "campus",
              "--layout", "two_tables_open_line", "--other-people", "1"]
    with pytest.raises(SystemExit):
        main(common + ["--out", str(tmp_path)])  # no --setup
    with pytest.raises(SystemExit):
        main(common + ["--setup", EXAMPLE_SETUP, "--out", os.path.join(REPO_ROOT, "data", "x")])


@pytest.mark.skipif(os.name != "nt", reason="drive letters exist only on Windows")
def test_an_output_folder_on_another_drive_is_outside_the_repository():
    assert _inside(r"Z:\Gestura CSI Recordings", r"C:\repo") is False


def test_cli_asks_for_the_table_layout(tmp_path, capsys):
    common = ["--dry-run", "--auto", "--participant", "P1", "--recorder", "P1", "--room", "R1",
              "--room-type", "campus", "--other-people", "0", "--out", str(tmp_path)]
    with pytest.raises(SystemExit):
        main(common)  # no --layout
    assert "--layout" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(common + ["--layout", "two_tables"])
    assert main(common + ["--layout", "single_table"]) == 0
    [folder] = (tmp_path / "sessions").iterdir()
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert session["schema_version"] == "1.2.0"
    assert session["placement"]["layout"] == "single_table"
    assert validate_session(folder).passed


def test_recorded_session_carries_the_layout_and_passes_the_validator(tmp_path):
    folder, session, _, _ = _record(tmp_path)
    assert session["placement"]["layout"] == "two_tables_open_line"
    saved = json.loads(open(os.path.join(folder, "session.json"), encoding="utf-8").read())
    assert saved["placement"]["layout"] == "two_tables_open_line"
    first = json.loads(open(os.path.join(folder, "receivers", "rx1.ndjson"), encoding="utf-8").readline())
    assert first["schema_version"] == saved["schema_version"] == "1.2.0"


# -- continuous recording ------------------------------------------------------------------------
def _continuous_args(out):
    args = _args(out)
    args.session_type = "continuous_no_gesture"
    args.recorder, args.other_people, args.recorder_in_room = "P2", 0, False
    return args


def test_a_continuous_session_has_no_trials_and_passes_the_validator(tmp_path):
    setup, specs, link = load_setup(_setup(tmp_path))
    port = FeedPort()
    cfg = FlowConfig(signal_check_s=0.5, warmup_timeout_s=5, continuous_s=1.0)
    try:
        folder, session, trials, _ = record(
            _continuous_args(tmp_path / "dataset"), RealClock(), AutoUI(), lambda f, ms: None, cfg, setup=setup,
            make_source=lambda f: ReaderSource(f, specs, link, resolver=lambda: {SERIAL: ["COM9"]},
                                               opener=lambda device: port), version="test abc1234")
    finally:
        port.close()
    assert trials == []
    assert sorted(os.listdir(folder)) == ["events.ndjson", "receivers", "session.json"]
    saved = json.loads(open(os.path.join(folder, "session.json"), encoding="utf-8").read())
    assert saved["session_type"] == "continuous_no_gesture"
    assert saved["recorder_code"] == saved["participant_code"] == "P2"
    assert saved["packet_metrics"]["rx1"]["provisional"] is False
    report = validate_session(folder)
    assert report.passed, [str(f) for f in report.findings]
    # this test session lasts seconds, so the validator warns that it is not 10 minutes
    assert any(f.level == WARNING and f.field == "end_time_utc" for f in report.findings)


def test_cli_records_a_continuous_dry_run(tmp_path, capsys):
    args = ["--dry-run", "--auto", "--session-type", "continuous_no_gesture", "--participant", "P1",
            "--room", "R1", "--room-type", "campus", "--layout", "two_tables_open_line", "--out", str(tmp_path)]
    with pytest.raises(SystemExit):
        main(args + ["--recorder", "P2", "--other-people", "1"])
    assert "--recorder must equal --participant" in capsys.readouterr().err
    assert not (tmp_path / "sessions").exists()
    assert main(args + ["--recorder", "P1", "--other-people", "0"]) == 0
    assert "Continuous recording complete" in capsys.readouterr().out
    [folder] = (tmp_path / "sessions").iterdir()
    assert not (folder / "trials.csv").exists()
    report = validate_session(folder)
    assert report.passed
    assert not any(f.field == "end_time_utc" for f in report.findings)  # the full 10 minutes


CONTINUOUS_DRY_RUN = ["--dry-run", "--auto", "--session-type", "continuous_no_gesture", "--participant", "P1",
                      "--recorder", "P1", "--room", "R1", "--room-type", "campus", "--layout",
                      "two_tables_open_line", "--other-people", "0"]


def _stop_continuous_after(monkeypatch, seconds):
    """Ctrl+C `seconds` into the 10 minutes: the real recording loop runs, then stops."""
    from gestura.app.collection import record_session as rs

    def stopped(source, clock, ui, beep, cfg, log):
        rs.run_continuous.__wrapped__(source, clock, ui, beep, replace(cfg, continuous_s=seconds), log)
        raise KeyboardInterrupt

    stopped.__wrapped__ = rs.run_continuous
    monkeypatch.setattr(rs, "run_continuous", stopped)


@pytest.mark.parametrize("seconds", [5, 300, 595])
def test_a_stopped_continuous_recording_names_its_folder_and_is_warned_about(tmp_path, monkeypatch, seconds):
    _stop_continuous_after(monkeypatch, seconds)
    with pytest.raises(SystemExit) as stop:
        main(CONTINUOUS_DRY_RUN + ["--out", str(tmp_path)])
    [folder] = (tmp_path / "sessions").iterdir()
    message = str(stop.value.code)
    assert "not complete" in message and "Delete its session folder" in message
    assert str(folder) in message
    # the session lasts more than 600 s when stopped 5 s before the end (warm-up and signal check),
    # but the recording itself does not
    report = validate_session(folder)
    [warning] = [f for f in report.findings if f.level == WARNING and f.field == "end_time_utc"]
    assert f"lasted {seconds:.1f} s from the end of the signal check" in warning.message


def test_a_continuous_recording_that_stops_before_its_folder_exists_says_so(tmp_path, monkeypatch):
    from gestura.app.collection import record_session as rs

    def no_receivers(*args, **kwargs):
        raise FlowError("No gain warm-up from rx1")
    monkeypatch.setattr(rs, "new_session", no_receivers)
    with pytest.raises(SystemExit, match="no session folder was written"):
        main(CONTINUOUS_DRY_RUN + ["--out", str(tmp_path)])


def test_notices_in_a_continuous_recording_do_not_mention_trials(tmp_path):
    notices = []
    source = ReaderSource(tmp_path, [ReceiverSpec("rx1", "B2", SERIAL)], LinkConfig(), notify=notices.append,
                          notice_hint="", resolver=lambda: {}, opener=None)
    source._on_event({"receiver_id": "rx1", "kind": "receiver_disconnected", "host_monotonic_ns": 5})
    assert notices == ["[rx1] receiver disconnected"]
