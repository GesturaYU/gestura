import argparse
import csv
import json
import os
import random

import pytest

from gestura.app.collection.alignment import check_alignment, packet_gaps
from gestura.app.collection.flow import (AutoUI, FakeClock, FlowConfig, FlowError,
                                         run_signal_check, run_continuous, run_trials, wait_for_warmup)
from gestura.app.collection.record_session import record
from gestura.app.collection.session_files import TRIALS_COLUMNS
from gestura.app.collection.sources import SourceEvent, SyntheticSource
from gestura.app.collection.trial_plan import make_trial_plan


def _args(out):
    return argparse.Namespace(participant="P2", recorder="P1", room="R3", room_type="residential",
                              room_role="dataset", layout="two_tables_open_line", other_people=1, recorder_in_room=True, out=str(out),
                              session_type="cued_trials")


def _run(tmp_path, failed=None):
    clock = FakeClock()
    beeps = []
    plan = make_trial_plan(random.Random(5))
    return clock, beeps, record(_args(tmp_path), clock, AutoUI(failed=failed),
                                lambda f, ms: beeps.append(f), FlowConfig(), plan=plan)


def test_dry_run_writes_all_trials_and_lines_up(tmp_path):
    _, beeps, (folder, session, trials, log) = _run(tmp_path)
    assert len(trials) == 50
    assert {t.class_label for t in trials} == {"push", "slow_wave", "fast_wave", "no_gesture"}
    assert len(beeps) == 100  # a start and an end beep per trial
    assert check_alignment(trials, log, ["rx1"], 90.0) == []

    with open(os.path.join(folder, "trials.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == TRIALS_COLUMNS and len(rows) == 51
    assert all(r[0] == session["session_id"] for r in rows[1:])

    with open(os.path.join(folder, "session.json"), encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["signal_check"]["passed"] is True
    assert saved["end_time_utc"] is not None
    assert saved["collection_tool_version"].startswith("dry-run")


def test_every_window_is_three_seconds(tmp_path):
    _, _, (_, _, trials, _) = _run(tmp_path)
    assert all(t.cue_end_monotonic_ns - t.cue_start_monotonic_ns == 3_000_000_000 for t in trials)


def test_failed_trials_are_kept_with_their_reason(tmp_path):
    _, _, (_, _, trials, _) = _run(tmp_path, failed={4: "wrong_gesture"})
    assert [(t.trial_id, t.failed_reason) for t in trials if t.failed] == [(4, "wrong_gesture")]
    assert len(trials) == 50


def test_trials_start_only_after_the_warm_up(tmp_path):
    _, _, (_, _, trials, log) = _run(tmp_path)
    header = next(e.host_monotonic_ns for e in log if e.kind == "header")
    records = [e.host_monotonic_ns for e in log if e.kind == "record"]
    hundredth = sorted(x for x in records if x > header)[99]
    assert trials[0].cue_start_monotonic_ns > hundredth


def test_signal_check_fails_below_80_packets_per_second():
    clock = FakeClock()
    source = SyntheticSource(["rx1"], clock, rate_hz=50.0)
    source.start()
    log = []
    wait_for_warmup(source, clock, FlowConfig(), log)
    result = run_signal_check(source, clock, FlowConfig(), log)
    assert result["passed"] is False
    assert result["receivers"]["rx1"]["packet_rate_hz"] == pytest.approx(50.0, abs=0.2)


def test_signal_check_fails_at_five_percent_loss_or_more():
    clock = FakeClock()
    source = SyntheticSource(["rx1"], clock, rate_hz=90.0, skip_ids=range(0, 100_000, 20))  # 5 % lost
    source.start()
    log = []
    wait_for_warmup(source, clock, FlowConfig(), log)
    result = run_signal_check(source, clock, FlowConfig(), log)
    assert result["receivers"]["rx1"]["packet_rate_hz"] >= 80
    assert result["receivers"]["rx1"]["estimated_loss_percent"] == pytest.approx(5.0, abs=0.6)
    assert result["passed"] is False


def test_warm_up_starts_again_after_a_header():
    clock = FakeClock()
    source = SyntheticSource(["rx1"], clock)
    source.start()
    log = []
    wait_for_warmup(source, clock, FlowConfig(), log)
    header = next(e.host_monotonic_ns for e in log if e.kind == "header")
    assert sum(1 for e in log if e.kind == "record" and e.host_monotonic_ns > header) >= 100


class RestartingSource(SyntheticSource):
    """A receiver that restarts once at `restart_ns` (e.g. its USB cable plugged back in)."""

    def __init__(self, *args, restart_ns, **kwargs):
        super().__init__(*args, **kwargs)
        self.restart_ns = restart_ns

    def poll(self):
        out = super().poll()
        if self.restart_ns is not None and self.clock.monotonic_ns() >= self.restart_ns:
            out = sorted(out + [SourceEvent("rx1", self.restart_ns, "header")],
                         key=lambda e: e.host_monotonic_ns)
            self.restart_ns = None
        return out


class ShowUI(AutoUI):
    def __init__(self):
        super().__init__()
        self.shown = []

    def show(self, text):
        self.shown.append(text)


def _trials_with_restart(restart_after_s):
    clock = FakeClock()
    source = RestartingSource(["rx1"], clock, restart_ns=None)
    source.start()
    log, ui = [], ShowUI()
    wait_for_warmup(source, clock, FlowConfig(), log)
    source.restart_ns = clock.monotonic_ns() + int(restart_after_s * 1e9)
    restart_ns = source.restart_ns
    plan = make_trial_plan(random.Random(5), counts={"push": 1, "slow_wave": 1, "fast_wave": 0, "no_gesture": 0})
    trials = run_trials(plan, "S1", source, clock, ui, lambda f, ms: None, FlowConfig(), log)
    return trials, log, ui, restart_ns


def test_a_restart_during_the_lead_in_delays_the_start_beep_until_the_warm_up():
    trials, log, ui, restart_ns = _trials_with_restart(1.5)  # 0.5 s before the start beep
    after = sorted(e.host_monotonic_ns for e in log if e.kind == "record" and e.host_monotonic_ns > restart_ns)
    assert trials[0].cue_start_monotonic_ns > after[99]
    assert any("restarted" in text for text in ui.shown)
    assert trials[0].cue_end_monotonic_ns - trials[0].cue_start_monotonic_ns == 3_000_000_000


def test_without_a_restart_the_start_beep_is_not_delayed():
    trials, _, ui, _ = _trials_with_restart(1000)
    assert ui.shown == []
    assert trials[1].cue_start_monotonic_ns - trials[0].cue_start_monotonic_ns == 7_000_000_000


def test_a_silent_receiver_stops_the_session_before_any_trial():
    clock = FakeClock()
    source = SyntheticSource(["rx1", "rx2"], clock, silent={"rx2"})
    source.start()
    with pytest.raises(FlowError, match="rx2"):
        wait_for_warmup(source, clock, FlowConfig(warmup_timeout_s=5), [])


def test_alignment_check_reports_a_gap_in_packets():
    clock = FakeClock()
    source = SyntheticSource(["rx1"], clock)
    source.start()
    clock.sleep(5)
    log = source.poll()
    from gestura.app.collection.session_files import TrialRecord
    late = TrialRecord("S1", 1, "push", "", "", 9_000_000_000, 12_000_000_000)
    assert check_alignment([late], log, ["rx1"], 90.0) != []
    marked = TrialRecord("S1", 1, "push", "", "", 9_000_000_000, 12_000_000_000, True, "other")
    assert check_alignment([marked], log, ["rx1"], 90.0) == []  # a failed trial is not used


class GapSource(SyntheticSource):
    """Records stop between `gap_from_ns` and `gap_to_ns` (None: never come back, reader stopped)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gap_from_ns = self.gap_to_ns = None

    def poll(self):
        def kept(e):
            return not (e.kind == "record" and self.gap_from_ns is not None
                        and e.host_monotonic_ns >= self.gap_from_ns
                        and (self.gap_to_ns is None or e.host_monotonic_ns < self.gap_to_ns))
        return [e for e in super().poll() if kept(e)]


def _trials_with_gap(gap_from_s, gap_s):
    clock = FakeClock()
    source = GapSource(["rx1"], clock)
    source.start()
    log, ui = [], ShowUI()
    wait_for_warmup(source, clock, FlowConfig(), log)
    now = clock.monotonic_ns()
    source.gap_from_ns = now + int(gap_from_s * 1e9)
    source.gap_to_ns = None if gap_s is None else source.gap_from_ns + int(gap_s * 1e9)
    plan = make_trial_plan(random.Random(5), counts={"push": 1, "slow_wave": 1, "fast_wave": 0, "no_gesture": 0})
    return run_trials(plan, "S1", source, clock, ui, lambda f, ms: None, FlowConfig(), log), ui, source


def test_the_start_beep_waits_while_a_receiver_sends_nothing():
    trials, ui, source = _trials_with_gap(4.0, 6.0)  # during trial 1, until 3 s into the next lead-in
    assert trials[1].cue_start_monotonic_ns >= source.gap_to_ns
    assert any("No packets from rx1" in text for text in ui.shown)


def test_a_reader_that_stops_ends_the_session_instead_of_running_empty_trials():
    with pytest.raises(FlowError, match="No packets from rx1"):
        _trials_with_gap(4.0, None)


# -- continuous recording (10 minutes, no trials) ------------------------------------------------
def _continuous(gap_from_s=None, gap_s=None):
    clock = FakeClock()
    source = GapSource(["rx1"], clock)
    source.start()
    log, ui, beeps = [], ShowUI(), []
    wait_for_warmup(source, clock, FlowConfig(), log)
    start = clock.monotonic_ns()
    if gap_from_s is not None:
        source.gap_from_ns = start + int(gap_from_s * 1e9)
        source.gap_to_ns = None if gap_s is None else source.gap_from_ns + int(gap_s * 1e9)
    recorded_s = run_continuous(source, clock, ui, lambda f, ms: beeps.append(clock.monotonic_ns() - start),
                                FlowConfig(), log)
    return recorded_s, log, ui, beeps


def test_a_continuous_recording_lasts_ten_minutes_with_one_beep_at_the_end():
    recorded_s, log, ui, beeps = _continuous()
    assert recorded_s == pytest.approx(600, abs=0.2)
    assert len(beeps) == 1 and beeps[0] >= 600 * 10**9
    assert sum(e.kind == "record" for e in log) >= 600 * 90
    assert len(ui.shown) == 9 and "1 of 10 minutes" in ui.shown[0]
    assert packet_gaps(log, ["rx1"]) == {"rx1": []}


def test_a_continuous_recording_goes_on_after_a_short_pause_and_reports_it():
    recorded_s, log, ui, _ = _continuous(gap_from_s=100, gap_s=8)
    assert recorded_s == pytest.approx(600, abs=0.2)
    assert any("No packets from rx1" in text for text in ui.shown)
    assert any("arrive again" in text for text in ui.shown)
    [gap] = packet_gaps(log, ["rx1"])["rx1"]
    assert gap == pytest.approx(8, abs=0.1)


def test_a_continuous_recording_stops_when_the_packets_do_not_come_back():
    with pytest.raises(FlowError, match="No packets from rx1 for 30 s"):
        _continuous(gap_from_s=100)
