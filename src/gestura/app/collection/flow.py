"""The scripted cued-trial recording flow (GES-71).

Order of a session (recording procedure GES-73, Section 5): wait for the gain warm-up of
every receiver, run the signal check, then play the trials. For each trial the tool shows the
class, beeps at the start and the end of the cue window and stores both times on the host
monotonic clock (used to match labels to packets) and in UTC (for people). Right after each
trial the recorder can mark it as failed.
"""
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from gestura.acquisition.metrics import ReceiverMetrics
from gestura.app.collection.session_files import FAILED_REASONS, TrialRecord, to_rfc3339


@dataclass
class FlowConfig:
    trial_s: float = 3.0            # cue window; slow wave lasts 2-3 s (GES-73 Section 3)
    lead_in_s: float = 2.0          # time to read the next class before the start beep
    rest_s: float = 2.0             # pause after a trial, before the next class is shown
    warmup_records: int = 100       # records after a header before the gain is fixed (GES-67)
    warmup_timeout_s: float = 30.0
    max_record_age_s: float = 1.0   # a start beep needs a record this recent from every receiver
    signal_check_s: float = 10.0
    min_packet_rate_hz: float = 80.0  # NFR-09
    max_loss_percent: float = 5.0     # NFR-09: loss must be below this value
    continuous_s: float = 600.0       # continuous recording: 10 minutes (GES-73 Section 4)
    progress_s: float = 60.0          # how often a continuous recording shows the time left


class RealClock:
    def monotonic_ns(self):
        return time.monotonic_ns()

    def utc_now(self):
        return datetime.now(timezone.utc)

    def sleep(self, seconds):
        time.sleep(seconds)


class FakeClock:
    """A clock for tests and fast dry runs: sleep() advances time instantly."""

    def __init__(self, start_utc=None):
        self._ns = 1_000_000_000
        self._utc0 = start_utc or datetime(2026, 11, 24, 9, 0, 0, tzinfo=timezone.utc)

    def monotonic_ns(self):
        return self._ns

    def utc_now(self):
        return self._utc0 + timedelta(microseconds=(self._ns - 1_000_000_000) // 1000)

    def sleep(self, seconds):
        self._ns += int(seconds * 1e9)


class FlowError(RuntimeError):
    pass


def _poll_into(source, log):
    events = source.poll()
    log.extend(events)
    return events


def records_since_restart(log, receiver_id, enough):
    """Records of a receiver since its last header in the log, counted up to `enough`.

    Without a header the count starts at the beginning of the session.
    """
    n = 0
    for e in reversed(log):
        if e.receiver_id != receiver_id:
            continue
        if e.kind == "header":
            break
        n += 1
        if n >= enough:
            break
    return n


def is_warmed_up(source, cfg, log):
    return all(records_since_restart(log, rid, cfg.warmup_records) >= cfg.warmup_records
               for rid in source.receiver_ids)


def _last_record_ns(log, receiver_id):
    for e in reversed(log):
        if e.receiver_id == receiver_id and e.kind == "record":
            return e.host_monotonic_ns
    return None


def silent_receivers(source, clock, cfg, log):
    """Receivers without a record in the last `max_record_age_s` (disconnected, or reader stopped)."""
    now = clock.monotonic_ns()
    limit = int(cfg.max_record_age_s * 1e9)
    out = []
    for rid in source.receiver_ids:
        last = _last_record_ns(log, rid)
        if last is None or now - last > limit:
            out.append(rid)
    return out


def wait_for_records(source, clock, cfg, log, poll_s=0.1):
    """Wait until every receiver delivers records again; stop the session after the timeout."""
    deadline = clock.monotonic_ns() + int(cfg.warmup_timeout_s * 1e9)
    while True:
        _poll_into(source, log)
        silent = silent_receivers(source, clock, cfg, log)
        if not silent:
            return
        if clock.monotonic_ns() >= deadline:
            raise FlowError(f"No packets from {', '.join(silent)} for {cfg.warmup_timeout_s:g} s. "
                            "Check the receiver cable and the sender; what was recorded so far is kept.")
        clock.sleep(poll_s)


def wait_for_warmup(source, clock, cfg, log, poll_s=0.1):
    """Wait until every receiver has sent `warmup_records` records since its last restart.

    The count starts at the beginning of the session and starts again at every header (receiver
    restart or reconnect). When opening the port does not reset the receiver (Windows, GES-69
    board check), no header arrives: the receiver was already running, and after 100 records seen
    by the host its gain is fixed in any case (contract Section 1: fixed from the 100th packet
    after boot). Records already in `log` count, so a wait during the trials resumes the count.
    """
    deadline = clock.monotonic_ns() + int(cfg.warmup_timeout_s * 1e9)
    while True:
        _poll_into(source, log)
        if is_warmed_up(source, cfg, log):
            return
        if clock.monotonic_ns() >= deadline:
            missing = [f"{rid} ({records_since_restart(log, rid, cfg.warmup_records)} records)"
                       for rid in source.receiver_ids
                       if records_since_restart(log, rid, cfg.warmup_records) < cfg.warmup_records]
            raise FlowError(f"No gain warm-up from {', '.join(missing)} within {cfg.warmup_timeout_s:g} s. "
                            "Check that the sender is powered and the receiver is connected.")
        clock.sleep(poll_s)


def run_signal_check(source, clock, cfg, log):
    """Count records per receiver over the check interval and compare with NFR-09.

    Passes when every receiver is connected, delivers at least `min_packet_rate_hz` and loses
    less than `max_loss_percent` of the sender ids in the interval (GES-70 method).
    """
    time_utc = clock.utc_now()
    _poll_into(source, log)
    t0 = clock.monotonic_ns()
    clock.sleep(cfg.signal_check_s)
    t1 = clock.monotonic_ns()
    events = _poll_into(source, log)
    interval_s = (t1 - t0) / 1e9
    receivers = {}
    for rid in source.receiver_ids:
        window = [e for e in events
                  if e.receiver_id == rid and e.kind == "record" and t0 < e.host_monotonic_ns <= t1]
        metrics = ReceiverMetrics(rid)
        for e in window:
            if e.sender_id is not None:
                metrics.add_record(e.sender_id, e.host_monotonic_ns)
        loss = metrics.summary(interval_s)["estimated_loss_percent"]
        receivers[rid] = {"connected": bool(window), "packet_rate_hz": round(len(window) / interval_s, 1),
                          "estimated_loss_percent": loss}
    passed = all(r["connected"] and r["packet_rate_hz"] >= cfg.min_packet_rate_hz
                 and r["estimated_loss_percent"] is not None
                 and r["estimated_loss_percent"] < cfg.max_loss_percent for r in receivers.values())
    return {"time_utc": to_rfc3339(time_utc), "interval_s": cfg.signal_check_s, "passed": passed,
            "receivers": receivers}


def run_trials(plan, session_id, source, clock, ui, beep, cfg, log, on_trial=None):
    """Play the planned trials and return one TrialRecord per trial.

    Right before each start beep the gain warm-up is checked again: a receiver that restarted or
    reconnected during the session (it boots again when its USB cable is plugged back) first
    sends `warmup_records` records, so no cue window holds packets from before its gain is fixed.
    Before that, every receiver must have sent a record in the last `max_record_age_s`: a
    disconnected receiver, or a reader thread that stopped, holds the next trial and, after
    `warmup_timeout_s`, stops the session instead of recording trials without packets.
    """
    done = []
    for i, planned in enumerate(plan, start=1):
        ui.show_next(i, len(plan), planned.class_label)
        clock.sleep(cfg.lead_in_s)
        _poll_into(source, log)
        silent = silent_receivers(source, clock, cfg, log)
        if silent:
            ui.show(f"  No packets from {', '.join(silent)}: waiting for them, the start beep follows ...")
            wait_for_records(source, clock, cfg, log)
        if not is_warmed_up(source, cfg, log):
            ui.show("  A receiver restarted: waiting for its gain warm-up, the start beep follows ...")
            wait_for_warmup(source, clock, cfg, log)

        start_utc, start_ns = clock.utc_now(), clock.monotonic_ns()
        beep(1000, 150)                       # start cue
        clock.sleep(cfg.trial_s - (clock.monotonic_ns() - start_ns) / 1e9)
        end_utc, end_ns = clock.utc_now(), clock.monotonic_ns()
        beep(500, 150)                        # end cue
        _poll_into(source, log)

        failed, reason = ui.ask_failed(planned)
        record = TrialRecord(session_id, planned.trial_id, planned.class_label,
                             to_rfc3339(start_utc), to_rfc3339(end_utc), start_ns, end_ns,
                             failed, reason if failed else "")
        done.append(record)
        if on_trial:
            on_trial(done)
        clock.sleep(cfg.rest_s)
        _poll_into(source, log)  # packets after the end cue show that the window was fully captured
    return done


def run_continuous(source, clock, ui, beep, cfg, log, poll_s=0.1):
    """Record `continuous_s` of everyday activity without trials or cues; return the seconds recorded.

    The only beep is at the end. A receiver that stops sending is shown to the recorder and the
    recording goes on when its packets return; after `warmup_timeout_s` without packets the
    recording stops with a FlowError, because the rest would hold no data.
    """
    start_ns = clock.monotonic_ns()
    end_ns = start_ns + int(cfg.continuous_s * 1e9)
    next_progress_ns = start_ns + int(cfg.progress_s * 1e9)
    while True:
        _poll_into(source, log)
        now = clock.monotonic_ns()
        if now >= end_ns:
            break
        silent = silent_receivers(source, clock, cfg, log)
        if silent:
            ui.show(f"  No packets from {', '.join(silent)}: check the cable and the sender ...")
            wait_for_records(source, clock, cfg, log)
            ui.show("  Packets arrive again, the recording goes on.")
            continue
        if now >= next_progress_ns:
            ui.show(f"  {(now - start_ns) / 60e9:.0f} of {cfg.continuous_s / 60:g} minutes recorded")
            next_progress_ns += int(cfg.progress_s * 1e9)
        clock.sleep(min(poll_s, (end_ns - now) / 1e9))
    recorded_s = (clock.monotonic_ns() - start_ns) / 1e9
    beep(500, 600)  # everyday activity can stop now
    return recorded_s


class ConsoleUI:
    LABELS = {"push": "PUSH", "slow_wave": "SLOW WAVE", "fast_wave": "FAST WAVE",
              "no_gesture": "NO GESTURE"}

    def show(self, text):
        print(text, flush=True)

    def show_next(self, i, n, class_label):
        print(f"\nTrial {i}/{n}:  {self.LABELS[class_label]}   (start beep, then {class_label})", flush=True)

    def ask_failed(self, planned):
        """Only an empty answer means OK; anything unclear is asked again, never taken as OK."""
        n = len(FAILED_REASONS)
        while True:
            answer = input(f"  Enter = OK, f or f1-f{n} = failed: ").strip().lower()
            if answer == "":
                return False, ""
            if answer == "f":
                return True, self._ask_reason()
            if len(answer) == 2 and answer[0] == "f" and answer[1].isdigit() and 1 <= int(answer[1]) <= n:
                return True, FAILED_REASONS[int(answer[1]) - 1]
            print(f"  Not understood: {answer!r}. Press Enter for OK, or type f, f1 ... f{n}.")

    def _ask_reason(self):
        for i, reason in enumerate(FAILED_REASONS, start=1):
            print(f"    {i}) {reason}")
        while True:
            choice = input("  Reason: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(FAILED_REASONS):
                return FAILED_REASONS[int(choice) - 1]
            print(f"  Type a number from 1 to {len(FAILED_REASONS)}.")


class AutoUI:
    """Answers without a person: used by tests and by the automatic dry run."""

    def __init__(self, failed=None, quiet=True):
        self.failed = failed or {}  # trial_id -> reason
        self.quiet = quiet

    def show(self, text):
        if not self.quiet:
            print(text)

    def show_next(self, i, n, class_label):
        if not self.quiet:
            print(f"Trial {i}/{n}: {class_label}")

    def ask_failed(self, planned):
        reason = self.failed.get(planned.trial_id)
        return (True, reason) if reason else (False, "")
