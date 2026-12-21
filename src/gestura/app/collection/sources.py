"""Where the recording flow gets receiver activity from.

The flow needs to know when each receiver restarted and when its records arrived on the host
monotonic clock, with their sender ids. ReaderSource takes this from real receivers through the
host reader (GES-69); SyntheticSource produces the same information without boards.
"""
import queue
from dataclasses import dataclass
from typing import Callable, Optional

from gestura.acquisition.metrics import SessionMetrics
from gestura.acquisition.reader.reader import CaptureSession

# Reader events that mean the gain warm-up of the receiver starts again (or is unknown).
RESTART_KINDS = ("receiver_restarted", "receiver_reconnected")
# Reader events the recorder should see during a session, to mark affected trials failed.
NOTICE_KINDS = ("receiver_disconnected", "receiver_reconnected", "receiver_restarted",
                "receiver_stalled", "receiver_resumed", "config_mismatch")


@dataclass(frozen=True)
class SourceEvent:
    receiver_id: str
    host_monotonic_ns: int
    kind: str  # "header" (receiver restarted or reconnected) or "record" (an accepted CSI record)
    sender_id: Optional[int] = None  # the record's sender id; None for a header


class SyntheticSource:
    """Fake receivers: a header row shortly after start, then records at a steady rate.

    Events are computed from the clock when poll() is called, so no thread is needed and
    tests with a fake clock are exact. Output is test data, never a participant recording.
    """

    def __init__(self, receiver_ids, clock, rate_hz=90.0, header_delay_s=0.35, silent=(), skip_ids=()):
        self.receiver_ids = list(receiver_ids)
        self.clock = clock
        self.period_ns = int(1e9 / rate_hz)
        self.header_delay_ns = int(header_delay_s * 1e9)
        self.silent = set(silent)  # receivers that never send, to test a missing receiver
        self.skip_ids = set(skip_ids)  # sender ids that are "lost", to test packet loss
        self._start_ns = None
        self._next = {}

    def start(self):
        self._start_ns = self.clock.monotonic_ns()
        header_ns = self._start_ns + self.header_delay_ns
        for rid in self.receiver_ids:
            self._next[rid] = ("header", header_ns, 0)

    def poll(self):
        """Return the events that happened since the previous poll, in time order."""
        now = self.clock.monotonic_ns()
        out = []
        for rid in self.receiver_ids:
            if rid in self.silent:
                continue
            kind, t, sender_id = self._next[rid]
            while t <= now:
                if kind == "header":
                    out.append(SourceEvent(rid, t, "header"))
                elif sender_id not in self.skip_ids:
                    out.append(SourceEvent(rid, t, "record", sender_id))
                kind, sender_id = "record", sender_id + 1
                t += self.period_ns
            self._next[rid] = (kind, t, sender_id)
        out.sort(key=lambda e: e.host_monotonic_ns)
        return out

    def stop(self):
        pass


class ReaderSource:
    """Real receivers through the host reader (GES-69), with the packet metrics of GES-70.

    The reader writes receivers/<receiver_id>.ndjson and events.ndjson into the session folder
    and calls back from its threads; the callbacks only queue events and update the metrics, so
    poll() runs in the flow's thread.

    A restart or reconnect is passed on as a "header" event: the gain warm-up starts again. When
    the port is opened without resetting the receiver (Windows, GES-69 board check) no header
    arrives at all; the flow then counts the warm-up from the start of the session.
    """

    def __init__(self, session_dir, specs, link, notify: Optional[Callable[[str], None]] = None,
                 notice_hint=" - mark the trial it affected as failed (f4 = other)", **reader_options):
        self.receiver_ids = [s.receiver_id for s in specs]
        self.metrics = SessionMetrics(self.receiver_ids)
        self.notify = notify
        self.notice_hint = notice_hint  # what the recorder should do; empty without trials
        self._queue = queue.SimpleQueue()
        self._capture = CaptureSession(session_dir, specs, link, on_record=self._on_record,
                                       on_event=self._on_event, **reader_options)
        self._start_ns = None
        self._stop_ns = None

    # -- reader callbacks (reader threads) ------------------------------------------------
    def _on_record(self, record):
        self.metrics.on_record(record)
        self._queue.put(SourceEvent(record["receiver_id"], record["host_monotonic_ns"], "record",
                                    record["id"]))

    def _on_event(self, event):
        self.metrics.on_event(event)
        kind = event.get("kind")
        if kind in RESTART_KINDS:
            self._queue.put(SourceEvent(event["receiver_id"], event["host_monotonic_ns"], "header"))
        if self.notify and kind in NOTICE_KINDS:
            hint = "" if kind in ("receiver_reconnected", "receiver_resumed") else self.notice_hint
            self.notify(f"[{event['receiver_id']}] {kind.replace('_', ' ')}{hint}")

    # -- source interface (flow thread) ---------------------------------------------------
    def check(self):
        """Every configured receiver connected exactly once; returns receiver_id -> port."""
        return self._capture.check_receivers()

    def start(self):
        self._start_ns = self._capture.clock.monotonic_ns()
        self._capture.start()

    def poll(self):
        out = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except queue.Empty:
                break
        out.sort(key=lambda e: e.host_monotonic_ns)
        return out

    def stop(self):
        if self._stop_ns is None:
            self._capture.stop()
            self._stop_ns = self._capture.clock.monotonic_ns()

    # -- results --------------------------------------------------------------------------
    def receivers_info(self):
        """receiver_id -> the port each receiver was read from at the start."""
        return {r["receiver_id"]: r["transport_port"] for r in self._capture.receivers_info()}

    def packet_metrics(self):
        """Final packet metrics: the rate over the whole capture, from start to stop."""
        interval_s = (self._stop_ns - self._start_ns) / 1e9
        return self.metrics.packet_metrics(interval_s=interval_s, provisional=False)
