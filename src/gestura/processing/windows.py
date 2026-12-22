"""Turn recorded sessions into labeled windows of CSI amplitude (GES-87).

One shared step for every recognizer (threshold reference GES-88, from-scratch model GES-89,
pre-trained model GES-92), so that all of them are trained and tested on the same input.

For each trial of a session:

1. The packets inside the trial's cue window are selected by `host_monotonic_ns`
   (contract Section 3, `trials.csv`).
2. Inside the window the packets are put in order by the sender's `id`, not by the host time:
   the reader gives one host timestamp to all lines read in one chunk, so the host time is a
   coarse clock, while the sender sends ids at a steady rate (contract Section 1).
3. The amplitude of the 52 used LLTF subcarriers (-26..-1, 1..26) is resampled on the id axis
   to a fixed rate (default 50 Hz). The window has the configured length, not the measured one:
   the flow stops the cue after a sleep that can wake a few ms late, so a cue window lasts for
   example 3.011 s; the window is its first `cue_s` = 3 s, always 150 steps. Missing ids are
   filled by linear interpolation.
4. Optional (`per_packet_gain`): each packet is divided by its mean over the subcarriers, which
   removes the level that changes from packet to packet for all subcarriers together. This is
   done on the records, before step 3.
5. Each subcarrier is divided by its mean over the window (`relative`), which removes the fixed
   gain of the room and the board distance. The z-score with training statistics is a separate
   step (normalize.py).

Steps 4 and 5 keep the amplitude positive (around 1). Which form each recognizer takes is in
README.md, "Which form each recognizer takes".

Windows that cannot be trusted are left out and reported with a reason (`SKIP_REASONS`).
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Subcarrier k of the LLTF block is at slot k for 0..31 and at slot 64 + k for -32..-1
# (contract Section 1, "CSI data layout"). Slots 0 (DC) and 27..37 (guard) are always zero.
SUBCARRIERS = tuple(range(-26, 0)) + tuple(range(1, 27))
LLTF_SLOTS = np.array([64 + k if k < 0 else k for k in SUBCARRIERS])
PLUS_ONE = SUBCARRIERS.index(1)  # slot 1: inside the first four bytes when first_word is 1
WARMUP_RECORDS = 100             # contract Section 1: gain fixed from the 100th packet after boot
CUE_S = 3.0                      # cue window of the recording flow (GES-71)
SHORT_CUE_S = 0.05               # a cue window this much shorter than cue_s is left out
RESTART_KINDS = ("receiver_restarted", "receiver_reconnected")

SKIP_REASONS = {
    "failed_trial": "the recorder marked the trial as failed",
    "no_packets": "a receiver has no packet in the window",
    "missing_ids": "more than `max_missing_fraction` of the expected sender ids are missing",
    "warm_up": "the window holds gain warm-up records (first 100 after a restart or reconnect)",
    "sender_restart": "the sender ids go back inside the window (sender restarted)",
    "short_cue": "the cue window is more than 50 ms shorter than the configured `cue_s`",
}


@dataclass(frozen=True)
class WindowConfig:
    rate_hz: float = 50.0                  # output samples per second
    cue_s: float = CUE_S                   # nominal cue window of the recording flow
    length_s: Optional[float] = None       # None: one window per trial, the first cue_s seconds
    step_s: Optional[float] = None         # with length_s: start-to-start distance (sliding)
    max_missing_fraction: float = 0.2
    per_packet_gain: bool = False          # divide each packet by its mean over the subcarriers
    relative: bool = True                  # divide each subcarrier by its mean in the window

    def steps(self, duration_s):
        return int(round(duration_s * self.rate_hz))

    @property
    def window_s(self):
        return self.length_s if self.length_s is not None else self.cue_s

    @property
    def n_steps(self):
        """Time steps of every window: fixed by the settings, never by a measured duration."""
        return self.steps(self.window_s)

    def value_key(self):
        """The settings that change the values and the size of a window (checked by Normalizer).

        Where the windows start (`length_s` versus `step_s`) and which windows are left out do
        not change the values, so sliding windows of the training length fit the same statistics.
        """
        return {"rate_hz": self.rate_hz, "n_steps": self.n_steps,
                "per_packet_gain": self.per_packet_gain, "relative": self.relative}


@dataclass
class ReceiverStream:
    """The accepted records of one receiver, in file order."""
    receiver_id: str
    ids: np.ndarray            # sender id, int64
    host_ns: np.ndarray        # host_monotonic_ns, int64
    amplitude: np.ndarray      # (records, 52) float32, subcarriers in SUBCARRIERS order
    warm_up: np.ndarray        # bool: record is one of the first 100 after the start or a restart
    id_rate_hz: float          # sender ids per second over the session


@dataclass
class Session:
    path: str
    session_id: str
    meta: dict                 # session.json
    trials: list               # rows of trials.csv as dicts
    receivers: dict            # receiver_id -> ReceiverStream, in session.json order


@dataclass
class Windows:
    """Labeled windows. X has shape (windows, receivers, time steps, subcarriers)."""
    X: np.ndarray
    session_id: np.ndarray
    trial_id: np.ndarray
    class_label: np.ndarray
    start_ns: np.ndarray       # window start on the host monotonic clock
    receiver_ids: tuple
    rate_hz: float
    subcarriers: tuple = SUBCARRIERS
    skipped: list = field(default_factory=list)  # {"session_id", "trial_id", "reason"}
    config: Optional[WindowConfig] = None        # the settings the windows were made with

    def __len__(self):
        return len(self.X)

    def select(self, mask):
        """The windows where `mask` is true (skipped list kept as is)."""
        mask = np.asarray(mask, dtype=bool)
        return Windows(self.X[mask], self.session_id[mask], self.trial_id[mask],
                       self.class_label[mask], self.start_ns[mask], self.receiver_ids,
                       self.rate_hz, self.subcarriers, list(self.skipped), self.config)

    def of_sessions(self, session_ids):
        return self.select(np.isin(self.session_id, list(session_ids)))

    @staticmethod
    def concat(parts):
        parts = list(parts)
        if not parts:
            raise ValueError("no windows to join")
        first = parts[0]
        for p in parts[1:]:
            if p.receiver_ids != first.receiver_ids or p.rate_hz != first.rate_hz \
                    or p.X.shape[2:] != first.X.shape[2:] or p.config != first.config:
                raise ValueError("windows with different receivers, rate, shape or settings "
                                 "cannot be joined")
        return Windows(np.concatenate([p.X for p in parts]),
                       np.concatenate([p.session_id for p in parts]),
                       np.concatenate([p.trial_id for p in parts]),
                       np.concatenate([p.class_label for p in parts]),
                       np.concatenate([p.start_ns for p in parts]),
                       first.receiver_ids, first.rate_hz, first.subcarriers,
                       [s for p in parts for s in p.skipped], first.config)


# -- loading --------------------------------------------------------------------------------
def amplitude(data, first_word=0):
    """Amplitude of the 52 used LLTF subcarriers from one record's `data` ([imag, real] pairs)."""
    iq = np.asarray(data[:128], dtype=np.float32).reshape(64, 2)
    amp = np.hypot(iq[LLTF_SLOTS, 0], iq[LLTF_SLOTS, 1])
    if first_word:  # the first four bytes (slots 0 and 1) are invalid: take subcarrier +2
        amp[PLUS_ONE] = amp[PLUS_ONE + 1]
    return amp


def _read_ndjson(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _warm_up_mask(host_ns, restarts_ns):
    """First WARMUP_RECORDS records of the stream and after each restart or reconnect."""
    mask = np.zeros(len(host_ns), dtype=bool)
    mask[:WARMUP_RECORDS] = True
    for t in restarts_ns:
        first = int(np.searchsorted(host_ns, t, side="right"))
        mask[first:first + WARMUP_RECORDS] = True
    return mask


def _id_rate(ids, host_ns):
    """Sender ids per second, from the longest stretch without a sender restart."""
    if len(ids) < 2:
        return float("nan")
    cuts = np.flatnonzero(np.diff(ids) <= 0) + 1
    runs = np.split(np.arange(len(ids)), cuts)
    run = max(runs, key=lambda r: host_ns[r[-1]] - host_ns[r[0]])
    span_s = (host_ns[run[-1]] - host_ns[run[0]]) / 1e9
    return float((ids[run[-1]] - ids[run[0]]) / span_s) if span_s > 0 else float("nan")


def load_session(path):
    """Read session.json, trials.csv, receivers/*.ndjson and events.ndjson of one session."""
    with open(os.path.join(path, "session.json"), encoding="utf-8") as f:
        meta = json.load(f)
    trials_path = os.path.join(path, "trials.csv")
    trials = []  # a continuous recording has no trials.csv (contract Section 3): no windows
    if os.path.exists(trials_path):
        with open(trials_path, encoding="utf-8", newline="") as f:
            trials = list(csv.DictReader(f))
    events_path = os.path.join(path, "events.ndjson")
    events = _read_ndjson(events_path) if os.path.exists(events_path) else []
    receivers = {}
    for r in meta["receivers"]:
        rid = r["receiver_id"]
        stream_path = os.path.join(path, "receivers", f"{rid}.ndjson")
        if not os.path.exists(stream_path):
            raise FileNotFoundError(f"{stream_path}: no stream file for receiver {rid} "
                                    "(a dry run has none)")
        records = _read_ndjson(stream_path)
        host_ns = np.array([rec["host_monotonic_ns"] for rec in records], dtype=np.int64)
        ids = np.array([rec["id"] for rec in records], dtype=np.int64)
        amp = np.array([amplitude(rec["data"], rec.get("first_word", 0)) for rec in records],
                       dtype=np.float32).reshape(-1, len(SUBCARRIERS))
        restarts = sorted(e["host_monotonic_ns"] for e in events
                          if e.get("receiver_id") == rid and e.get("kind") in RESTART_KINDS)
        receivers[rid] = ReceiverStream(rid, ids, host_ns, amp, _warm_up_mask(host_ns, restarts),
                                        _id_rate(ids, host_ns))
    return Session(path, meta["session_id"], meta, trials, receivers)


def session_dirs(path):
    """A session folder, a `sessions` folder or a dataset root -> session folders, sorted."""
    if os.path.exists(os.path.join(path, "session.json")):
        return [path]
    base = os.path.join(path, "sessions") if os.path.isdir(os.path.join(path, "sessions")) else path
    return sorted(os.path.join(base, d) for d in os.listdir(base)
                  if os.path.exists(os.path.join(base, d, "session.json")))


# -- windows --------------------------------------------------------------------------------
def _segments(start_ns, end_ns, cfg):
    if cfg.length_s is None:
        return [(start_ns, start_ns + int(cfg.cue_s * 1e9))]
    length, step = int(cfg.length_s * 1e9), int((cfg.step_s or cfg.length_s) * 1e9)
    return [(t, t + length) for t in range(start_ns, end_ns - length + 1, step)]


def _window(stream, start_ns, end_ns, cfg):
    """(steps, 52) amplitude for one receiver, or a skip reason."""
    inside = (stream.host_ns >= start_ns) & (stream.host_ns < end_ns)
    if not inside.any():
        return None, "no_packets"
    if stream.warm_up[inside].any():
        return None, "warm_up"
    ids, host_ns, amp = stream.ids[inside], stream.host_ns[inside], stream.amplitude[inside]
    if (np.diff(ids) < 0).any():
        return None, "sender_restart"
    ids, first = np.unique(ids, return_index=True)  # a duplicate id keeps its first record
    host_ns, amp = host_ns[first], amp[first]
    if cfg.per_packet_gain:
        amp = amp / np.maximum(amp.mean(axis=1, keepdims=True), 1e-6)

    duration_s = (end_ns - start_ns) / 1e9
    expected = stream.id_rate_hz * duration_s
    if not np.isfinite(expected) or len(ids) < (1 - cfg.max_missing_fraction) * expected:
        return None, "missing_ids"

    # The id that belongs to the window start: every record says id - rate * (t - start); the
    # median of these is robust to the coarse host timestamps.
    id_at_start = float(np.median(ids - stream.id_rate_hz * (host_ns - start_ns) / 1e9))
    steps = cfg.n_steps
    target = id_at_start + stream.id_rate_hz * np.arange(steps) / cfg.rate_hz
    out = np.empty((steps, amp.shape[1]), dtype=np.float32)
    for s in range(amp.shape[1]):
        out[:, s] = np.interp(target, ids, amp[:, s])
    if cfg.relative:
        out /= np.maximum(out.mean(axis=0, keepdims=True), 1e-6)
    return out, None


def window_at(session, start_ns, end_ns, cfg=WindowConfig()):
    """One window of all receivers over [start_ns, end_ns) on the host monotonic clock.

    Returns (amplitude of shape (receivers, steps, subcarriers), None), or (None, reason) with a
    reason of SKIP_REASONS when a receiver's part cannot be trusted. The same steps as
    make_windows, for any time span, not only a cue window: the replay of a recorded session
    (runtime/replay.py, GES-102) slides it over the whole session.
    """
    per_rx = []
    for stream in session.receivers.values():
        w, reason = _window(stream, start_ns, end_ns, cfg)
        if reason:
            return None, reason
        per_rx.append(w)
    return np.stack(per_rx), None


def make_windows(session, cfg=WindowConfig()):
    """Labeled windows of one session; failed trials and untrustworthy windows are left out."""
    rids = tuple(session.receivers)
    xs, sids, tids, labels, starts, skipped = [], [], [], [], [], []
    for t in session.trials:
        tid = int(t["trial_id"])
        if t["failed"].strip().lower() == "true":
            skipped.append({"session_id": session.session_id, "trial_id": tid, "reason": "failed_trial"})
            continue
        cue_start, cue_end = int(t["cue_start_monotonic_ns"]), int(t["cue_end_monotonic_ns"])
        if (cue_end - cue_start) / 1e9 < cfg.cue_s - SHORT_CUE_S:
            skipped.append({"session_id": session.session_id, "trial_id": tid, "reason": "short_cue"})
            continue
        for a, b in _segments(cue_start, cue_end, cfg):
            x, reason = window_at(session, a, b, cfg)
            if reason:
                skipped.append({"session_id": session.session_id, "trial_id": tid, "reason": reason})
                continue
            xs.append(x)
            sids.append(session.session_id)
            tids.append(tid)
            labels.append(t["class_label"])
            starts.append(a)
    shape = (0, len(rids), cfg.n_steps, len(SUBCARRIERS))
    X = np.stack(xs).astype(np.float32) if xs else np.zeros(shape, dtype=np.float32)
    return Windows(X, np.array(sids, dtype=object), np.array(tids, dtype=np.int64),
                   np.array(labels, dtype=object), np.array(starts, dtype=np.int64), rids,
                   cfg.rate_hz, SUBCARRIERS, skipped, cfg)


def load_windows(paths, cfg=WindowConfig()):
    """Windows of every session under `paths` (session folders, sessions folders or roots)."""
    dirs = [d for p in ([paths] if isinstance(paths, (str, os.PathLike)) else paths)
            for d in session_dirs(os.fspath(p))]
    return Windows.concat(make_windows(load_session(d), cfg) for d in dirs)
