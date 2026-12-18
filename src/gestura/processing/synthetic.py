"""Write a small synthetic session in the contract layout, for tests and for model code (GES-87).

The files have the shape of a real session (contract 1.0.0: session.json, trials.csv,
receivers/<receiver_id>.ndjson, events.ndjson) and pass the session validator (GES-72). Records
go through the GES-69 wire parser, as in the host reader. The reader's chunked host timestamps
are imitated: a few consecutive records share one host time.

The CSI is made up. During a gesture's cue window the amplitude is modulated per class: push is
one short movement (a single 0.8 s bump), slow wave 1.5 Hz and fast wave 3 Hz over the window, no
gesture none. Each subcarrier gets its own phase, because a body changes the subcarriers
differently. `gain_jitter` adds a level that changes from packet to packet for all subcarriers
together, as measured in the GES-80 session.

This is enough to run code end to end (loading, windows, a recognizer's training loop), but the
classes are far easier to tell apart than real gestures: never report a recognizer's accuracy
on synthetic sessions. Test data only, never a participant recording.

The session files are written with the collection tool's writer (app.collection.session_files),
so that they follow the contract exactly; this module is a test helper, not part of the
processing step, and windows.py and normalize.py do not import it.

    from gestura.processing.synthetic import make_synthetic_session
    folder = make_synthetic_session(tmp_path)
"""
from __future__ import annotations

import inspect
import json
import math
import os
import random
from datetime import datetime, timedelta, timezone

from gestura.acquisition.metrics import SessionMetrics
from gestura.acquisition.reader import wire
from gestura.app.collection.session_files import (TrialRecord, new_session, session_dir, to_rfc3339,
                                                  write_session_json, write_trials_csv)
from gestura.processing.windows import LLTF_SLOTS

CLASS_HZ = {"slow_wave": 1.5, "fast_wave": 3.0, "no_gesture": 0.0}  # waves over the whole window
PUSH_START_S, PUSH_S = 0.5, 0.8  # push: one bump from 0.5 s to 1.3 s after the start beep
DEFAULT_COUNTS = {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 2}
SETUP = {
    "sender": {"board_id": "B1", "firmware_commit": "synthetic", "channel": 11,
               "bandwidth_mhz": 20, "configured_packet_rate_hz": 100},
    "receivers": [{"receiver_id": "rx1", "board_id": "B2", "usb_serial_number": "SYNTHETIC-B2",
                   "transport_port": "synthetic", "firmware_commit": "synthetic", "channel": 11,
                   "bandwidth_mhz": 20, "gain_setting": "forced_after_100_packets"}],
    "placement": {"description": "synthetic session, no boards", "sender_height_m": 0.75,
                  "receivers": {"rx1": {"distance_from_sender_m": 1.0, "height_m": 0.75,
                                        "antenna_orientation": "facing_sender"}}},
}
START_NS = 1_000_000_000_000
LEAD_IN_S, CUE_S, REST_S, WARM_UP_S = 2.0, 3.0, 2.0, 3.0


def _line(seq, timestamp_us, data):
    return (f"CSI_DATA,{seq},1a:00:00:00:00:00,-45,11,1,0,0,1,1,0,0,0,0,-96,0,11,0,"
            f"{timestamp_us % 2 ** 32},0,47,0,{len(data)},0,\"[{','.join(map(str, data))}]\"")


def _modulation(label, t_s):
    """Phase and depth of the gesture `t_s` seconds after the start beep."""
    if label == "push":
        if not PUSH_START_S <= t_s < PUSH_START_S + PUSH_S:
            return 0.0, 0.0
        return math.pi * (t_s - PUSH_START_S) / PUSH_S, 0.3  # half a sine: out and back once
    hz = CLASS_HZ[label]
    return 2 * math.pi * hz * t_s, (0.3 if hz else 0.0)


def _payload(base, offsets, depth, phase, gain, rng):
    data = [0] * 256
    for slot, b, off in zip(LLTF_SLOTS, base, offsets):
        a = gain * b * (1 + depth * math.sin(phase + off)) + rng.gauss(0, 0.4)
        data[2 * slot + 1] = max(-127, min(127, int(round(a))))  # real part; imaginary stays 0
    return data


def make_synthetic_session(dataset_root, counts=None, rate_hz=90.0, failed=None, drop_ids=(),
                           drop_in_trials=(), restart_in_trials=(), gain_jitter=0.0, seed=0,
                           start_utc=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
                           layout="two_tables_open_line"):
    """Write one synthetic session under `dataset_root`/sessions/ and return its folder.

    counts            trials per class, in this order of classes, repeated round robin
    failed            {trial_id: failed_reason}: trials the recorder marked failed
    drop_ids          sender ids that never arrive (packet loss)
    drop_in_trials    trial ids whose cue window loses 40 % of its ids
    restart_in_trials trial ids during whose lead-in the receiver reconnects (gain warm-up)
    gain_jitter       standard deviation of a per-packet factor on all subcarriers (0.09 is
                      about the packet-to-packet level change measured in the GES-80 session)
    layout            placement.layout of the session (schema 1.2.0, GES-99)
    """
    rng = random.Random(seed)
    counts = counts or DEFAULT_COUNTS
    failed = failed or {}
    labels = []
    while sum(counts.values()) > len(labels):
        for c, n in counts.items():
            if labels.count(c) < n:
                labels.append(c)

    # Schema 1.1.0 (GES-81) adds recorder_code; pass it only where new_session takes it.
    recorder = {"recorder_code": "P2"} if "recorder_code" in inspect.signature(new_session).parameters else {}
    session = new_session(start_utc=start_utc, participant_code="P1", room_id="R1", room_type="campus",
                          room_role="dataset", setup=SETUP, other_people_count=1, recorder_in_room=True,
                          collection_tool_version="synthetic", layout=layout, **recorder)
    folder = session_dir(os.fspath(dataset_root), session)
    os.makedirs(os.path.join(folder, "receivers"))

    trials, t = [], WARM_UP_S
    for i, label in enumerate(labels, start=1):
        t += LEAD_IN_S
        a, b = START_NS + int(t * 1e9), START_NS + int((t + CUE_S) * 1e9)
        utc = lambda ns: to_rfc3339(start_utc + timedelta(microseconds=(ns - START_NS) // 1000))
        trials.append(TrialRecord(session["session_id"], i, label, utc(a), utc(b), a, b,
                                  i in failed, failed.get(i, "")))
        t += CUE_S + REST_S
    end_s = t

    drop = set(drop_ids)
    for tr in trials:
        if tr.trial_id in drop_in_trials:
            first = int((tr.cue_start_monotonic_ns - START_NS) / 1e9 * rate_hz)
            last = int((tr.cue_end_monotonic_ns - START_NS) / 1e9 * rate_hz)
            drop.update(i for i in range(first, last + 1) if i % 5 in (1, 3))
    restarts = [tr.cue_start_monotonic_ns - int(1e9) for tr in trials if tr.trial_id in restart_in_trials]

    base = [rng.uniform(15, 35) for _ in LLTF_SLOTS]
    offsets = [rng.uniform(0, 2 * math.pi) for _ in LLTF_SLOTS]
    metrics = SessionMetrics(["rx1"])
    events = [{"host_time_utc": to_rfc3339(start_utc + timedelta(seconds=(ns - START_NS) / 1e9)),
               "host_monotonic_ns": ns, "receiver_id": "rx1", "kind": "receiver_reconnected",
               "transport_port": "synthetic"} for ns in restarts]
    for e in events:
        metrics.on_event(e)
    with open(os.path.join(folder, "receivers", "rx1.ndjson"), "w", encoding="utf-8", newline="\n") as f:
        chunk_ns = None
        for seq in range(1, int(end_s * rate_hz) + 1):
            send_ns = START_NS + int(seq / rate_hz * 1e9)
            if seq % 3 == 1 or chunk_ns is None:  # three records per read chunk share a host time
                chunk_ns = START_NS + int((seq + 2) / rate_hz * 1e9)
            if seq in drop:
                continue
            trial = next((tr for tr in trials
                          if tr.cue_start_monotonic_ns <= send_ns < tr.cue_end_monotonic_ns), None)
            phase, depth = (_modulation(trial.class_label, (send_ns - trial.cue_start_monotonic_ns) / 1e9)
                            if trial else (0.0, 0.0))
            gain = max(0.5, rng.gauss(1.0, gain_jitter)) if gain_jitter else 1.0
            line = _line(seq, int(seq / rate_hz * 1e6), _payload(base, offsets, depth, phase, gain, rng))
            parsed = wire.classify_line(line)
            record = {"schema_version": wire.SCHEMA_VERSION, "receiver_id": "rx1",
                      "host_time_utc": to_rfc3339(start_utc + timedelta(seconds=(chunk_ns - START_NS) / 1e9)),
                      "host_monotonic_ns": chunk_ns, **parsed.fields, "raw_line": line}
            metrics.on_record(record)
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
    with open(os.path.join(folder, "events.ndjson"), "w", encoding="utf-8", newline="\n") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")

    write_trials_csv(os.path.join(folder, "trials.csv"), trials)
    session["end_time_utc"] = to_rfc3339(start_utc + timedelta(seconds=end_s))
    session["signal_check"] = {"time_utc": to_rfc3339(start_utc), "interval_s": 10.0, "passed": True,
                               "receivers": {"rx1": {"connected": True, "packet_rate_hz": rate_hz}}}
    session["packet_metrics"] = metrics.packet_metrics(interval_s=end_s, provisional=False)
    write_session_json(os.path.join(folder, "session.json"), session)
    return folder
