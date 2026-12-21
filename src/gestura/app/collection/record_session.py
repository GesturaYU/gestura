"""Record one session: cued trials (GES-71, real receivers GES-80) or a continuous recording.

With real receivers (one or two), into the private dataset folder outside the repository:

    python -m gestura.app.collection.record_session --setup <room setup>.json \
        --out "<private folder>/Gestura CSI Recordings" --participant P1 --recorder P1 \
        --room R1 --room-type campus --layout two_tables_open_line --other-people 0

The participant records themselves here (--recorder equals --participant, nobody else in the
room). When another member records from inside the room: --recorder P2 --other-people 1
--recorder-in-room.

Dry run without boards (test data, written under data/dry_runs/, ignored by git):

    python -m gestura.app.collection.record_session --dry-run --participant P1 --recorder P2 \
        --room R1 --room-type campus --layout two_tables_open_line --other-people 1 --recorder-in-room

Add --auto to a dry run to answer every prompt automatically and skip the waiting.

Continuous recording (10 minutes of everyday activity, no trials, no cues; used only to count
unintended triggers): add --session-type continuous_no_gesture. The participant makes this
recording, so --recorder is the same code as --participant.

--layout is the table layout (schema 1.2.0, GES-99): two_tables_open_line (each board on its own
table at the inner edge, open space under the line between them) or single_table. It is asked for
every session and written to placement.layout in session.json.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone

from gestura.acquisition.reader.reader import LinkConfig, ReceiverSpec, SessionStartError
from gestura.app.collection.alignment import check_alignment, packet_gaps
from gestura.app.collection.flow import (AutoUI, ConsoleUI, FakeClock, FlowConfig, FlowError,
                                         RealClock, run_continuous, run_signal_check, run_trials,
                                         wait_for_warmup)
from gestura.app.collection.session_files import (SESSION_TYPES, TABLE_LAYOUTS, new_session,
                                                  session_dir, to_rfc3339, write_session_json,
                                                  write_trials_csv)
from gestura.app.collection.sources import ReaderSource, SyntheticSource
from gestura.app.collection.trial_plan import make_trial_plan

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
DRY_RUN_ROOT = os.path.join(REPO_ROOT, "data", "dry_runs")
SYNTHETIC_RATE_HZ = 90.0  # what GES-68 measured on the real boards
# Python before 3.13 on Windows returns time.monotonic_ns() in about 15 ms steps (Sprint 4 test
# plan, C9), too coarse to match 3 s cue windows to packets at about 90 packets/s.
MIN_WINDOWS_PYTHON = (3, 13)

SYNTHETIC_SETUP = {
    "sender": {"board_id": "B1", "firmware_commit": "synthetic", "channel": 11,
               "bandwidth_mhz": 20, "configured_packet_rate_hz": 100},
    "receivers": [{"receiver_id": "rx1", "board_id": "B2", "usb_serial_number": "SYNTHETIC-B2",
                   "transport_port": "synthetic", "firmware_commit": "synthetic", "channel": 11,
                   "bandwidth_mhz": 20, "gain_setting": "forced_after_100_packets"}],
    "placement": {"description": "dry run, no boards", "sender_height_m": 0.75,
                  "receivers": {"rx1": {"distance_from_sender_m": 1.0, "height_m": 0.75,
                                        "antenna_orientation": "facing_sender"}}},
}

CONTINUOUS = "continuous_no_gesture"
BANDWIDTH_MHZ = {0: 20, 1: 40}  # raw wire `bandwidth` -> bandwidth_mhz in session.json


def tool_version():
    """Short commit of the code that records, with -dirty if it has uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def load_setup(path):
    """Read a room setup file (see recording-setup.example.json).

    Return the sender, receivers and placement for session.json, the reader's receiver specs and
    the expected link settings. Channel and bandwidth come from `link`, so every board in
    session.json has the settings the reader checks on each record.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for key in ("link", "sender", "receivers", "placement"):
        if key not in data:
            raise ValueError(f"{path}: '{key}' is missing")
    link = LinkConfig(**data["link"])
    if link.bandwidth not in BANDWIDTH_MHZ:
        raise ValueError(f"{path}: link.bandwidth must be 0 (20 MHz) or 1 (40 MHz)")
    board = {"channel": link.channel, "bandwidth_mhz": BANDWIDTH_MHZ[link.bandwidth]}
    receivers = data["receivers"]
    if not isinstance(receivers, list) or not 1 <= len(receivers) <= 2:
        raise ValueError(f"{path}: 'receivers' must list one or two receivers")
    keys = ("receiver_id", "board_id", "usb_serial_number", "firmware_commit", "gain_setting")
    for r in receivers:
        missing = [k for k in keys if not r.get(k)]
        if missing:
            raise ValueError(f"{path}: receiver {r.get('receiver_id', '?')} lacks {', '.join(missing)}")
    placement = data["placement"]
    missing = [k for k in ("description", "sender_height_m") if placement.get(k) in (None, "")]
    if missing:
        raise ValueError(f"{path}: placement lacks {', '.join(missing)}")
    for r in receivers:
        entry = (placement.get("receivers") or {}).get(r["receiver_id"])
        if entry is None:
            raise ValueError(f"{path}: placement.receivers has no entry for {r['receiver_id']}")
        missing = [k for k in ("distance_from_sender_m", "height_m", "antenna_orientation")
                   if entry.get(k) in (None, "")]
        if missing:
            raise ValueError(f"{path}: placement of {r['receiver_id']} lacks {', '.join(missing)}")
    sender = {**data["sender"], **board}
    setup = {
        "sender": {k: sender.get(k) for k in ("board_id", "firmware_commit", "channel",
                                              "bandwidth_mhz", "configured_packet_rate_hz")},
        "receivers": [{"receiver_id": r["receiver_id"], "board_id": r["board_id"],
                       "usb_serial_number": r["usb_serial_number"], "transport_port": None,
                       "firmware_commit": r["firmware_commit"], **board,
                       "gain_setting": r["gain_setting"]} for r in receivers],
        "placement": data["placement"],
    }
    specs = [ReceiverSpec(r["receiver_id"], r["board_id"], r["usb_serial_number"]) for r in receivers]
    return setup, specs, link


def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives on Windows, e.g. recordings on an external disk
        return False


def record(args, clock, ui, beep, cfg, plan=None, setup=None, make_source=None, version=None):
    """Run one session and return (session folder, session dict, trials, packet events).

    A continuous_no_gesture session (args.session_type) has no trials and no trials.csv; the
    returned list of trials is then empty.

    Without `make_source` it is a dry run with synthetic receivers. `make_source(folder)` returns
    a source for real receivers (ReaderSource): its receivers are checked before the session
    folder is created, and its packet metrics are written to session.json at the end.
    """
    setup = setup or SYNTHETIC_SETUP
    version = version or f"dry-run {tool_version()}"
    session = new_session(clock.utc_now(), args.participant, args.room, args.room_type,
                          args.room_role, setup, args.other_people, args.recorder_in_room,
                          args.recorder, version, layout=args.layout,
                          session_type=args.session_type)
    folder = session_dir(args.out, session)
    receiver_ids = [r["receiver_id"] for r in session["receivers"]]
    if make_source is None:
        source = SyntheticSource(receiver_ids, clock, rate_hz=SYNTHETIC_RATE_HZ)
    else:
        source = make_source(folder)
        source.check()  # fails before anything is written if a receiver is missing
    os.makedirs(folder, exist_ok=False)
    json_path = os.path.join(folder, "session.json")
    trials_path = os.path.join(folder, "trials.csv")
    write_session_json(json_path, session)

    log, trials = [], []
    try:
        source.start()  # opens the ports; a busy port (e.g. an open serial monitor) fails here
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)  # nothing was recorded: leave no half session
        raise
    try:
        if hasattr(source, "receivers_info"):
            ports = source.receivers_info()
            for r in session["receivers"]:
                r["transport_port"] = ports[r["receiver_id"]]
            write_session_json(json_path, session)
        ui.show("Waiting for the receiver gain warm-up ...")
        wait_for_warmup(source, clock, cfg, log)
        ui.show(f"Signal check ({cfg.signal_check_s:g} s): keep still, hands outside the line.")
        session["signal_check"] = run_signal_check(source, clock, cfg, log)
        write_session_json(json_path, session)
        if not session["signal_check"]["passed"]:
            raise FlowError(f"Signal check failed: {session['signal_check']['receivers']}")
        if session["session_type"] == CONTINUOUS:
            ui.show(f"Signal check passed. Recording {cfg.continuous_s / 60:g} minutes now: normal "
                    "everyday activity, no push or wave gestures. A long beep marks the end.")
            run_continuous(source, clock, ui, beep, cfg, log)
        else:
            ui.show("Signal check passed. Trials start now.")
            plan = plan or make_trial_plan()
            trials = run_trials(plan, session["session_id"], source, clock, ui, beep, cfg, log,
                                on_trial=lambda done: write_trials_csv(trials_path, done))
    except BaseException as e:
        e.session_folder = folder  # the folder holds what was recorded before the stop
        raise
    finally:
        source.stop()
        log.extend(source.poll())
        session["end_time_utc"] = to_rfc3339(clock.utc_now())
        if hasattr(source, "packet_metrics"):
            session["packet_metrics"] = source.packet_metrics()  # final: provisional false
        write_session_json(json_path, session)
    return folder, session, trials, log


def _incomplete(error):
    """What to do after a continuous recording stopped early: delete its folder, record again."""
    folder = getattr(error, "session_folder", None)
    if folder is None:
        return " The continuous recording is not complete; no session folder was written. Record it again."
    return (" The continuous recording is not complete. Delete its session folder, so that it does not "
            f"end up in the dataset, and record the 10 minutes again:\n  {folder}")


def _check_python():
    if sys.platform == "win32" and sys.version_info < MIN_WINDOWS_PYTHON:
        sys.exit(f"Python {sys.version_info.major}.{sys.version_info.minor} on Windows gives host "
                 "timestamps in about 15 ms steps. Record with Python 3.13 or newer.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="use synthetic receivers (test data)")
    p.add_argument("--auto", action="store_true", help="no prompts, no waiting (dry run only)")
    p.add_argument("--setup", help="room setup file: link, sender, receivers, placement (real receivers)")
    p.add_argument("--session-type", default="cued_trials", choices=list(SESSION_TYPES),
                   help="cued_trials (default): 50 scripted trials; continuous_no_gesture: 10 minutes "
                        "of everyday activity without trials")
    p.add_argument("--participant", required=True, help="P1-P5")
    p.add_argument("--recorder", required=True,
                   help="P1-P5 of the member who runs the recording (the participant's own code if they record themselves)")
    p.add_argument("--room", required=True, help="R1, R2, ... from the private room list")
    p.add_argument("--room-type", required=True, choices=["residential", "campus"])
    p.add_argument("--room-role", default="dataset", choices=["dataset", "final_demo"])
    p.add_argument("--layout", required=True, choices=list(TABLE_LAYOUTS),
                   help="table layout: two_tables_open_line (each board on its own table, open space "
                        "under the line between them) or single_table")
    p.add_argument("--other-people", type=int, required=True,
                   help="people in the room besides the participant, recorder included")
    p.add_argument("--recorder-in-room", action="store_true")
    p.add_argument("--out", help="dataset root; a dry run defaults to data/dry_runs, a real session "
                                 "needs the private storage folder outside the repository")
    args = p.parse_args(argv)

    continuous = args.session_type == CONTINUOUS
    if continuous and args.recorder != args.participant:
        p.error("a continuous recording is made by the participant: --recorder must equal --participant")

    cfg = FlowConfig()
    setup = make_source = version = None
    if args.dry_run:
        if args.setup:
            p.error("--setup is for real receivers; a dry run uses synthetic receivers")
        args.out = args.out or DRY_RUN_ROOT
    else:
        if args.auto:
            p.error("--auto is only for a dry run")
        if not (args.setup and args.out):
            p.error("a real session needs --setup and --out (or use --dry-run)")
        if _inside(args.out, REPO_ROOT):
            p.error("--out is inside the repository; real recordings go to the private storage "
                    "folder outside it (contract Section 4)")
        _check_python()
        try:
            setup, specs, link = load_setup(args.setup)
        except (OSError, ValueError, TypeError) as e:
            sys.exit(f"Setup file: {e}")
        version = tool_version()

    if args.auto:
        # Fast run: the fake clock starts at the real time, so session IDs stay unique.
        clock = FakeClock(start_utc=datetime.now(timezone.utc))
        ui, beep = AutoUI(quiet=True), (lambda f, ms: None)
    else:
        from gestura.acquisition.bip import beep
        clock, ui = RealClock(), ConsoleUI()
    if not args.dry_run:
        def make_source(folder):
            options = {"notice_hint": ""} if continuous else {}  # no trials to mark as failed
            return ReaderSource(folder, specs, link, notify=ui.show, **options)

    try:
        folder, session, trials, log = record(args, clock, ui, beep, cfg, setup=setup,
                                              make_source=make_source, version=version)
    except SessionStartError as e:
        sys.exit(f"Receivers: {e}")
    except ModuleNotFoundError as e:
        sys.exit(f"{e.name} is not installed; run: python -m pip install -r requirements.txt")
    except (FlowError, ValueError) as e:
        sys.exit(f"Stopped: {e}" + (_incomplete(e) if continuous else ""))
    except KeyboardInterrupt as e:
        sys.exit("Stopped by the recorder" + (f".{_incomplete(e)}" if continuous
                                              else "; the trials so far are kept."))
    return report(args, folder, session, trials, log)


def report(args, folder, session, trials, log):
    """Print the session summary, the alignment check (for a continuous recording: the pauses in the
    packet stream) and, for real receivers, the validator."""
    receiver_ids = [r["receiver_id"] for r in session["receivers"]]
    if args.dry_run:
        print(f"\nDRY RUN (test data, not a participant recording): {folder}")
        rate = SYNTHETIC_RATE_HZ
    else:
        print(f"\nSession {session['session_id']}: {folder}")
        rates = [m["measured_packet_rate_hz"] for m in session["packet_metrics"].values()]
        rate = min((r for r in rates if r), default=SYNTHETIC_RATE_HZ)
        for rid, m in session["packet_metrics"].items():
            print(f"{rid}: {m['measured_packet_rate_hz']} packets/s, loss {m['estimated_loss_percent']} % "
                  f"({m['missing_ids']} of {m['expected_ids']} ids missing), disconnects "
                  f"{len(m['disconnect_intervals'])}, sender restarts {m['sender_restarts']}")
    problems = []
    if session["session_type"] == CONTINUOUS:
        print("Continuous recording complete, no trials.")
        for rid, gaps in packet_gaps(log, receiver_ids).items():
            print(f"{rid}: {len(gaps)} pauses of 1 s or longer without packets"
                  + (f", {sum(gaps):.1f} s in total" if gaps else ""))
    else:
        print(f"{len(trials)} trials, {sum(t.failed for t in trials)} marked failed.")
        problems = check_alignment(trials, log, receiver_ids, rate)
        print("Label/timestamp alignment: " + ("OK" if not problems else "PROBLEMS"))
        for line in problems:
            print("  " + line)
    ok = not problems
    if not args.dry_run:
        from gestura.dataset.validate import ERROR, validate_session
        result = validate_session(folder)
        print(f"Session validator (GES-72): {'PASS' if result.passed else 'FAIL'}")
        for f in result.findings:
            if f.level == ERROR:
                print(f"  {f}")
        ok = ok and result.passed
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
