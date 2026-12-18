"""Build and check dataset versions (GES-85, FR-30).

A dataset version is a fixed list of whole sessions. The sessions under `sessions/` (or the
folders named with `--sessions`) are checked with the session validator (GES-72) first. For each
session that is used, the version lists its `session_id`, schema version, placement and the
SHA-256 of every file, so that a result can name the exact data it used and a copy of the
dataset can be checked against it. Sessions that are not used are listed with the reason.

    python -m gestura.dataset.version "<Gestura CSI Recordings>" --name csi-v1 --sessions <folder> <folder> --summary docs/dataset-versions/csi-v1.md
    python -m gestura.dataset.version "<Gestura CSI Recordings>" --check csi-v1

A version holds the sessions of one board setup: sessions recorded with another placement are
different data, so they go into another version (choose them with `--sessions`). The tool warns
when the board heights or distances of the sessions differ, and when their table layouts differ
(GES-99). The table layout of a session is `placement.layout` (schema 1.2.0); for a session of
schema 1.1.0 it comes from `session-layouts.json` at the dataset root, a private file that maps
the session_id to its layout. A session with neither is listed with an unknown layout.

The version file, `<dataset root>/versions/<name>.json`, holds session ids and participant and
room codes, so it stays in the private folder: the tool refuses to write it inside the
repository. The summary (`--summary`) holds only counts, room types, board heights and distances
and packet figures, and is the part that is committed. A version is never changed; new sessions
go into a new version.

Exit code 0: version written, or check passed. 1: no version written, or the check failed.
2: the path is not a dataset root.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from gestura.app.collection.flow import FlowConfig
from gestura.app.collection.session_files import CLASS_LABELS, SESSION_LAYOUTS_FILE
from gestura.dataset.validate import (ERROR, VERSIONS_DIR, WARNING, _ignored, read_session_layouts,
                                      session_layout, validate_path)

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOL = "gestura.dataset.version (GES-85)"
NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
NFR04_TARGETS = {"push": 432, "slow_wave": 432, "fast_wave": 432, "no_gesture": 864}
MIN_PACKET_RATE_HZ = FlowConfig().min_packet_rate_hz  # NFR-09
MAX_LOSS_PERCENT = FlowConfig().max_loss_percent      # NFR-09: loss must be below this value

# Why a session is left out of a version.
REASONS = {
    "validator_errors": "fails the session validator (GES-72)",
    "dry_run": "dry run of the recording flow (test data)",
    "packet_metrics_provisional": "packet metrics are provisional, so NFR-09 cannot be checked",
    "nfr09_not_met": (f"does not meet NFR-09 (at least {MIN_PACKET_RATE_HZ:g} packets/s and loss "
                      f"below {MAX_LOSS_PERCENT:g} %)"),
}


class VersionError(Exception):
    """No version can be written or read; the message says why."""


# -- checksums ------------------------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _digest(lines) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update((line + "\n").encode("utf-8"))
    return h.hexdigest()


def session_files(session_dir) -> List[dict]:
    """Every file of a session folder (OS metadata files aside): path, size and SHA-256."""
    session_dir = Path(session_dir)
    files = []
    for p in session_dir.rglob("*"):
        rel = p.relative_to(session_dir)
        if p.is_file() and not any(_ignored(Path(part)) for part in rel.parts):
            files.append({"path": rel.as_posix(), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    return sorted(files, key=lambda f: f["path"])


def session_sha256(files: List[dict]) -> str:
    """One hash over the files of a session, from their paths and SHA-256 values."""
    return _digest(f"{f['sha256']}  {f['path']}" for f in sorted(files, key=lambda f: f["path"]))


def content_sha256(sessions: List[dict]) -> str:
    """One hash over all sessions of a version: equal values mean the same data."""
    return _digest(f"{s['sha256']}  {s['session_id']}" for s in sorted(sessions, key=lambda s: s["session_id"]))


# -- building a version ---------------------------------------------------------------------
def code_commit() -> str:
    """Commit of this code, with "-dirty" for uncommitted changes, or "unknown" without git."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    if not commit:
        return "unknown"
    return commit + "-dirty" if dirty else commit


def _trial_counts(session_dir: Path, session_type: str):
    accepted, failed = Counter(), Counter()
    if session_type == "cued_trials":
        with open(session_dir / "trials.csv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                (failed if row["failed"] == "true" else accepted)[row["class_label"]] += 1
    return {c: accepted[c] for c in CLASS_LABELS}, {c: failed[c] for c in CLASS_LABELS}


def _packet_figures(meta: dict) -> Dict[str, dict]:
    return {rid: {"measured_packet_rate_hz": m.get("measured_packet_rate_hz"),
                  "estimated_loss_percent": m.get("estimated_loss_percent"),
                  "provisional": bool(m.get("provisional"))}
            for rid, m in (meta.get("packet_metrics") or {}).items()}


def _nfr09_problem(packets: Dict[str, dict]):
    """(reason, detail) when the packet figures do not allow training (NFR-09), else None."""
    if any(p["provisional"] for p in packets.values()):
        return "packet_metrics_provisional", "provisional: " + ", ".join(sorted(packets))
    below = [f"{rid} {p['measured_packet_rate_hz']} packets/s, loss {p['estimated_loss_percent']} %"
             for rid, p in sorted(packets.items())
             if p["measured_packet_rate_hz"] < MIN_PACKET_RATE_HZ
             or p["estimated_loss_percent"] >= MAX_LOSS_PERCENT]
    return ("nfr09_not_met", "; ".join(below)) if below else None


def _chosen(reports, root: Path, sessions):
    """The validator reports of the session folders named in `sessions` (None: all of them)."""
    if sessions is None:
        return list(reports), None
    names = [Path(s).name for s in sessions]  # a folder name, or a path ending in it
    if not names:
        raise VersionError("--sessions names no session folder")
    twice = sorted(n for n, k in Counter(names).items() if k > 1)
    if twice:
        raise VersionError(f"--sessions names a folder more than once: {', '.join(twice)}")
    by_name = {r.session_dir.name: r for r in reports}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise VersionError(f"no session folder in {root / 'sessions'}: {', '.join(unknown)}")
    return [by_name[n] for n in names], sorted(names)


def _setup(session: dict):
    """Board heights and distances of a session, to compare the setups of a version."""
    p = session.get("placement") or {}
    receivers = p.get("receivers") or {}
    return (p.get("sender_height_m"),
            tuple(sorted((rid, r.get("height_m"), r.get("distance_from_sender_m")) for rid, r in receivers.items())))


def mixed_setups(manifest: dict) -> bool:
    """True when the sessions of a version differ in board heights or distances."""
    return len({_setup(s) for s in manifest["sessions"]}) > 1


def mixed_layouts(manifest: dict) -> bool:
    """True when the known table layouts of the sessions of a version differ (GES-99)."""
    return len({s.get("layout") for s in manifest["sessions"]} - {None}) > 1


def unknown_layouts(manifest: dict) -> int:
    """Number of sessions of a version whose table layout is not known."""
    return sum(1 for s in manifest["sessions"] if s.get("layout") is None)


def build_version(root, name: str, created_utc: Optional[datetime] = None, sessions=None) -> dict:
    """Validate the sessions under `root`/sessions and return the version (not yet written).

    sessions: folder names under sessions/ to use; None uses every session folder.
    """
    root = Path(root)
    if not NAME_RE.fullmatch(name or ""):
        raise VersionError(f"version name {name!r}: use lower-case letters, digits, '.', '-' or '_', "
                           "for example csi-v1")
    if not (root / "sessions").is_dir():
        raise VersionError(f"{root} has no sessions/ folder")
    result = validate_path(root)
    root_errors = [str(f) for f in result.findings if f.level == ERROR]
    if root_errors:
        raise VersionError("the dataset root has errors; fix them first:\n  " + "\n  ".join(root_errors))
    reports, selected = _chosen(result.sessions, root, sessions)
    layouts, _ = read_session_layouts(root)  # its errors are root errors, refused above

    included, excluded = [], []
    for report in reports:
        folder = report.session_dir.name
        if not report.passed:
            excluded.append({"folder": folder, "session_id": report.session_id, "reason": "validator_errors",
                             "details": [str(f) for f in report.findings if f.level == ERROR][:20]})
            continue
        if report.dry_run:
            excluded.append({"folder": folder, "session_id": report.session_id, "reason": "dry_run",
                             "details": []})
            continue
        meta = json.loads((report.session_dir / "session.json").read_text(encoding="utf-8"))
        packets = _packet_figures(meta)
        problem = _nfr09_problem(packets)
        if problem:
            excluded.append({"folder": folder, "session_id": report.session_id, "reason": problem[0],
                             "details": [problem[1]]})
            continue
        accepted, failed = _trial_counts(report.session_dir, meta["session_type"])
        files = session_files(report.session_dir)
        layout = session_layout(report, layouts)
        layout_source = ("session.json" if report.layout else SESSION_LAYOUTS_FILE if layout else None)
        included.append({
            "session_id": meta["session_id"], "folder": folder, "schema_version": meta["schema_version"],
            "session_type": meta["session_type"], "start_time_utc": meta["start_time_utc"],
            "recording_date": meta["recording_date"], "participant_code": meta["participant_code"],
            "recorder_code": meta.get("recorder_code"), "room_id": meta["room_id"],
            "room_type": meta["room_type"], "room_role": meta["room_role"],
            "placement": meta["placement"], "layout": layout, "layout_source": layout_source,
            "validator_warnings": report.count(WARNING),
            "accepted_trials": accepted, "failed_trials": failed, "packets": packets,
            "files": files, "sha256": session_sha256(files),
        })
    if not included:
        raise VersionError("no session can be used, so no version is written:\n  "
                           + "\n  ".join(f"{e['folder']}: {REASONS[e['reason']]}" for e in excluded))
    included.sort(key=lambda s: (s["start_time_utc"], s["session_id"]))
    created = (created_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return {
        "dataset_version": name,
        "created_utc": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": TOOL,
        "code_commit": code_commit(),
        "selected_folders": selected,  # None: every session folder under sessions/ was considered
        "schema_versions": sorted({s["schema_version"] for s in included}),
        "content_sha256": content_sha256(included),
        "sessions": included,
        "excluded": excluded,
    }


def _inside(path: Path, root: Path) -> bool:
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives on Windows
        return False


def version_path(root, name: str) -> Path:
    return Path(root) / VERSIONS_DIR / f"{name}.json"


def write_version(root, manifest: dict) -> Path:
    """Write `root`/versions/<name>.json. Refused inside the repository and over an existing file."""
    path = version_path(root, manifest["dataset_version"])
    if _inside(path, REPO_ROOT):
        raise VersionError(f"{path} is inside the repository; the version file holds session ids and "
                           "codes, so it stays in the private dataset folder")
    if path.exists():
        raise VersionError(f"{path} already exists: a version is never changed, choose a new name")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    return path


# -- checking and using a version -----------------------------------------------------------
def read_version(root, name: str) -> dict:
    path = version_path(root, name)
    if not path.is_file():
        raise VersionError(f"{path} not found")
    return json.loads(path.read_text(encoding="utf-8"))


def check_version(root, name: str) -> List[str]:
    """Compare the sessions of a version with the files under `root`; [] means unchanged.

    The hashes of the version file are recomputed first, so an edited version file is
    reported; its content_sha256 can also be compared with the committed summary.
    """
    manifest = read_version(root, name)
    problems = [f"{VERSIONS_DIR}/{name}.json: the sha256 of {s['folder']} does not match its file list "
                "(the version file was changed)"
                for s in manifest["sessions"] if session_sha256(s["files"]) != s["sha256"]]
    if content_sha256(manifest["sessions"]) != manifest["content_sha256"]:
        problems.append(f"{VERSIONS_DIR}/{name}.json: content_sha256 does not match its sessions "
                        "(the version file was changed)")
    for s in manifest["sessions"]:
        folder = Path(root) / "sessions" / s["folder"]
        if not folder.is_dir():
            problems.append(f"sessions/{s['folder']}: missing")
            continue
        listed = {f["path"]: f["sha256"] for f in s["files"]}
        found = {f["path"]: f["sha256"] for f in session_files(folder)}
        problems += [f"sessions/{s['folder']}/{p}: missing" for p in sorted(listed.keys() - found.keys())]
        problems += [f"sessions/{s['folder']}/{p}: not in version {name}"
                     for p in sorted(found.keys() - listed.keys())]
        problems += [f"sessions/{s['folder']}/{p}: changed (SHA-256 differs)"
                     for p in sorted(listed.keys() & found.keys()) if listed[p] != found[p]]
    return problems


def load_version(root, name: str) -> List[str]:
    """The session folders of a version, after checking that their files are unchanged.

    Pass them to the evaluation splits (GES-86) and the windows (GES-87), so that a result uses
    exactly the sessions of the version, also when newer sessions are in the same folder.
    """
    problems = check_version(root, name)
    if problems:
        raise VersionError(f"version {name} does not match the files:\n  " + "\n  ".join(problems))
    return [os.path.join(os.fspath(root), "sessions", s["folder"]) for s in read_version(root, name)["sessions"]]


# -- summary (committed; no session ids, dates or codes) -------------------------------------
def _spread(counter: Counter) -> str:
    values = sorted(counter.values(), reverse=True)
    return ", ".join(str(v) for v in values)


def _metres(value) -> str:
    return f"{value:g} m" if isinstance(value, (int, float)) and not isinstance(value, bool) else "-"


def _layout(session: dict) -> str:
    layout = session.get("layout")
    if layout is None:
        return "**unknown**"
    return f"`{layout}`" + (" (mapping file)" if session.get("layout_source") == SESSION_LAYOUTS_FILE else "")


def _setup_lines(manifest: dict) -> List[str]:
    sessions = manifest["sessions"]
    out = [
        "## Board setup per session",
        "",
        "Table layout, board heights and the distance from the sender, from `placement` in "
        "`session.json`. The layout of a session recorded before schema 1.2.0 comes from the private "
        f"`{SESSION_LAYOUTS_FILE}` (marked \"mapping file\"). The free-text placement description "
        "stays in the private version file. A version holds the sessions of one setup.",
        "",
    ]
    if mixed_layouts(manifest):
        out += ["**The table layouts differ between the sessions of this version.**", ""]
    unknown = unknown_layouts(manifest)
    if unknown:
        out += [f"**The table layout of {unknown} session{'' if unknown == 1 else 's'} is unknown: "
                f"add {'it' if unknown == 1 else 'them'} to `{SESSION_LAYOUTS_FILE}`.**", ""]
    if mixed_setups(manifest):
        out += ["**The board heights or distances differ between the sessions of this version.**", ""]
    out += ["| Session | Room type | Layout | Sender height | Receiver | Receiver height | Distance |",
            "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(sessions, start=1):
        p = s.get("placement") or {}
        for rid, r in sorted((p.get("receivers") or {"-": {}}).items()):
            out.append(f"| {i} | {s['room_type']} | {_layout(s)} | {_metres(p.get('sender_height_m'))} | {rid} "
                       f"| {_metres(r.get('height_m'))} | {_metres(r.get('distance_from_sender_m'))} |")
    return out + [""]


def summary_markdown(manifest: dict) -> str:
    """The summary of a version for the repository: counts, room types, board heights and
    distances, and packet figures only."""
    name, sessions, excluded = manifest["dataset_version"], manifest["sessions"], manifest["excluded"]
    commit = manifest["code_commit"]
    dirty = "-dirty" if commit.endswith("-dirty") else ""
    short = "unknown" if commit == "unknown" else commit[:7] + dirty
    types = Counter(s["session_type"] for s in sessions)
    rooms = Counter(s["room_id"] for s in sessions)
    room_types = Counter({s["room_id"]: s["room_type"] for s in sessions}.values())
    roles = Counter(s["room_role"] for s in sessions)
    participants = Counter(s["participant_code"] for s in sessions)
    days = Counter(s["recording_date"] for s in sessions)
    accepted = Counter()
    failed = Counter()
    for s in sessions:
        accepted.update(s["accepted_trials"])
        failed.update(s["failed_trials"])

    out = [
        f"# Dataset version `{name}`",
        "",
        f"Built on {manifest['created_utc'][:10]} with `python -m gestura.dataset.version` (GES-85) at "
        f"commit `{short}`. The version file `versions/{name}.json` in the private dataset folder lists "
        "each session with its `session_id`, schema version and the SHA-256 of every file. Session ids, "
        "recording dates and participant and room codes are not given here.",
        "",
        f"- Content SHA-256: `{manifest['content_sha256']}`",
        f"- Schema version: {', '.join(manifest['schema_versions'])}",
        f"- Sessions: {len(sessions)} used ({types['cued_trials']} `cued_trials`, "
        f"{types['continuous_no_gesture']} `continuous_no_gesture`), {len(excluded)} left out; "
        + ("chosen with `--sessions`" if manifest.get("selected_folders") else "every session folder considered"),
        "",
        "Check a copy of the dataset with "
        f"`python -m gestura.dataset.version \"<Gestura CSI Recordings>\" --check {name}`.",
        "",
        "## Sessions per room, participant and day",
        "",
        "| Group | Number | Sessions in each |",
        "|---|---|---|",
        f"| Rooms | {len(rooms)} ({room_types['residential']} residential, {room_types['campus']} campus) "
        f"| {_spread(rooms)} |",
        f"| Participants | {len(participants)} | {_spread(participants)} |",
        f"| Recording days | {len(days)} | {_spread(days)} |",
        "",
        f"Room role: {roles['dataset']} sessions in `dataset` rooms, {roles['final_demo']} in the "
        "`final_demo` room.",
        "",
        *_setup_lines(manifest),
        "## Accepted samples per class (NFR-04)",
        "",
        "Counted from the trial labels in `trials.csv`; failed trials are left out.",
        "",
        "| Class | Accepted | Failed | NFR-04 target | Reached |",
        "|---|---|---|---|---|",
    ]
    for c in CLASS_LABELS:
        out.append(f"| `{c}` | {accepted[c]} | {failed[c]} | {NFR04_TARGETS[c]} | "
                   f"{100 * accepted[c] / NFR04_TARGETS[c]:.0f} % |")
    out.append(f"| Total | {sum(accepted.values())} | {sum(failed.values())} | "
               f"{sum(NFR04_TARGETS.values())} | {100 * sum(accepted.values()) / sum(NFR04_TARGETS.values()):.0f} % |")
    out += [
        "",
        "## Packet rate and loss per session (NFR-09)",
        "",
        f"Sessions are numbered by start time. NFR-09: at least {MIN_PACKET_RATE_HZ:g} packets/s and loss "
        f"below {MAX_LOSS_PERCENT:g} %, from the final packet metrics in `session.json` (GES-70).",
        "",
        "| Session | Type | Room type | Accepted trials | Receiver | Packets/s | Loss | NFR-09 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, s in enumerate(sessions, start=1):
        for rid, p in sorted(s["packets"].items()):
            out.append(f"| {i} | `{s['session_type']}` | {s['room_type']} | {sum(s['accepted_trials'].values())} "
                       f"| {rid} | {p['measured_packet_rate_hz']} | {p['estimated_loss_percent']} % | met |")
    out += ["", "## Sessions left out", ""]
    if not excluded:
        out.append("None: every session passed the session validator and meets NFR-09.")
    else:
        out += ["| Reason | Sessions | Detail |", "|---|---|---|"]
        for reason, n in sorted(Counter(e["reason"] for e in excluded).items()):
            details = [d for e in excluded if e["reason"] == reason for d in e["details"]]
            detail = "; ".join(details) if reason == "nfr09_not_met" else ""
            out.append(f"| {REASONS[reason]} | {n} | {detail} |")
    return "\n".join(out) + "\n"


def write_summary(path, manifest: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(summary_markdown(manifest))


# -- command line ---------------------------------------------------------------------------
def _print_version(manifest: dict, path: Path) -> None:
    print(f"Dataset version {manifest['dataset_version']}: {path}")
    for s in manifest["sessions"]:
        counts = ", ".join(f"{c} {n}" for c, n in s["accepted_trials"].items())
        print(f"  used       {s['folder']}  ({counts}; layout {s.get('layout') or 'unknown'})")
    for e in manifest["excluded"]:
        print(f"  left out   {e['folder']}: {REASONS[e['reason']]}")
        for d in e["details"]:
            print(f"             {d}")
    print(f"Content SHA-256: {manifest['content_sha256']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m gestura.dataset.version",
                                description="Build or check a dataset version (GES-85).")
    p.add_argument("root", help="dataset root that contains sessions/ (the 'Gestura CSI Recordings' folder)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--name", help="name of the new version, e.g. csi-v1")
    g.add_argument("--check", metavar="NAME", help="check that the files of version NAME are unchanged")
    p.add_argument("--sessions", nargs="+", metavar="FOLDER",
                   help="with --name: use only these session folders under sessions/ (one board setup)")
    p.add_argument("--summary", help="also write the summary (Markdown, no session ids or codes) to this file")
    args = p.parse_args(argv)
    if args.check and args.sessions:
        p.error("--sessions is used with --name; --check takes the sessions from the version file")

    root = Path(args.root)
    if not (root / "sessions").is_dir():
        print(f"error: {root} has no sessions/ folder", file=sys.stderr)
        return 2
    try:
        if args.check:
            problems = check_version(root, args.check)
            if problems:
                print(f"Version {args.check}: FAILED")
                for line in problems:
                    print(f"  {line}")
                return 1
            manifest = read_version(root, args.check)
            print(f"Version {args.check}: {len(manifest['sessions'])} sessions, all files unchanged "
                  f"(content SHA-256 {manifest['content_sha256']}).")
        else:
            manifest = build_version(root, args.name, sessions=args.sessions)
            _print_version(manifest, write_version(root, manifest))
            if mixed_layouts(manifest):
                print("warning: the table layouts differ between the sessions; a version should hold "
                      "one setup (choose its sessions with --sessions)", file=sys.stderr)
            unknown = unknown_layouts(manifest)
            if unknown:
                print(f"warning: the table layout of {unknown} session(s) is unknown; add them to "
                      f"{SESSION_LAYOUTS_FILE} at the dataset root", file=sys.stderr)
            if mixed_setups(manifest):
                print("warning: the board heights or distances differ between the sessions; a version "
                      "should hold one setup (choose its sessions with --sessions)", file=sys.stderr)
    except VersionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.summary:
        write_summary(args.summary, manifest)
        print(f"Summary: {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
