r"""Summarize the windows of recorded sessions (GES-87).

    python -m gestura.processing <session folder | sessions folder | dataset root> [...]
    python -m gestura.processing <path> --out "<private folder>\windows.npz"

Prints, per session, the windows per class and the windows left out with their reason. --out
saves X and the labels (not normalized) for inspection; it must be outside the repository,
because windows of real sessions are participant data.
"""
import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict

import numpy as np

from gestura.processing.windows import WindowConfig, load_session, make_windows, session_dirs, Windows

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives on Windows
        return False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+")
    p.add_argument("--rate", type=float, default=50.0, help="output samples per second (default 50)")
    p.add_argument("--per-packet-gain", action="store_true",
                   help="divide each packet by its mean over the subcarriers (see README)")
    p.add_argument("--out", help=".npz file outside the repository")
    args = p.parse_args(argv)
    if args.out and _inside(args.out, REPO_ROOT):
        p.error("--out is inside the repository; windows of real sessions stay in private storage")

    cfg = WindowConfig(rate_hz=args.rate, per_packet_gain=args.per_packet_gain)
    dirs = [d for path in args.paths for d in session_dirs(path)]
    if not dirs:
        sys.exit("no session found")
    parts = []
    for d in dirs:
        w = make_windows(load_session(d), cfg)
        parts.append(w)
        per_class = ", ".join(f"{c} {n}" for c, n in sorted(Counter(w.class_label).items()))
        skipped = ", ".join(f"{r} {n}" for r, n in sorted(Counter(s["reason"] for s in w.skipped).items()))
        print(f"{os.path.basename(d)}: {len(w)} windows ({per_class or 'none'}); "
              f"left out: {skipped or 'none'}")
    allw = Windows.concat(parts)
    print(f"X shape {allw.X.shape} (windows, receivers, time steps, subcarriers), {cfg.rate_hz:g} Hz, "
          f"per-packet gain {'on' if cfg.per_packet_gain else 'off'}")
    if args.out:
        np.savez_compressed(args.out, X=allw.X, session_id=allw.session_id.astype(str),
                            trial_id=allw.trial_id, class_label=allw.class_label.astype(str),
                            receiver_ids=np.array(allw.receiver_ids), subcarriers=np.array(allw.subcarriers),
                            window_config=np.array(json.dumps(asdict(cfg))))
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
