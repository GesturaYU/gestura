"""GES-90 test helpers: synthetic sessions and fake recognizers for the comparison runner (no
torch, no gestura.models). Imported by test_compare.py and test_report.py."""
import json
import os
import sys
import types
from datetime import datetime, timezone

from gestura.app.collection.session_files import write_session_json
from gestura.processing import SKIP_REASONS, session_dirs
from gestura.processing.synthetic import make_synthetic_session

NO_SKIPS = {reason: 0 for reason in SKIP_REASONS}


def add_session(root, participant, day, recorder=None, **kwargs):
    """A synthetic session of `participant` on 1 + `day` December. Self-recorded unless
    `recorder` is given, in which case the recorder was in the room (the synthetic writer
    always writes P1 recorded by P2, so session.json is changed as in test_splits.py). Each
    day gets its own CSI seed, so no two sessions have identical windows."""
    folder = make_synthetic_session(
        root, start_utc=datetime(2026, 12, 1 + day, 9, tzinfo=timezone.utc), seed=day, **kwargs)
    path = os.path.join(folder, "session.json")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    meta["participant_code"] = participant
    meta["recorder_code"] = recorder or participant
    meta["recorder_in_room"] = recorder is not None
    meta["other_people_count"] = 1 if recorder else 0
    write_session_json(path, meta)
    return meta["session_id"]


def session_json_path(root, session_id):
    """The session.json of `session_id` under root/sessions (folders are <date>_<session_id>)."""
    (folder,) = [d for d in session_dirs(os.fspath(root))
                 if os.path.basename(d).endswith(session_id)]
    return os.path.join(folder, "session.json")


class Fake:
    """A recognizer that answers with `answer(X)` and records what it was given."""

    def __init__(self, answer, log=None):
        self.answer, self.log = answer, log if log is not None else []

    def fit(self, X, labels):
        self.log.append(("fit", X.copy(), list(labels)))
        return self

    def predict(self, X):
        self.log.append(("predict", X.copy()))
        return self.answer(X)


def lookup(windows):
    """The true label and session of every window, keyed by its bytes."""
    table = {x.tobytes(): (str(label), str(sid))
             for x, label, sid in zip(windows.X, windows.class_label, windows.session_id)}
    assert len(table) == len(windows)  # every window can be told apart
    return table


def perfect_answer(windows):
    table = lookup(windows)
    return lambda X: [table[x.tobytes()][0] for x in X]


def constant_answer(X):
    return ["no_gesture"] * len(X)


def install_fixed(monkeypatch, answers=None):
    """Put a stand-in for gestura.models.fixed (not on main yet, and it needs torch for the
    CNN) in sys.modules. Its make_recognizer records every call as (model, seed,
    mantis_weights) and returns a Fake with answers[model] (constant no_gesture by default).
    Returns the list of calls."""
    made = []
    answers = answers or {}

    def make_recognizer(model, rate_hz, seed=0, *, mantis_weights=None):
        made.append((model, seed, mantis_weights))
        return Fake(answers.get(model, constant_answer))

    module = types.ModuleType("gestura.models.fixed")
    module.make_recognizer = make_recognizer
    monkeypatch.setitem(sys.modules, "gestura.models.fixed", module)
    return made
