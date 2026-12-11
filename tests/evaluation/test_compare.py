"""GES-90: the comparison runner, on synthetic sessions with fake recognizers (no torch, no
gestura.models)."""
import json
import os
import sys
import types
from datetime import datetime, timezone

import pytest

from gestura.app.collection.session_files import write_session_json
from gestura.evaluation.compare import (DEFAULT_SEEDS, NOTE_NO_REFERENCE, Comparison, compare)
from gestura.evaluation.splits import CheckFailure
from gestura.processing import SKIP_REASONS, load_windows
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


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    """Two self-recorded participants, 2 trials per class each. Returns (root, ids, windows)."""
    root = tmp_path_factory.mktemp("two")
    ids = {"P1": add_session(root, "P1", 0), "P2": add_session(root, "P2", 1)}
    return str(root), ids, load_windows(str(root))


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


def test_perfect_fake_gives_macro_f1_one_and_a_diagonal_matrix(two):
    root, ids, windows = two
    answer = perfect_answer(windows)
    result = compare(root, make=lambda model, rate_hz, seed: Fake(answer),
                     models=("threshold",))
    assert isinstance(result, Comparison)
    assert result.rejected == ()
    assert [f.held_out for f in result.folds] == ["P1", "P2"]
    for fold in result.folds:
        model = fold.models["threshold"]
        assert model.macro_f1.mean == 1.0 and model.macro_f1.sd is None
        (seed,) = model.seeds
        assert seed.test.confusion == ((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2))
        assert seed.test.macro_f1 == 1.0
        assert list(seed.sessions) == list(fold.test_ids)
        assert all(s.macro_f1 == 1.0 for s in seed.sessions.values())
        assert fold.test_windows == {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 2}
        assert fold.skipped == NO_SKIPS


def test_constant_fake_gives_the_hand_computed_macro_f1(two):
    root, _, _ = two
    result = compare(root, make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    for fold in result.folds:
        (seed,) = fold.models["threshold"].seeds
        # Every window predicted no_gesture: 2 per class in the test session.
        assert seed.test.confusion == ((0, 0, 0, 2), (0, 0, 0, 2), (0, 0, 0, 2), (0, 0, 0, 2))
        # no_gesture: precision 2/8, recall 1, F1 = 2 * 0.25 / 1.25 = 0.4; the others 0.
        assert seed.test.per_class.f1 == pytest.approx(
            {"push": 0.0, "slow_wave": 0.0, "fast_wave": 0.0, "no_gesture": 0.4})
        assert seed.test.macro_f1 == pytest.approx(0.1)
        assert seed.test.per_class.lowest_f1 == 0.0


def test_fit_sees_only_training_windows_and_predict_only_test_windows(two):
    root, ids, windows = two
    table = lookup(windows)
    calls = []
    log = []

    def make(model, rate_hz, seed):
        calls.append((model, rate_hz, seed))
        return Fake(constant_answer, log)

    result = compare(root, make=make, models=("threshold",))
    assert calls == [("threshold", windows.rate_hz, 0)] * 2
    for fold, (fit, predict) in zip(result.folds, zip(log[0::2], log[1::2])):
        assert fit[0] == "fit" and predict[0] == "predict"
        fitted = {table[x.tobytes()][1] for x in fit[1]}
        predicted = [table[x.tobytes()][1] for x in predict[1]]
        assert fitted == set(fold.train_ids)
        assert not fitted & set(fold.test_ids)
        assert set(predicted) == set(fold.test_ids)
        assert len(fit[1]) == 8 and len(predict[1]) == 8
        assert fit[2] == [table[x.tobytes()][0] for x in fit[1]]  # labels line up with X


def test_seed_dependent_fake_gives_five_seed_summaries_and_a_summed_matrix(two):
    root, _, windows = two
    perfect = perfect_answer(windows)

    def make(model, rate_hz, seed):
        return Fake(perfect if seed % 2 == 0 else constant_answer)

    result = compare(root, make=make, models=("cnn",))
    assert result.seeds == {"cnn": (0, 1, 2, 3, 4)}
    for fold in result.folds:
        model = fold.models["cnn"]
        assert [s.seed for s in model.seeds] == [0, 1, 2, 3, 4]
        assert model.macro_f1.n == 5
        # Seeds 0, 2, 4: 1.0; seeds 1, 3: 0.1. Mean 3.2 / 5 = 0.64.
        assert model.macro_f1.mean == pytest.approx(0.64)
        # Squared deviations 3 * 0.36^2 + 2 * 0.54^2 = 0.972; / 4 = 0.243.
        assert model.macro_f1.sd == pytest.approx(0.4929503, abs=1e-7)
        # Three diagonal matrices (2 per class) and two no_gesture columns (2 per class).
        assert model.summed_confusion == ((6, 0, 0, 4), (0, 6, 0, 4), (0, 0, 6, 4),
                                          (0, 0, 0, 10))
        (sid,) = fold.test_ids
        assert model.session_macro_f1[sid].n == 5
        assert model.session_macro_f1[sid].mean == pytest.approx(0.64)
    assert result.notes == (NOTE_NO_REFERENCE,)
    assert all(fold.differences == {} for fold in result.folds)


def test_difference_is_model_minus_threshold_and_mantis_gets_the_weights(two):
    root, _, windows = two
    perfect = perfect_answer(windows)
    calls = []

    def make(model, rate_hz, seed, **kwargs):
        calls.append((model, seed, kwargs))
        return Fake(constant_answer if model == "threshold" else perfect)

    result = compare(root, make=make, mantis_weights="weights-folder")
    assert result.notes == ()
    for fold in result.folds:
        assert fold.models["threshold"].macro_f1.mean == pytest.approx(0.1)
        assert fold.differences == pytest.approx({"cnn": 0.9, "mantis": 0.9})
    per_fold = [("threshold", 0, {})] + [("cnn", s, {}) for s in range(5)] \
        + [("mantis", 0, {"mantis_weights": "weights-folder"})]
    assert calls == per_fold * 2


@pytest.fixture
def fixed_module(monkeypatch):
    """A stand-in for gestura.models.fixed (not on main yet, and it needs torch for the CNN):
    its make_recognizer records every call and returns a constant fake."""
    made = []

    def make_recognizer(model, rate_hz, seed=0, *, mantis_weights=None):
        made.append((model, seed, mantis_weights))
        return Fake(constant_answer)

    module = types.ModuleType("gestura.models.fixed")
    module.make_recognizer = make_recognizer
    monkeypatch.setitem(sys.modules, "gestura.models.fixed", module)
    return made


def test_default_make_without_mantis_weights_stops_before_any_session_is_loaded(
        tmp_path, fixed_module):
    missing = str(tmp_path / "no such dataset")  # loading it would fail differently
    with pytest.raises(ValueError, match="mantis_weights.*--mantis-weights"):
        compare(missing)
    with pytest.raises(ValueError, match="mantis_weights"):
        compare(missing, models=("threshold", "mantis"))
    assert fixed_module == []


def test_default_make_gets_the_mantis_weights_and_needs_none_without_mantis(two, fixed_module):
    root, _, _ = two
    compare(root, models=("threshold", "mantis"), mantis_weights="weights-folder")
    assert fixed_module == [("threshold", 0, None), ("mantis", 0, "weights-folder")] * 2
    fixed_module.clear()
    compare(root, models=("threshold",))
    assert fixed_module == [("threshold", 0, None)] * 2


def test_a_fake_make_does_not_need_mantis_weights(two):
    root, _, _ = two
    result = compare(root, make=lambda model, rate_hz, seed, **kwargs: Fake(constant_answer),
                     models=("threshold", "mantis"))
    assert [f.models["mantis"].macro_f1.mean for f in result.folds] == pytest.approx([0.1, 0.1])


def test_default_seeds():
    assert DEFAULT_SEEDS == {"threshold": (0,), "cnn": (0, 1, 2, 3, 4), "mantis": (0,)}


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """P1 recorded by P2 in the room, with trial 4 (no_gesture) losing 40 % of its ids; P2
    self-recorded. Holding out P2 leaves no training session (recorder rule)."""
    root = tmp_path_factory.mktemp("recorded")
    ids = {"P1": add_session(root, "P1", 0, recorder="P2", drop_in_trials=[4]),
           "P2": add_session(root, "P2", 1)}
    return str(root), ids


def test_dropped_ids_are_counted_and_the_fold_still_passes(recorded):
    root, ids = recorded
    result = compare(root, make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    (fold,) = result.folds
    assert fold.held_out == "P1" and fold.test_ids == (ids["P1"],)
    assert fold.skipped == {**NO_SKIPS, "missing_ids": 1}
    assert fold.test_windows == {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 1}
    (seed,) = fold.models["threshold"].seeds
    # no_gesture: precision 1/7, recall 1, F1 = 2 * (1/7) / (8/7) = 0.25; mean over 4 = 0.0625.
    assert seed.test.macro_f1 == pytest.approx(0.0625)


def test_a_fold_rejected_by_the_recorder_rule_gives_no_result(recorded):
    root, ids = recorded
    result = compare(root, make=lambda model, rate_hz, seed: Fake(constant_answer),
                     models=("threshold",))
    assert [f.held_out for f in result.folds] == ["P1"]
    (rejected,) = result.rejected
    assert rejected.fold.held_out == "P2"
    assert rejected.fold.excluded == ((ids["P1"], "held_out_recorder"),)
    assert rejected.failures == (CheckFailure(0, "the fold is not usable: no training sessions"),)


def test_a_fold_with_validation_sessions_stops_with_the_fr_25_error(tmp_path):
    for i, participant in enumerate(("P1", "P2", "P3")):
        add_session(tmp_path, participant, i, counts={"push": 1, "no_gesture": 1})
    calls = []

    def make(model, rate_hz, seed):
        calls.append(model)
        return Fake(constant_answer)

    with pytest.raises(NotImplementedError, match="FR-25.*Sprint 6"):
        compare(str(tmp_path), make=make, models=("threshold",))
    assert calls == []
