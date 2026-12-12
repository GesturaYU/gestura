"""The fixed Sprint 5 settings of the three recognizers (gestura.models.fixed).

Sprint 5 has no validation data, so the settings are fixed in advance (Confluence: Sprint 5
Fixed Model Settings). make_recognizer gives every model the same call for the GES-90 runner;
these tests pin the values to that page so that a change of a recognizer default cannot change
the Sprint 5 models without a failing test.
"""
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed; install requirements-models.txt")

from gestura.models import cnn, fixed  # noqa: E402
from gestura.models.cnn import CnnRecognizer  # noqa: E402
from gestura.models.fixed import (FIXED_SETTINGS, MANTIS_REVISION, MAX_SEED, MODELS,  # noqa: E402
                                  make_recognizer)
from gestura.models.mantis import MantisRecognizer  # noqa: E402
from gestura.models.threshold import CLASS_LABELS, ThresholdRecognizer  # noqa: E402
from gestura.processing import load_session, load_windows  # noqa: E402
from gestura.processing.synthetic import make_synthetic_session  # noqa: E402

RATE_HZ = 50.0
REVISION = "bc7d5ab40c02133386a28e2c127f35c17c86901d"
WEIGHTS_SHA256 = "d5077b60438c477a627feeef0e7365588bdb351eaa5b5bcfb0b3d5fc5804f8c8"
PINNED_SHA256 = fixed.MANTIS_SHA256  # read before the fixture below replaces it


@pytest.fixture(autouse=True)
def _accept_the_test_weights(monkeypatch):
    """The test folders hold an empty weights file; its hash takes the place of the real one."""
    monkeypatch.setattr(fixed, "MANTIS_SHA256", hashlib.sha256(b"").hexdigest())


def _weights_folder(root, revision=REVISION):
    """A folder laid out like a huggingface_hub snapshot of Mantis-8M (contents not loaded)."""
    folder = Path(root) / "models--paris-noah--Mantis-8M" / "snapshots" / revision
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"")
    return folder


# The values of the Confluence page.

def test_the_models_are_the_three_recognizers():
    assert MODELS == ("threshold", "cnn", "mantis")


def test_the_cnn_settings_are_those_of_the_settings_page():
    assert FIXED_SETTINGS["cnn"] == {
        "max_epochs": 40, "learning_rate": 1e-3, "weight_decay": 1e-2, "batch_size": 32,
        "dropout": 0.4, "channels": 64, "n_blocks": 4, "kernel_size": 7,
        "augment_shift": True, "augment_scale": True, "augment_mask": True,
        "num_threads": 1, "per_packet_gain": False}


def test_the_mantis_settings_are_those_of_the_settings_page():
    assert FIXED_SETTINGS["mantis"] == {
        "mode": "frozen", "n_channels": 8, "C": 10.0, "num_threads": 1,
        "per_packet_gain": False}
    assert MANTIS_REVISION == REVISION
    assert PINNED_SHA256 == WEIGHTS_SHA256


def test_the_threshold_settings_are_those_of_the_settings_page():
    assert FIXED_SETTINGS["threshold"] == {"per_packet_gain": False}


# make_recognizer.

def test_the_cnn_gets_the_fixed_settings_and_the_given_seed():
    rec = make_recognizer("cnn", RATE_HZ, seed=3)
    assert isinstance(rec, CnnRecognizer)
    assert rec.seed == 3 and rec.rate_hz == RATE_HZ
    for name, value in FIXED_SETTINGS["cnn"].items():
        assert rec.settings[name] == value, name
    assert rec.settings["device"] == "cpu"


def test_mantis_gets_the_fixed_settings_the_seed_and_the_weights(tmp_path):
    folder = _weights_folder(tmp_path)
    rec = make_recognizer("mantis", RATE_HZ, seed=2, mantis_weights=folder)
    assert isinstance(rec, MantisRecognizer)
    assert rec.seed == 2
    for name, value in FIXED_SETTINGS["mantis"].items():
        assert rec.settings[name] == value, name
    assert Path(rec.settings["weights"]) == folder


def test_the_threshold_rule_takes_a_seed_and_ignores_it():
    # The rule is deterministic; the seed is accepted so the runner can call every model alike.
    a = make_recognizer("threshold", RATE_HZ, seed=0)
    b = make_recognizer("threshold", RATE_HZ, seed=4)
    assert isinstance(a, ThresholdRecognizer) and isinstance(b, ThresholdRecognizer)
    assert a.per_packet_gain is False and b.per_packet_gain is False


def test_each_call_gives_a_new_recognizer():
    assert make_recognizer("cnn", RATE_HZ) is not make_recognizer("cnn", RATE_HZ)


def test_changing_the_returned_settings_does_not_change_the_fixed_settings():
    rec = make_recognizer("cnn", RATE_HZ)
    rec.settings["max_epochs"] = 1
    assert FIXED_SETTINGS["cnn"]["max_epochs"] == 40
    assert make_recognizer("cnn", RATE_HZ).settings["max_epochs"] == 40


def test_an_unknown_model_is_refused_with_the_known_names():
    with pytest.raises(ValueError, match="threshold, cnn, mantis"):
        make_recognizer("svm", RATE_HZ)


@pytest.mark.parametrize("seed", [-1, 1.5, True, "0"])
def test_a_bad_seed_is_refused_for_every_model(seed, tmp_path):
    folder = _weights_folder(tmp_path)
    for model in MODELS:
        with pytest.raises(ValueError, match="seed"):
            make_recognizer(model, RATE_HZ, seed=seed, mantis_weights=folder)


def test_mantis_without_weights_is_refused():
    # Random weights would not be the fixed setting; nothing is downloaded here.
    with pytest.raises(ValueError, match="mantis_weights"):
        make_recognizer("mantis", RATE_HZ)


def test_mantis_weights_of_another_revision_are_refused(tmp_path):
    folder = _weights_folder(tmp_path, revision="0" * 40)
    with pytest.raises(ValueError, match=REVISION[:10]):
        make_recognizer("mantis", RATE_HZ, mantis_weights=folder)


def test_mantis_weights_outside_a_hub_snapshot_are_accepted(tmp_path):
    # A copied folder has no revision in its path; its file is still checked by SHA-256.
    folder = tmp_path / "Mantis-8M"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"")
    rec = make_recognizer("mantis", RATE_HZ, mantis_weights=folder)
    assert Path(rec.settings["weights"]) == folder


@pytest.mark.parametrize("name", [f"snapshots/{REVISION}", "Mantis-8M"])
def test_other_weights_are_refused_whatever_the_folder_is_called(name, tmp_path):
    folder = tmp_path / name
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="SHA-256"):
        make_recognizer("mantis", RATE_HZ, mantis_weights=folder)


def test_a_weights_folder_that_does_not_exist_is_named_in_the_error(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        make_recognizer("mantis", RATE_HZ, mantis_weights=tmp_path / "missing")


def test_weights_given_to_another_model_are_refused(tmp_path):
    folder = _weights_folder(tmp_path)
    for model in ("threshold", "cnn"):
        with pytest.raises(ValueError, match="mantis_weights"):
            make_recognizer(model, RATE_HZ, mantis_weights=folder)


def test_the_seed_limit_is_that_of_the_networks():
    assert MAX_SEED == cnn.MAX_SEED


def test_every_model_gets_the_given_rate(tmp_path):
    folder = _weights_folder(tmp_path)
    for model in MODELS:
        kwargs = {"mantis_weights": folder} if model == "mantis" else {}
        assert make_recognizer(model, 40.0, **kwargs).rate_hz == 40.0, model


def test_the_given_device_reaches_the_networks(tmp_path, monkeypatch):
    # The recognizers refuse "cuda" on a machine without it; here nothing runs on the device.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    folder = _weights_folder(tmp_path)
    for model, kwargs in (("cnn", {}), ("mantis", {"mantis_weights": folder})):
        rec = make_recognizer(model, RATE_HZ, device="cuda", **kwargs)
        assert rec.settings["device"] == "cuda", model


def test_the_device_can_be_chosen_for_the_networks_only():
    assert make_recognizer("cnn", RATE_HZ, device="cpu").settings["device"] == "cpu"
    with pytest.raises(ValueError, match="device"):
        make_recognizer("threshold", RATE_HZ, device="cuda")


# The runner's calls on GES-87 windows: fit on the training session only, predict in order.

@pytest.fixture(scope="module")
def two_sessions(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    start = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    counts = {"push": 3, "slow_wave": 3, "fast_wave": 3, "no_gesture": 3}
    folders = [make_synthetic_session(root, counts=counts, seed=60 + k, gain_jitter=0.03,
                                      start_utc=start + timedelta(days=k)) for k in range(2)]
    windows = load_windows(folders)
    ids = [load_session(f).session_id for f in folders]
    return windows.of_sessions([ids[0]]), windows.of_sessions([ids[1]])


def test_the_threshold_rule_fits_and_predicts_on_one_training_session(two_sessions):
    train, test = two_sessions
    rec = make_recognizer("threshold", train.rate_hz, seed=0)
    rec.fit(train.X, train.class_label)
    predicted = rec.predict(test.X)
    assert predicted.shape == (len(test),)
    assert set(predicted) <= set(CLASS_LABELS)


def test_the_cnn_fits_and_predicts_on_one_training_session(two_sessions):
    train, test = two_sessions
    rec = make_recognizer("cnn", train.rate_hz, seed=1)
    rec.fit(train.X, train.class_label)
    predicted = rec.predict(test.X)
    proba = rec.predict_proba(test.X)
    assert predicted.shape == (len(test),)
    assert set(predicted) <= set(CLASS_LABELS)
    assert proba.shape == (len(test), len(CLASS_LABELS))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    assert np.array_equal(predicted, np.asarray(CLASS_LABELS)[proba.argmax(axis=1)])
