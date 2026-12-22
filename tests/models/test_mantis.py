import ast
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed; install requirements-models.txt")
pytest.importorskip("mantis", reason="mantis-tsfm not installed; install requirements-models.txt")

import gestura.models.mantis as mantis_module  # noqa: E402
from gestura.models.mantis import SEQ_LEN, MantisRecognizer  # noqa: E402
from gestura.models.threshold import CLASS_LABELS, macro_f1  # noqa: E402

from synthetic import RATE_HZ, make_set, split_receivers  # noqa: E402

# Few windows, few subcarriers and two Mantis channels: the encoder has 8 M parameters and runs
# once per channel, so this keeps every fit around a second. Four threads only for speed; the
# same seed and thread count give the same model (tested below).
N_SUB = 6
TINY = {"n_channels": 2, "max_epochs": 1, "patience": 1, "batch_size": 4, "num_threads": 4}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No test may reach the Hugging Face hub."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def data(seed, per_class_train=3, per_class_val=2, n_subcarriers=N_SUB, **kwargs):
    rng = np.random.default_rng(seed)
    x_train, y_train = make_set(per_class_train, rng, n_subcarriers, **kwargs)
    x_val, y_val = make_set(per_class_val, rng, n_subcarriers, **kwargs)
    return x_train, y_train, x_val, y_val


def fitted(seed=0, mode="frozen", **settings):
    rec = MantisRecognizer(rate_hz=RATE_HZ, seed=seed, mode=mode, **{**TINY, **settings})
    return rec.fit(*data(100 + seed))


def _windows(n=1, n_subcarriers=N_SUB):
    x, _ = make_set(n, np.random.default_rng(70), n_subcarriers)
    return x


def _random_weights_folder(path, seed=0):
    """A folder laid out like the Mantis-8M download, holding randomly initialised weights.

    Like the published file (revision bc7d5ab), the keys use the legacy 'vit_unit.' names and
    the two constant 'scales' buffers of the scalar encoders are not stored.
    """
    from mantis.architecture import MantisV1
    from safetensors.torch import save_file
    torch.manual_seed(seed)
    state = MantisV1(device="cpu").state_dict()
    stored = {k.replace("transf_unit.", "vit_unit."): v.contiguous() for k, v in state.items()
              if not k.endswith(".scales")}
    path.mkdir(parents=True, exist_ok=True)
    save_file(stored, str(path / "model.safetensors"))
    return path, state


# Where huggingface_hub keeps the pinned download; the optional test below is skipped without it.
REAL_WEIGHTS = (Path.home() / ".cache" / "huggingface" / "hub" / "models--paris-noah--Mantis-8M"
                / "snapshots" / "bc7d5ab40c02133386a28e2c127f35c17c86901d")


# Settings.

def test_the_pretraining_length_is_used():
    # Mantis was pre-trained on 512 samples and needs a multiple of its 32 patches.
    assert SEQ_LEN == 512


@pytest.mark.parametrize("rate_hz", [0, -50.0, np.nan, "50", None])
def test_a_rate_that_is_not_a_positive_number_is_an_error(rate_hz):
    with pytest.raises(ValueError, match="rate"):
        MantisRecognizer(rate_hz=rate_hz)


@pytest.mark.parametrize("setting", [
    {"mode": "linear_probe"},
    {"mode": None},
    {"n_channels": 0},
    {"n_channels": True},
    {"n_channels": "8"},
    {"n_channels": 2.0},
    {"batch_size": 0},
    {"max_epochs": -1},
    {"patience": 0},
    {"num_threads": 0},
    {"learning_rate": 0.0},
    {"learning_rate": "fast"},
    {"weight_decay": -0.1},
    {"weight_decay": True},
    {"device": "tpu"},
    {"seed": -1},
    {"seed": 1.5},
    {"seed": True},
    {"weights": 3},
    {"per_packet_gain": 1},  # a plain bool only, so that 0, 1 or "no" are not guessed
    {"per_packet_gain": "no"},
    {"per_packet_gain": None},
])
def test_invalid_settings_give_a_clear_error(setting):
    name = next(iter(setting))
    with pytest.raises(ValueError, match=name):
        MantisRecognizer(rate_hz=RATE_HZ, **setting)


def test_a_missing_weights_folder_gives_a_clear_error_naming_it(tmp_path):
    missing = tmp_path / "Mantis-8M"
    with pytest.raises(ValueError, match="Mantis-8M does not exist"):
        MantisRecognizer(rate_hz=RATE_HZ, weights=missing)


def test_a_weights_folder_without_the_weights_file_gives_a_clear_error(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="model.safetensors"):
        MantisRecognizer(rate_hz=RATE_HZ, weights=tmp_path)


def test_damaged_weights_give_a_clear_error_naming_the_folder(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=tmp_path, **TINY)
    with pytest.raises(ValueError, match=str(tmp_path).replace("\\", "\\\\")):
        rec.fit(*data(1))


def test_weights_of_another_architecture_give_a_clear_error(tmp_path):
    from safetensors.torch import save_file
    save_file({"layer.weight": torch.zeros(3, 3)}, str(tmp_path / "model.safetensors"))
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=tmp_path, **TINY)
    with pytest.raises(ValueError, match="do not fit"):
        rec.fit(*data(2))


def test_weights_from_a_local_folder_are_used_without_the_hub(tmp_path, monkeypatch):
    # The encoder must hold exactly the weights of the folder, loaded without any hub call.
    import huggingface_hub
    from mantis.architecture import MantisV1

    def no_hub(*args, **kwargs):
        raise AssertionError("the Hugging Face hub was called")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_hub)
    monkeypatch.setattr(MantisV1, "from_pretrained", no_hub)
    folder, state = _random_weights_folder(tmp_path / "Mantis-8M", seed=5)
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY).fit(*data(3))
    got = rec.encoder_.state_dict()
    assert set(got) == set(state)
    for key in state:
        torch.testing.assert_close(got[key], state[key], rtol=0, atol=0, msg=key)


def test_a_config_for_another_architecture_gives_a_clear_error(tmp_path):
    folder, _ = _random_weights_folder(tmp_path / "w")
    (folder / "config.json").write_text(json.dumps({"hidden_dim": 512}), encoding="utf-8")
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY)
    with pytest.raises(ValueError, match="hidden_dim"):
        rec.fit(*data(4))


@pytest.mark.skipif(not (REAL_WEIGHTS / "model.safetensors").is_file(),
                    reason=f"pre-trained Mantis-8M weights not downloaded to {REAL_WEIGHTS}")
def test_the_published_mantis_8m_weights_load_offline(monkeypatch):
    import huggingface_hub

    def no_hub(*args, **kwargs):
        raise AssertionError("the Hugging Face hub was called")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_hub)
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=REAL_WEIGHTS, **TINY).fit(*data(5))
    assert sum(p.numel() for p in rec.encoder_.parameters()) == 8_103_936
    assert rec.predict(_windows()).shape == (4,)


# Fitting and predicting.

def test_predict_before_fit_is_an_error():
    with pytest.raises(RuntimeError, match="fit"):
        MantisRecognizer(rate_hz=RATE_HZ).predict(_windows())


@pytest.mark.parametrize("mode", ["frozen", "finetune"])
def test_probabilities_sum_to_one_and_their_argmax_is_the_prediction(mode):
    rec = fitted(seed=1, mode=mode)
    x = _windows(2)
    proba = rec.predict_proba(x)
    assert proba.shape == (8, 4)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    assert np.all(proba >= 0)
    np.testing.assert_array_equal(np.array(CLASS_LABELS)[proba.argmax(axis=1)], rec.predict(x))


@pytest.mark.parametrize("mode", ["frozen", "finetune"])
def test_the_same_seed_gives_identical_predictions(mode):
    x = _windows(1)
    a = fitted(seed=2, mode=mode).predict_proba(x)
    b = fitted(seed=2, mode=mode).predict_proba(x)
    np.testing.assert_array_equal(a, b)


def test_a_different_seed_gives_a_different_model():
    # A seed that is stored but not used would make the run record lie.
    x = _windows(1)
    d = data(9)
    a = MantisRecognizer(rate_hz=RATE_HZ, seed=1, **TINY).fit(*d).predict_proba(x)
    b = MantisRecognizer(rate_hz=RATE_HZ, seed=2, **TINY).fit(*d).predict_proba(x)
    assert not np.allclose(a, b)


def test_fit_does_not_change_the_global_random_state():
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    fitted(seed=3)
    np.testing.assert_array_equal(torch.rand(3), expected)


def test_the_frozen_mode_does_not_change_the_encoder(tmp_path):
    folder, state = _random_weights_folder(tmp_path / "w", seed=6)
    rec = MantisRecognizer(rate_hz=RATE_HZ, seed=4, weights=folder, **TINY).fit(*data(10))
    for key, value in state.items():
        torch.testing.assert_close(rec.encoder_.state_dict()[key], value, rtol=0, atol=0)


def test_the_finetune_mode_changes_the_encoder(tmp_path):
    folder, state = _random_weights_folder(tmp_path / "w", seed=6)
    rec = MantisRecognizer(rate_hz=RATE_HZ, seed=4, weights=folder, mode="finetune", **TINY)
    rec.fit(*data(10))
    changed = [k for k, v in state.items() if not torch.equal(rec.encoder_.state_dict()[k], v)]
    assert any(k.startswith("transf_unit.") for k in changed)


# Channel reduction and resizing.

def test_the_projection_is_the_package_projector_fitted_on_the_training_windows():
    # Same PCA as MultichannelProjector on the prepared training windows, applied the same way.
    from mantis.adapters import MultichannelProjector
    x_train, y_train, x_val, y_val = data(11)
    rec = MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val, y_val)
    z = mantis_module._prepare(x_train, False)[0]  # (windows, channels, time)
    reference = MultichannelProjector(2, base_projector="pca")
    reference.fit(z)
    np.testing.assert_allclose(mantis_module._project(z, *rec.projection_), reference.transform(z),
                               rtol=1e-6, atol=1e-9)


def test_validation_windows_do_not_reach_the_projection_or_the_scaler():
    # Same training windows, completely different validation sets (one with shuffled labels).
    rng = np.random.default_rng(12)
    x_train, y_train, _, _ = data(13)
    x_a, y_a = make_set(2, rng, N_SUB)
    x_b, y_b = make_set(3, rng, N_SUB)
    a = MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_a, y_a)
    b = MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_b, rng.permutation(y_b))
    for got, expected in zip(a.projection_, b.projection_):
        np.testing.assert_array_equal(got, expected)
    for key in ("0.mean", "0.scale"):
        torch.testing.assert_close(a.head_.state_dict()[key], b.head_.state_dict()[key],
                                   rtol=0, atol=0)


def test_validation_windows_never_change_the_finetune_training_trajectory():
    rng = np.random.default_rng(14)
    x_train, y_train, _, _ = data(15, per_class_train=2)
    x_a, y_a = make_set(2, rng, N_SUB)
    x_b, y_b = make_set(3, rng, N_SUB)
    settings = {**TINY, "max_epochs": 2, "patience": 2, "mode": "finetune"}
    a = MantisRecognizer(rate_hz=RATE_HZ, **settings).fit(x_train, y_train, x_a, y_a)
    b = MantisRecognizer(rate_hz=RATE_HZ, **settings).fit(x_train, y_train, x_b,
                                                          rng.permutation(y_b))
    assert [h["train_loss"] for h in a.history_] == [h["train_loss"] for h in b.history_]


def test_the_regularisation_is_chosen_by_validation_macro_f1():
    x_train, y_train, x_val, y_val = data(16)
    rec = MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val, y_val)
    assert rec.c_ in mantis_module.C_GRID
    assert set(rec.c_scores_) == set(mantis_module.C_GRID)
    assert rec.val_macro_f1_ == pytest.approx(max(rec.c_scores_.values()))
    assert rec.c_scores_[rec.c_] == rec.val_macro_f1_
    # Measured again from the kept classifier, not taken from the search.
    assert macro_f1(y_val, rec.predict(x_val)) == pytest.approx(rec.val_macro_f1_)


def test_the_best_validation_score_chooses_c_and_a_tie_keeps_the_smaller_c(monkeypatch):
    # On tiny synthetic data every C gives the same score, so the choice is driven here by
    # fixed scores, one per C in grid order: the best (0.9) comes twice.
    scores = iter([0.2, 0.9, 0.5, 0.9, 0.1])
    monkeypatch.setattr(mantis_module, "macro_f1", lambda y_true, y_pred: next(scores))
    rec = MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(*data(29))
    assert rec.c_ == mantis_module.C_GRID[1]
    assert rec.val_macro_f1_ == 0.9


def test_windows_are_resized_to_the_pretraining_length():
    x = np.random.default_rng(17).normal(size=(2, 3, 150))
    out = mantis_module._resize(x)
    assert out.shape == (6, 1, SEQ_LEN)
    # Linear interpolation as in the mantis-tsfm README (align_corners=False): output sample i
    # is read at input position (i + 0.5) * 150 / 512 - 0.5, held at the ends. Series 4 is
    # window 1, channel 1 (window by window).
    position = np.clip((np.arange(SEQ_LEN) + 0.5) * 150 / SEQ_LEN - 0.5, 0, 149)
    np.testing.assert_allclose(out[4, 0].numpy(), np.interp(position, np.arange(150), x[1, 1]),
                               rtol=1e-5, atol=1e-5)


def test_more_channels_than_the_windows_have_is_an_error():
    rec = MantisRecognizer(rate_hz=RATE_HZ, **{**TINY, "n_channels": N_SUB + 1})
    with pytest.raises(ValueError, match="n_channels"):
        rec.fit(*data(18))


def test_a_gain_change_per_packet_does_not_change_the_prediction():
    rec = fitted(seed=5, per_packet_gain=True)
    x = _windows(1)
    gain = np.random.default_rng(19).uniform(0.5, 2.0, (x.shape[0], x.shape[1], 1))
    np.testing.assert_allclose(rec.predict_proba(x * gain), rec.predict_proba(x),
                               rtol=1e-4, atol=1e-5)


# Input checks.

@pytest.fixture(scope="module")
def trained():
    rec = MantisRecognizer(rate_hz=RATE_HZ, seed=12, **TINY)
    return rec.fit(*data(112))


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_missing_or_infinite_values_give_a_clear_error(trained, value):
    x = _windows()
    x[0, 10, 2] = value
    with pytest.raises(ValueError, match="finite"):
        trained.predict(x)


def test_no_windows_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match="no windows"):
        trained.predict(_windows()[:0])


def test_complex_csi_instead_of_amplitude_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match="amplitude"):
        trained.predict(_windows().astype(complex))


@pytest.mark.parametrize("ndim", [2, 5])
def test_windows_of_the_wrong_dimension_give_a_clear_error(trained, ndim):
    x = _windows()
    x = x[0] if ndim == 2 else x[:, None, None]
    with pytest.raises(ValueError, match="shape"):
        trained.predict(x)


def test_a_window_of_one_time_sample_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match="too short"):
        trained.predict(_windows()[:, :1, :])


def test_too_few_subcarriers_give_a_clear_error(trained):
    with pytest.raises(ValueError, match="subcarriers"):
        trained.predict(_windows()[:, :, :1])


def test_another_subcarrier_count_at_prediction_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match=f"{N_SUB} subcarriers"):
        trained.predict(_windows(n_subcarriers=N_SUB + 2))


def test_another_window_length_at_prediction_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match="150 time samples"):
        trained.predict(_windows()[:, :100, :])


def test_another_receiver_count_at_prediction_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match="1 receivers"):
        trained.predict(split_receivers(_windows(n_subcarriers=2 * N_SUB), 2))


def test_training_and_validation_with_different_shapes_is_an_error():
    x_train, y_train, x_val, y_val = data(20)
    with pytest.raises(ValueError, match="time samples"):
        MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val[:, :100], y_val)


def test_unknown_class_label_is_an_error():
    x_train, y_train, x_val, y_val = data(21)
    y_train = y_train.astype(object)
    y_train[0] = "double_push"
    with pytest.raises(ValueError, match="double_push"):
        MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val, y_val)


@pytest.mark.parametrize("split", ["training", "validation"])
def test_a_split_without_every_class_is_an_error(split):
    x_train, y_train, x_val, y_val = data(22)
    keep_t = y_train != "push" if split == "training" else np.ones(len(y_train), bool)
    keep_v = y_val != "push" if split == "validation" else np.ones(len(y_val), bool)
    with pytest.raises(ValueError, match=f"{split}.*push"):
        MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train[keep_t], y_train[keep_t],
                                                      x_val[keep_v], y_val[keep_v])


def test_two_receivers_are_trained_and_a_gain_change_on_one_does_not_matter():
    x_train, y_train, x_val, y_val = data(23, n_subcarriers=2 * N_SUB)
    rec = MantisRecognizer(rate_hz=RATE_HZ, per_packet_gain=True, **TINY)
    rec.fit(split_receivers(x_train, 2), y_train, split_receivers(x_val, 2), y_val)
    x = split_receivers(_windows(n_subcarriers=2 * N_SUB), 2)
    changed = x.copy()
    changed[:, 1] *= np.random.default_rng(24).uniform(0.2, 5.0, (len(x), 150, 1))
    np.testing.assert_allclose(rec.predict_proba(changed), rec.predict_proba(x),
                               rtol=1e-4, atol=1e-5)


# Learning. With random encoder weights (no download), 6 training windows per class, 2 channels
# and 100 test windows, seeds 0-5 reach 0.81-0.96 (frozen) and 0.67-0.89 (finetune, 3 epochs);
# the bars below leave margin for any of them while chance (0.25) fails. Four threads only for
# speed: the same accuracies were measured with one.

@pytest.mark.parametrize("mode, epochs, bar", [("frozen", 1, 0.7), ("finetune", 3, 0.5)])
def test_learns_the_synthetic_classes_above_chance_with_random_weights(mode, epochs, bar):
    rng = np.random.default_rng(100)
    x_train, y_train = make_set(6, rng, N_SUB)
    x_val, y_val = make_set(3, rng, N_SUB)
    x_test, y_test = make_set(25, np.random.default_rng(2), N_SUB)
    rec = MantisRecognizer(rate_hz=RATE_HZ, seed=0, mode=mode, n_channels=2, batch_size=4,
                           max_epochs=epochs, patience=epochs, num_threads=4)
    rec.fit(x_train, y_train, x_val, y_val)
    assert np.mean(rec.predict(x_test) == y_test) >= bar


# Saving and loading.

def _record(path):
    return json.loads((path / mantis_module.RECORD_FILE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def finetuned():
    return MantisRecognizer(rate_hz=RATE_HZ, seed=13, mode="finetune", **TINY).fit(*data(113))


@pytest.mark.parametrize("which", ["trained", "finetuned"])
def test_a_saved_model_loads_and_predicts_identically(request, tmp_path, which):
    rec = request.getfixturevalue(which)
    rec.save(tmp_path / "run", dataset_version="synthetic-v1")
    loaded = MantisRecognizer.load(tmp_path / "run")
    x = _windows(2)
    np.testing.assert_array_equal(loaded.predict_proba(x), rec.predict_proba(x))
    np.testing.assert_array_equal(loaded.predict(x), rec.predict(x))
    assert loaded.settings == rec.settings
    assert (loaded.seed, loaded.rate_hz) == (rec.seed, rec.rate_hz)


def test_a_model_trained_from_a_weights_folder_loads_without_that_folder(tmp_path):
    folder, _ = _random_weights_folder(tmp_path / "Mantis-8M")
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY).fit(*data(25))
    rec.save(tmp_path / "run", dataset_version="synthetic-v1")
    (folder / "model.safetensors").unlink()
    folder.rmdir()
    loaded = MantisRecognizer.load(tmp_path / "run")
    x = _windows()
    np.testing.assert_array_equal(loaded.predict_proba(x), rec.predict_proba(x))
    assert loaded.settings["weights"] == str(folder)


def test_the_run_record_of_a_random_init_model(trained, tmp_path, monkeypatch):
    monkeypatch.setattr(mantis_module, "_code_state", lambda repo: ("abc123", True))
    trained.save(tmp_path, dataset_version="synthetic-v1", extra={"split": "GES-86 v0"})
    record = _record(tmp_path)
    assert record["model"] == "mantis"
    assert record["settings"]["mode"] == "frozen"
    assert record["settings"]["n_channels"] == 2
    assert record["weights_source"] == "random-init"
    assert record["pretrained"] is False
    assert record["hf_repo_id"] == "paris-noah/Mantis-8M"
    assert record["hf_revision"] is None
    assert record["weights_sha256"] is None
    assert (record["code_commit"], record["code_dirty"]) == ("abc123", True)
    assert record["seed"] == 12
    assert record["rate_hz"] == RATE_HZ
    assert (record["n_receivers"], record["n_subcarriers"], record["n_time_samples"]) == (
        1, N_SUB, 150)
    assert record["seq_len"] == SEQ_LEN
    assert record["class_labels"] == list(CLASS_LABELS)
    assert record["dataset_version"] == "synthetic-v1"
    assert record["val_macro_f1"] == pytest.approx(trained.val_macro_f1_)
    assert record["c"] == trained.c_
    assert record["extra"] == {"split": "GES-86 v0"}


def test_the_run_record_names_the_library_versions(trained, tmp_path):
    import importlib.metadata
    import platform
    import sklearn
    trained.save(tmp_path, dataset_version="synthetic-v1")
    assert _record(tmp_path)["versions"] == {
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "scikit-learn": sklearn.__version__,
        "mantis-tsfm": importlib.metadata.version("mantis-tsfm")}


def test_the_run_record_of_a_finetuned_model_names_its_epochs(finetuned, tmp_path):
    finetuned.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    assert record["settings"]["mode"] == "finetune"
    assert record["best_epoch"] == finetuned.best_epoch_
    assert record["epochs_trained"] == finetuned.epochs_trained_
    assert record["c"] is None


def test_the_run_record_names_the_pretrained_weights_and_their_revision(tmp_path):
    import hashlib
    sha = "bc7d5ab40c02133386a28e2c127f35c17c86901d"
    folder, _ = _random_weights_folder(tmp_path / "hub" / "snapshots" / sha)
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY).fit(*data(26))
    rec.save(tmp_path / "run", dataset_version="synthetic-v1")
    record = _record(tmp_path / "run")
    assert record["weights_source"] == str(folder)
    assert record["pretrained"] is True
    assert record["hf_revision"] == sha
    expected = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    assert record["weights_sha256"] == expected


def test_a_weights_folder_outside_the_hub_cache_has_an_unknown_revision(tmp_path):
    folder, _ = _random_weights_folder(tmp_path / "Mantis-8M")
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY).fit(*data(27))
    rec.save(tmp_path / "run", dataset_version="synthetic-v1")
    assert _record(tmp_path / "run")["hf_revision"] == "unknown"


def test_no_window_data_is_saved(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [mantis_module.RECORD_FILE, mantis_module.WEIGHTS_FILE])
    assert (tmp_path / mantis_module.RECORD_FILE).stat().st_size < 4096
    state = torch.load(tmp_path / mantis_module.WEIGHTS_FILE, weights_only=True)
    expected = (sum(t.numel() for t in trained.encoder_.state_dict().values())
                + sum(t.numel() for t in trained.head_.state_dict().values())
                + sum(a.size for a in trained.projection_))
    assert sum(t.numel() for t in state.values()) == expected


def test_saving_before_fit_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="fit"):
        MantisRecognizer(rate_hz=RATE_HZ).save(tmp_path, dataset_version="synthetic-v1")


@pytest.mark.parametrize("version", ["", None])
def test_the_dataset_version_is_required(trained, tmp_path, version):
    with pytest.raises(ValueError, match="dataset_version"):
        trained.save(tmp_path, dataset_version=version)


def test_extra_that_cannot_be_written_as_json_is_an_error_and_nothing_is_saved(trained, tmp_path):
    with pytest.raises(ValueError, match="extra"):
        trained.save(tmp_path / "run", dataset_version="synthetic-v1", extra={"x": float("nan")})
    assert not (tmp_path / "run").exists()


def test_saving_does_not_overwrite_an_earlier_run(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    with pytest.raises(FileExistsError):
        trained.save(tmp_path, dataset_version="synthetic-v2")
    assert _record(tmp_path)["dataset_version"] == "synthetic-v1"


def test_a_failure_while_saving_leaves_no_half_written_run(trained, tmp_path, monkeypatch):
    def disk_full(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(Path, "write_text", disk_full)
    with pytest.raises(OSError, match="disk full"):
        trained.save(tmp_path / "run", dataset_version="synthetic-v1")
    monkeypatch.undo()
    assert list(tmp_path.iterdir()) == []


def test_loading_a_folder_without_a_run_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=mantis_module.RECORD_FILE):
        MantisRecognizer.load(tmp_path)


def test_loading_a_cnn_run_gives_a_clear_error(tmp_path):
    from gestura.models.cnn import CnnRecognizer
    cnn = CnnRecognizer(rate_hz=RATE_HZ, channels=4, n_blocks=1, max_epochs=1, patience=1)
    cnn.fit(*data(28)).save(tmp_path, dataset_version="synthetic-v1")
    with pytest.raises(ValueError, match="cnn"):
        MantisRecognizer.load(tmp_path)


def _damage(name):
    return {
        "missing key": lambda r: r.pop("seed"),
        "unknown setting": lambda r: r["settings"].update(colour=1),
        "missing setting": lambda r: r["settings"].pop("n_channels"),
        "other mode": lambda r: r["settings"].update(mode="finetune"),
        "other channel count": lambda r: r["settings"].update(n_channels=3),
        "bad window length": lambda r: r.update(n_time_samples="long"),
        "other class labels": lambda r: r.update(class_labels=list(reversed(CLASS_LABELS))),
        "foreign settings type": lambda r: r.update(settings=[1, 2]),
    }[name]


@pytest.mark.parametrize("damage, message", [
    ("missing key", "seed"), ("unknown setting", "colour"), ("missing setting", "n_channels"),
    ("other mode", "weights"), ("other channel count", "weights"),
    ("bad window length", "n_time_samples"), ("other class labels", "class labels"),
    ("foreign settings type", "settings"),
])
def test_a_damaged_run_record_gives_a_clear_error(trained, tmp_path, damage, message):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    _damage(damage)(record)
    (tmp_path / mantis_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        MantisRecognizer.load(tmp_path)


@pytest.mark.parametrize("text", ["[1, 2, 3]", "{not json", ""])
def test_a_run_record_that_is_not_a_json_object_gives_a_clear_error(trained, tmp_path, text):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    (tmp_path / mantis_module.RECORD_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=mantis_module.RECORD_FILE):
        MantisRecognizer.load(tmp_path)


def test_damaged_saved_weights_give_a_clear_error(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    (tmp_path / mantis_module.WEIGHTS_FILE).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        MantisRecognizer.load(tmp_path)


def test_missing_saved_weights_give_a_clear_error(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    (tmp_path / mantis_module.WEIGHTS_FILE).unlink()
    with pytest.raises(FileNotFoundError, match=mantis_module.WEIGHTS_FILE):
        MantisRecognizer.load(tmp_path)


def test_the_model_does_not_import_app_training_or_runtime_code():
    tree = ast.parse(Path(mantis_module.__file__).read_text(encoding="utf-8"))
    imported = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    forbidden = ("gestura.app", "gestura.training", "gestura.evaluation", "gestura.runtime",
                 "mantis.trainer")  # mantis.trainer pulls in the datasets package
    assert not [m for m in imported if m and m.startswith(forbidden)]


# Review findings (provenance at fit time, atomic refit, missing checks).

def test_the_record_names_the_weights_used_at_fit_even_if_the_folder_changes(tmp_path):
    import hashlib
    sha = "bc7d5ab40c02133386a28e2c127f35c17c86901d"
    folder, _ = _random_weights_folder(tmp_path / "hub" / "snapshots" / sha, seed=1)
    used = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY).fit(*data(30))
    _random_weights_folder(folder, seed=2)  # other weights in the same folder after fit
    rec.save(tmp_path / "a", dataset_version="synthetic-v1")
    assert _record(tmp_path / "a")["weights_sha256"] == used
    assert _record(tmp_path / "a")["hf_revision"] == sha
    (folder / "model.safetensors").unlink()
    folder.rmdir()
    rec.save(tmp_path / "b", dataset_version="synthetic-v1")  # folder gone: still works
    loaded = MantisRecognizer.load(tmp_path / "b")
    loaded.save(tmp_path / "c", dataset_version="synthetic-v1")
    for key in ("weights_sha256", "hf_revision", "weights_source", "pretrained"):
        assert _record(tmp_path / "c")[key] == _record(tmp_path / "a")[key], key


def test_a_failed_refit_leaves_the_previous_model_unchanged(tmp_path):
    folder, _ = _random_weights_folder(tmp_path / "w")
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY).fit(*data(31))
    x = _windows(1)
    before = rec.predict_proba(x)
    (folder / "model.safetensors").write_bytes(b"damaged")
    x_train, y_train, x_val, y_val = data(32, n_subcarriers=2 * N_SUB)
    with pytest.raises(ValueError, match="damaged"):
        rec.fit(split_receivers(x_train, 2), y_train, split_receivers(x_val, 2), y_val)
    np.testing.assert_array_equal(rec.predict_proba(x), before)
    assert rec.n_receivers_ == 1


def test_a_refit_that_fails_while_training_leaves_the_previous_model_unchanged(monkeypatch):
    rec = fitted(seed=6)
    x = _windows(1)
    before = rec.predict_proba(x)

    def broken(*args, **kwargs):
        raise OSError("interrupted")
    monkeypatch.setattr(MantisRecognizer, "_fit_frozen", broken)
    with pytest.raises(OSError):
        rec.fit(*data(33))
    monkeypatch.undo()
    np.testing.assert_array_equal(rec.predict_proba(x), before)


def test_the_frozen_head_is_the_sklearn_scaler_and_logistic_regression():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    # Unequal class counts, so that the class weighting of the regression matters.
    rng = np.random.default_rng(34)
    counts = {"no_gesture": 6, "push": 2, "slow_wave": 3, "fast_wave": 2}
    x_train, y_train = make_set(0, rng, N_SUB, counts=counts)
    x_val, y_val = make_set(2, rng, N_SUB)
    rec = MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val, y_val)

    def embed(x):
        z = mantis_module._prepare(x, False)[0]
        return rec._embed(mantis_module._resize(mantis_module._project(z, *rec.projection_)))
    e_train = embed(x_train).double().numpy()
    scaler = StandardScaler().fit(e_train)
    targets = np.array([CLASS_LABELS.index(label) for label in y_train])
    reference = LogisticRegression(C=rec.c_, class_weight="balanced", max_iter=2000)
    reference.fit(scaler.transform(e_train), targets)
    x_test = _windows(2)
    expected = reference.predict_proba(scaler.transform(embed(x_test).double().numpy()))
    np.testing.assert_allclose(rec.predict_proba(x_test), expected, atol=1e-5)


def test_with_the_gain_step_every_channel_is_centred_in_time_within_its_window():
    x = split_receivers(_windows(1, n_subcarriers=2 * N_SUB), 2)
    z, _ = mantis_module._prepare(x, per_packet_gain=True)
    np.testing.assert_allclose(z.mean(axis=2), 0.0, atol=1e-12)
    # Otherwise only the gain is removed: the fluctuation over time is kept unchanged.
    gained = x / x.mean(axis=3, keepdims=True)
    expected = gained.transpose(0, 1, 3, 2).reshape(z.shape)
    np.testing.assert_allclose(np.diff(z, axis=2), np.diff(expected, axis=2), atol=1e-12)


def test_finetune_keeps_the_weights_of_the_best_validation_epoch(monkeypatch):
    # Fixed validation scores: epoch 2 is best, epoch 3 is worse.
    scores = iter([0.5, 0.9, 0.3])
    monkeypatch.setattr(mantis_module, "macro_f1", lambda y_true, y_pred: next(scores))
    snapshots = []
    original = MantisRecognizer._logits_resized

    def spy(self, series):
        snapshots.append({k: v.clone() for k, v in self.head_.state_dict().items()})
        return original(self, series)
    monkeypatch.setattr(MantisRecognizer, "_logits_resized", spy)
    rec = MantisRecognizer(rate_hz=RATE_HZ, mode="finetune",
                           **{**TINY, "max_epochs": 3, "patience": 3})
    rec.fit(*data(35, per_class_train=2))
    assert (rec.best_epoch_, rec.epochs_trained_, rec.val_macro_f1_) == (2, 3, 0.9)
    kept = rec.head_.state_dict()
    assert all(torch.equal(kept[k], snapshots[1][k]) for k in kept)
    assert not all(torch.equal(kept[k], snapshots[2][k]) for k in kept)


def test_finetune_weighs_the_classes_by_inverse_frequency(monkeypatch):
    from gestura.models.cnn import _class_weights
    seen = []
    original = torch.nn.CrossEntropyLoss

    def spy(*args, **kwargs):
        seen.append(kwargs.get("weight"))
        return original(*args, **kwargs)
    monkeypatch.setattr(torch.nn, "CrossEntropyLoss", spy)
    rng = np.random.default_rng(36)
    counts = {"no_gesture": 4, "push": 2, "slow_wave": 2, "fast_wave": 2}
    x_train, y_train = make_set(0, rng, N_SUB, counts=counts)
    x_val, y_val = make_set(1, rng, N_SUB)
    MantisRecognizer(rate_hz=RATE_HZ, mode="finetune", **TINY).fit(x_train, y_train, x_val, y_val)
    assert len(seen) == 1 and seen[0] is not None
    np.testing.assert_allclose(seen[0].cpu().numpy(), _class_weights(y_train), rtol=1e-6)


def test_a_checkpoint_missing_a_weight_is_rejected(tmp_path):
    from safetensors.torch import load_file, save_file
    folder, _ = _random_weights_folder(tmp_path / "w")
    state = load_file(str(folder / "model.safetensors"))
    del state["vit_unit.cls_token"]
    save_file(state, str(folder / "model.safetensors"))
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY)
    with pytest.raises(ValueError, match="cls_token"):
        rec.fit(*data(37))


def test_only_the_two_constant_scales_buffers_may_be_missing(tmp_path, monkeypatch):
    # An encoder with one more buffer named like them: a checkpoint without it is rejected.
    folder, _ = _random_weights_folder(tmp_path / "w")
    build = mantis_module._new_encoder

    def with_extra_buffer(device):
        encoder = build(device)
        encoder.extra = torch.nn.Module()
        encoder.extra.register_buffer("scales", torch.ones(1))
        return encoder
    monkeypatch.setattr(mantis_module, "_new_encoder", with_extra_buffer)
    rec = MantisRecognizer(rate_hz=RATE_HZ, weights=folder, **TINY)
    with pytest.raises(ValueError, match="extra.scales"):
        rec.fit(*data(38))


@pytest.mark.parametrize("change", ["missing", "damaged"])
def test_a_saved_run_with_a_bad_encoder_weight_is_rejected(trained, tmp_path, change):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    state = torch.load(tmp_path / mantis_module.WEIGHTS_FILE, weights_only=True)
    key = "encoder.transf_unit.cls_token"
    if change == "missing":
        del state[key]
    else:
        state[key] = torch.zeros(3)
    torch.save(state, tmp_path / mantis_module.WEIGHTS_FILE)
    with pytest.raises(ValueError, match="cls_token"):
        MantisRecognizer.load(tmp_path)


@pytest.mark.parametrize("value", [3, ["a"], {"path": "x"}])
def test_a_run_record_with_a_bad_weights_setting_is_rejected(trained, tmp_path, value):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    record["settings"]["weights"] = value
    (tmp_path / mantis_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="weights"):
        MantisRecognizer.load(tmp_path)


# The per-packet gain step is a switch, off by default: the shared WindowConfig (GES-87) owns
# it, and its Normalizer z-scores windows, which then have negative values.

@pytest.fixture(scope="module")
def trained_with_gain():
    return MantisRecognizer(rate_hz=RATE_HZ, seed=12, per_packet_gain=True, **TINY).fit(*data(112))


BOTH = ["trained", "trained_with_gain"]  # without and with the per-packet gain step


def _centred_per_channel(x):
    """Each subcarrier of each receiver centred in time, as (windows, receivers * subcarriers,
    time); no gain step and no scaling."""
    x = x if x.ndim == 4 else x[:, None]
    z = x - x.mean(axis=2, keepdims=True)
    n, r, t, s = z.shape
    return z.transpose(0, 1, 3, 2).reshape(n, r * s, t)


def _with_packet_gain(x, seed):
    """x with every packet of every receiver scaled by its own factor (ESP32 AGC)."""
    gain = np.random.default_rng(seed).uniform(0.5, 2.0, x.shape[:-1] + (1,))
    return x * gain


def _training_z_score(x_train):
    """A per-channel affine map with statistics of the training windows only, like the
    shared Normalizer: (x - mean) / std per receiver and subcarrier."""
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True)
    return lambda x: (x - mean) / std, std


def test_the_per_packet_gain_step_is_off_by_default():
    assert MantisRecognizer(rate_hz=RATE_HZ).settings["per_packet_gain"] is False


@pytest.mark.parametrize("n_receivers", [1, 2])
def test_without_the_gain_step_packets_are_only_centred(n_receivers):
    x = _with_packet_gain(split_receivers(_windows(3, n_subcarriers=2 * N_SUB), n_receivers), 160)
    off, _ = mantis_module._prepare(x, per_packet_gain=False)
    np.testing.assert_allclose(off, _centred_per_channel(x), rtol=1e-12, atol=1e-12)
    on, _ = mantis_module._prepare(x, per_packet_gain=True)
    assert not np.allclose(off, on, atol=1e-2)


def test_a_packet_gain_change_matters_only_without_the_gain_step(trained, trained_with_gain):
    x = _windows(2)
    changed = _with_packet_gain(x, 161)
    np.testing.assert_allclose(trained_with_gain.predict_proba(changed),
                               trained_with_gain.predict_proba(x), rtol=1e-4, atol=1e-5)
    assert not np.allclose(trained.predict_proba(changed), trained.predict_proba(x), atol=1e-4)


def test_without_the_gain_step_a_per_channel_scale_reaches_the_projection(trained):
    # Unlike the CNN, each channel is only centred (no per-window scaling) before the PCA, so
    # the Normalizer's 1/std per channel changes the input: the offset goes, the scale stays.
    # Predictions on raw and on z-scored windows may then differ; both must run.
    x_train, _, _, _ = data(112)  # the data of the trained fixture (seed 12)
    normalize, std = _training_z_score(x_train)
    x = _windows(2)
    raw, _ = mantis_module._prepare(x, per_packet_gain=False)
    scaled, _ = mantis_module._prepare(normalize(x), per_packet_gain=False)
    np.testing.assert_allclose(scaled, raw / std.reshape(1, -1, 1), rtol=1e-9, atol=1e-9)
    for windows in (x, normalize(x)):
        proba = trained.predict_proba(windows)
        assert np.all(np.isfinite(proba))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


@pytest.mark.parametrize("mode", ["frozen", "finetune"])
def test_without_the_gain_step_z_scored_windows_with_negative_values_train_and_predict(mode):
    x_train, y_train, x_val, y_val = data(162)
    normalize, _ = _training_z_score(x_train)
    z_train, z_val = normalize(x_train), normalize(x_val)
    assert z_train.min() < 0 and z_val.min() < 0
    rec = MantisRecognizer(rate_hz=RATE_HZ, seed=5, mode=mode, **TINY)
    rec.fit(z_train, y_train, z_val, y_val)
    x_test = normalize(_windows(2))
    proba = rec.predict_proba(x_test)
    assert np.all(np.isfinite(proba))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    assert set(rec.predict(x_test)) <= set(CLASS_LABELS)


@pytest.mark.parametrize("model", BOTH)
@pytest.mark.parametrize("level", [10.0, 0.0, -3.0])
def test_a_window_without_any_motion_gets_a_label_not_a_crash(model, level, request):
    # Zero and negative levels are only valid input without the gain step.
    rec = request.getfixturevalue(model)
    flat = np.full((1, 150, N_SUB), level)
    if rec.settings["per_packet_gain"] and level <= 0:
        with pytest.raises(ValueError, match="positive"):
            rec.predict(flat)
        return
    proba = rec.predict_proba(flat)
    assert np.all(np.isfinite(proba))
    assert rec.predict(flat)[0] in CLASS_LABELS


@pytest.mark.parametrize("model", BOTH)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_missing_or_infinite_values_are_rejected_with_and_without_the_gain_step(model, value,
                                                                                request):
    x = _windows()
    x[0, 10, 2] = value
    with pytest.raises(ValueError, match="finite"):
        request.getfixturevalue(model).predict(x)


def _huge(kind):
    x = _windows()
    if kind == "encoder":  # finite in float64, but beyond what the 32-bit encoder can take
        x[0, 10, 3] = 1e30
    elif kind == "variance":  # the squares of the deviations overflow
        x[0, 10, 3] = 1e200
    elif kind == "mean":  # the sum over time overflows
        x[0, :, 3] = 1.5e308
    elif kind == "deviation":  # value minus time mean overflows
        x[0, :, 3] = np.where(np.arange(150) % 2 == 0, 1.7e308, -1.7e308)
    return x


@pytest.mark.parametrize("kind", ["encoder", "variance", "mean", "deviation"])
def test_huge_values_without_the_gain_step_give_a_clear_error_not_nan(trained, kind,
                                                                      monkeypatch):
    # Without the gain step the values are used as given, so nothing bounds them near 1.
    # Nothing may reach the PCA or the encoder.
    def never(*args, **kwargs):
        raise AssertionError("huge values reached the projection")
    with pytest.raises(ValueError, match="too large"):
        trained.predict(_huge(kind))
    x_train, y_train, x_val, y_val = data(79)
    x_train[0] = _huge(kind)[0]
    monkeypatch.setattr(mantis_module, "_fit_projection", never)
    with pytest.raises(ValueError, match="too large"):
        MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val, y_val)


def test_realistic_amplitudes_without_the_gain_step_are_accepted(trained):
    # Raw CSI amplitudes are at most a few hundred; the bound must leave them alone.
    proba = trained.predict_proba(_windows() * 1000.0)
    assert np.all(np.isfinite(proba))


@pytest.mark.parametrize("model", BOTH)
def test_a_saved_model_keeps_its_gain_setting(model, request, tmp_path):
    rec = request.getfixturevalue(model)
    rec.save(tmp_path, dataset_version="synthetic-v1")
    assert _record(tmp_path)["settings"]["per_packet_gain"] is rec.settings["per_packet_gain"]
    loaded = MantisRecognizer.load(tmp_path)
    assert loaded.settings["per_packet_gain"] is rec.settings["per_packet_gain"]
    x = _with_packet_gain(_windows(2), 164)
    np.testing.assert_array_equal(loaded.predict_proba(x), rec.predict_proba(x))


def test_a_run_saved_before_the_gain_setting_loads_with_the_gain_step(trained_with_gain,
                                                                     tmp_path):
    # Runs saved before the switch always divided by the packet gain.
    trained_with_gain.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    del record["settings"]["per_packet_gain"]
    (tmp_path / mantis_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    loaded = MantisRecognizer.load(tmp_path)
    assert loaded.settings["per_packet_gain"] is True
    x = _with_packet_gain(_windows(2), 165)
    np.testing.assert_array_equal(loaded.predict_proba(x), trained_with_gain.predict_proba(x))


@pytest.mark.parametrize("value", ["yes", 1, 0, None])
def test_a_gain_setting_that_is_not_true_or_false_in_the_run_record_is_an_error(trained, tmp_path,
                                                                               value):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    record["settings"]["per_packet_gain"] = value
    (tmp_path / mantis_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="per_packet_gain"):
        MantisRecognizer.load(tmp_path)


# Fit without validation windows (Sprint 5: one training session per fold, no validation).
# Frozen mode then needs a fixed C; the planned Sprint 5 setting is C = 10.

def _train(seed):
    x_train, y_train, _, _ = data(seed)
    return x_train, y_train


@pytest.fixture(scope="module")
def frozen_without_validation():
    return MantisRecognizer(rate_hz=RATE_HZ, seed=12, C=10.0, **TINY).fit(*_train(112))


@pytest.fixture(scope="module")
def finetuned_without_validation():
    return MantisRecognizer(rate_hz=RATE_HZ, seed=13, mode="finetune", **TINY).fit(*_train(113))


def _embedder(rec):
    def embed(x):
        z = mantis_module._prepare(x, rec.settings["per_packet_gain"])[0]
        return rec._embed(mantis_module._resize(mantis_module._project(z, *rec.projection_)))
    return embed


def test_c_is_chosen_from_the_grid_by_default():
    assert MantisRecognizer(rate_hz=RATE_HZ).settings["C"] is None


@pytest.mark.parametrize("value", [0, 0.0, -1.0, np.nan, np.inf, True, "10", [10.0]])
def test_a_fixed_c_that_is_not_a_positive_finite_number_is_an_error(value):
    with pytest.raises(ValueError, match="C must be"):
        MantisRecognizer(rate_hz=RATE_HZ, C=value)


@pytest.mark.parametrize("value", [10, 10.0, np.float64(10.0), np.int64(10)])
def test_a_fixed_c_is_kept_as_a_float(value):
    c = MantisRecognizer(rate_hz=RATE_HZ, C=value).settings["C"]
    assert c == 10.0 and type(c) is float


def test_a_fixed_c_in_the_finetune_mode_is_an_error():
    # The finetune mode has no logistic regression; a C there would be silently ignored.
    with pytest.raises(ValueError, match="C .*frozen"):
        MantisRecognizer(rate_hz=RATE_HZ, mode="finetune", C=10.0)


def test_frozen_without_validation_and_without_a_fixed_c_is_an_error(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("work was done before the settings were checked")
    monkeypatch.setattr(mantis_module, "_fit_projection", never)
    with pytest.raises(ValueError, match="give a fixed C"):
        MantisRecognizer(rate_hz=RATE_HZ, **TINY).fit(*_train(180))


def test_frozen_without_validation_is_the_sklearn_scaler_and_regression_with_the_fixed_c():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(181)
    counts = {"no_gesture": 6, "push": 2, "slow_wave": 3, "fast_wave": 2}
    x_train, y_train = make_set(0, rng, N_SUB, counts=counts)
    rec = MantisRecognizer(rate_hz=RATE_HZ, C=0.1, **TINY).fit(x_train, y_train)
    assert rec.c_ == 0.1
    embed = _embedder(rec)
    e_train = embed(x_train).double().numpy()
    scaler = StandardScaler().fit(e_train)
    targets = np.array([CLASS_LABELS.index(label) for label in y_train])
    reference = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
    reference.fit(scaler.transform(e_train), targets)
    x_test = _windows(2)
    expected = reference.predict_proba(scaler.transform(embed(x_test).double().numpy()))
    # lbfgs stops at sklearn's default tol=1e-4, so a ~3e-7 difference between the
    # embeddings the recognizer was fitted on and the ones recomputed here moves its
    # stopping point (torch 2.15.0+cpu on Windows: probabilities differ by 2.8e-4).
    # 1e-3 matches the solver tolerance; it is not an exact equality.
    np.testing.assert_allclose(rec.predict_proba(x_test), expected, atol=1e-3)


def test_without_validation_the_projection_and_scaler_come_from_the_training_windows():
    # The same training windows with and without validation give the same projection, scaler
    # and (with the same fixed C) the same model.
    x_train, y_train, x_val, y_val = data(182)
    a = MantisRecognizer(rate_hz=RATE_HZ, C=10.0, **TINY).fit(x_train, y_train)
    b = MantisRecognizer(rate_hz=RATE_HZ, C=10.0, **TINY).fit(x_train, y_train, x_val, y_val)
    for got, expected in zip(a.projection_, b.projection_):
        np.testing.assert_array_equal(got, expected)
    for key, value in b.head_.state_dict().items():
        torch.testing.assert_close(a.head_.state_dict()[key], value, rtol=0, atol=0, msg=key)


def test_a_fixed_c_with_validation_does_no_grid_search_and_reports_the_validation_score(
        monkeypatch):
    import sklearn.linear_model
    used = []
    original = sklearn.linear_model.LogisticRegression

    def spy(*args, **kwargs):
        used.append(kwargs.get("C"))
        return original(*args, **kwargs)
    monkeypatch.setattr(sklearn.linear_model, "LogisticRegression", spy)
    x_train, y_train, x_val, y_val = data(183)
    rec = MantisRecognizer(rate_hz=RATE_HZ, C=10.0, **TINY).fit(x_train, y_train, x_val, y_val)
    assert used == [10.0]
    assert rec.c_ == 10.0
    assert rec.c_scores_ == {10.0: rec.val_macro_f1_}
    assert rec.selected_on_ == "validation"
    assert rec.val_macro_f1_ == rec.fit_macro_f1_
    assert rec.val_macro_f1_ == pytest.approx(macro_f1(y_val, rec.predict(x_val)))


def test_without_validation_the_frozen_fit_records_the_training_score(frozen_without_validation):
    rec = frozen_without_validation
    x_train, y_train = _train(112)
    assert rec.selected_on_ == "training"
    assert rec.val_macro_f1_ is None
    assert rec.c_ == 10.0 and rec.c_scores_ is None
    assert rec.fit_macro_f1_ == pytest.approx(macro_f1(y_train, rec.predict(x_train)))


def test_with_validation_the_fit_records_the_validation_score(trained):
    _, _, x_val, y_val = data(112)
    assert trained.selected_on_ == "validation"
    assert trained.val_macro_f1_ == trained.fit_macro_f1_
    assert trained.fit_macro_f1_ == pytest.approx(macro_f1(y_val, trained.predict(x_val)))


def test_with_validation_the_finetune_fit_records_the_validation_score(finetuned):
    _, _, x_val, y_val = data(113)
    assert finetuned.selected_on_ == "validation"
    assert finetuned.val_macro_f1_ == finetuned.fit_macro_f1_
    assert finetuned.fit_macro_f1_ == pytest.approx(macro_f1(y_val, finetuned.predict(x_val)))


def test_before_fit_nothing_is_recorded():
    rec = MantisRecognizer(rate_hz=RATE_HZ)
    assert rec.selected_on_ is None and rec.val_macro_f1_ is None and rec.fit_macro_f1_ is None


def test_finetune_without_validation_runs_every_epoch_and_keeps_the_last(monkeypatch):
    # patience=1 would stop a run with validation early; without validation it is not used.
    snapshots = []
    step = torch.optim.AdamW.step

    def spy(self, *args, **kwargs):
        out = step(self, *args, **kwargs)
        snapshots.append(None)
        return out
    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    settings = {**TINY, "max_epochs": 3, "patience": 1, "batch_size": 16}  # one step per epoch
    rec = MantisRecognizer(rate_hz=RATE_HZ, seed=4, mode="finetune", **settings)
    rec.fit(*_train(184))
    assert len(snapshots) == 3
    assert rec.epochs_trained_ == rec.best_epoch_ == len(rec.history_) == 3
    assert [h["epoch"] for h in rec.history_] == [1, 2, 3]
    assert all(h["val_macro_f1"] is None for h in rec.history_)
    assert rec.selected_on_ == "training" and rec.val_macro_f1_ is None
    x_train, y_train = _train(184)
    assert rec.fit_macro_f1_ == pytest.approx(macro_f1(y_train, rec.predict(x_train)))


def test_finetune_without_validation_keeps_the_weights_of_the_last_epoch(monkeypatch):
    # Reference: the same training with validation, where every epoch scores higher than the
    # one before (a fake score), so that run keeps the weights of its last epoch.
    x_train, y_train, x_val, y_val = data(185, per_class_train=2)
    settings = {**TINY, "max_epochs": 3, "patience": 3}
    no_val = MantisRecognizer(rate_hz=RATE_HZ, seed=6, mode="finetune", **settings)
    no_val.fit(x_train, y_train)
    calls = []
    monkeypatch.setattr(mantis_module, "macro_f1", lambda *a: calls.append(1) or len(calls) / 10)
    last = MantisRecognizer(rate_hz=RATE_HZ, seed=6, mode="finetune", **settings)
    last.fit(x_train, y_train, x_val, y_val)
    assert last.best_epoch_ == 3
    assert [h["train_loss"] for h in no_val.history_] == [h["train_loss"] for h in last.history_]
    x = _windows(2)
    np.testing.assert_array_equal(no_val.predict_proba(x), last.predict_proba(x))


@pytest.mark.parametrize("mode, c", [("frozen", 10.0), ("finetune", None)])
def test_without_validation_the_training_windows_need_every_class(mode, c):
    x_train, y_train = _train(186)
    keep = y_train != "push"
    rec = MantisRecognizer(rate_hz=RATE_HZ, mode=mode, C=c, **TINY)
    with pytest.raises(ValueError, match=r"training windows have no examples of: \['push'\]"):
        rec.fit(x_train[keep], y_train[keep])


@pytest.mark.parametrize("give", ["x_val", "y_val"])
def test_only_one_of_the_validation_arguments_is_an_error(give):
    x_train, y_train, x_val, y_val = data(187)
    kwargs = {"x_val": x_val} if give == "x_val" else {"y_val": y_val}
    with pytest.raises(ValueError, match="give both x_val and y_val, or neither of them"):
        MantisRecognizer(rate_hz=RATE_HZ, C=10.0, **TINY).fit(x_train, y_train, **kwargs)


@pytest.mark.parametrize("mode, c", [("frozen", 10.0), ("finetune", None)])
def test_without_validation_the_same_seed_gives_identical_predictions(mode, c):
    x_train, y_train = _train(188)
    x = _windows(1)
    a = MantisRecognizer(rate_hz=RATE_HZ, seed=8, mode=mode, C=c, **TINY).fit(x_train, y_train)
    b = MantisRecognizer(rate_hz=RATE_HZ, seed=8, mode=mode, C=c, **TINY).fit(x_train, y_train)
    np.testing.assert_array_equal(a.predict_proba(x), b.predict_proba(x))


@pytest.mark.parametrize("which", ["frozen_without_validation", "finetuned_without_validation"])
def test_a_run_without_validation_is_saved_and_loaded(request, tmp_path, which):
    rec = request.getfixturevalue(which)
    rec.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    assert record["selected_on"] == "training"
    assert record["val_macro_f1"] is None
    assert record["fit_macro_f1"] == pytest.approx(rec.fit_macro_f1_)
    assert record["settings"]["C"] == rec.settings["C"]
    loaded = MantisRecognizer.load(tmp_path)
    assert (loaded.selected_on_, loaded.val_macro_f1_) == ("training", None)
    assert loaded.fit_macro_f1_ == pytest.approx(rec.fit_macro_f1_)
    assert loaded.settings == rec.settings
    if rec.settings["mode"] == "frozen":
        assert record["c"] == loaded.c_ == 10.0
    else:
        assert record["epochs_trained"] == record["best_epoch"] == TINY["max_epochs"]
    x = _windows(2)
    np.testing.assert_array_equal(loaded.predict_proba(x), rec.predict_proba(x))


def test_a_run_with_validation_records_it(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    assert record["selected_on"] == "validation"
    assert record["fit_macro_f1"] == pytest.approx(record["val_macro_f1"])
    assert record["settings"]["C"] is None
    loaded = MantisRecognizer.load(tmp_path)
    assert loaded.selected_on_ == "validation"
    assert loaded.fit_macro_f1_ == pytest.approx(trained.val_macro_f1_)


def test_a_run_saved_before_fitting_without_validation_loads_as_a_grid_validation_run(trained,
                                                                                       tmp_path):
    # Runs saved before this change always had validation windows and chose C from the grid.
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    del record["selected_on"], record["fit_macro_f1"], record["settings"]["C"]
    (tmp_path / mantis_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    loaded = MantisRecognizer.load(tmp_path)
    assert loaded.settings["C"] is None
    assert loaded.selected_on_ == "validation"
    assert loaded.val_macro_f1_ == loaded.fit_macro_f1_ == pytest.approx(trained.val_macro_f1_)
    x = _windows(1)
    np.testing.assert_array_equal(loaded.predict_proba(x), trained.predict_proba(x))


@pytest.mark.parametrize("change, message", [
    ({"selected_on": "test"}, "selected_on"),
    ({"selected_on": "validation", "val_macro_f1": None}, "val_macro_f1"),
    ({"selected_on": "training", "val_macro_f1": 0.5}, "val_macro_f1"),
    ({"fit_macro_f1": "high"}, "fit_macro_f1"),
    ({"c": 1.0}, "fixed C"),  # the record's C differs from its fixed C setting
])
def test_a_run_record_with_a_wrong_selection_gives_a_clear_error(frozen_without_validation,
                                                                  tmp_path, change, message):
    frozen_without_validation.save(tmp_path, dataset_version="synthetic-v1")
    record = {**_record(tmp_path), **change}
    if change.get("selected_on") == "validation":
        record["fit_macro_f1"] = 0.5
    (tmp_path / mantis_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        MantisRecognizer.load(tmp_path)


@pytest.mark.parametrize("value", [0, -1.0, "10", True])
def test_a_bad_fixed_c_in_the_run_record_is_an_error(frozen_without_validation, tmp_path, value):
    frozen_without_validation.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    record["settings"]["C"] = value
    (tmp_path / mantis_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="C must be"):
        MantisRecognizer.load(tmp_path)
