import ast
import datetime
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed; install requirements-models.txt")

import gestura.models.cnn as cnn_module  # noqa: E402
from gestura.models.cnn import (  # noqa: E402
    MASK_MAX_S, SCALE_RANGE, CnnRecognizer, _augment, _class_weights, _prepare)
from gestura.models.threshold import CLASS_LABELS, macro_f1  # noqa: E402

from synthetic import RATE_HZ, make_set, split_receivers  # noqa: E402

# A tiny network and few epochs: enough to test the mechanics and keep the file fast on a CPU.
TINY = {"channels": 8, "n_blocks": 2, "max_epochs": 3, "patience": 3}


def data(seed, per_class_train=5, per_class_val=3, n_subcarriers=20, **kwargs):
    rng = np.random.default_rng(seed)
    x_train, y_train = make_set(per_class_train, rng, n_subcarriers, **kwargs)
    x_val, y_val = make_set(per_class_val, rng, n_subcarriers, **kwargs)
    return x_train, y_train, x_val, y_val


def fitted(seed=0, n_subcarriers=20, rate_hz=RATE_HZ, **settings):
    rec = CnnRecognizer(rate_hz=rate_hz, seed=seed, **{**TINY, **settings})
    return rec.fit(*data(100 + seed, n_subcarriers=n_subcarriers, rate_hz=rate_hz))


def test_recognizes_the_four_synthetic_classes():
    # The default network; fewer epochs than the default only to keep the test fast. With 80
    # training windows per class, seeds 0-7 reach 0.955-0.995 on 400 test windows, so the bar
    # below has margin for any seed while chance (0.25) or a half-working model fails it.
    rec = CnnRecognizer(rate_hz=RATE_HZ, seed=0, max_epochs=30, patience=10)
    rec.fit(*data(100, per_class_train=80, per_class_val=20, n_subcarriers=30))
    x_test, y_test = make_set(100, np.random.default_rng(2), 30)
    predicted = rec.predict(x_test)
    assert set(predicted) <= set(CLASS_LABELS)
    assert np.mean(predicted == y_test) >= 0.9


def test_predict_before_fit_is_an_error():
    x, _ = make_set(1, np.random.default_rng(7), 30)
    with pytest.raises(RuntimeError, match="fit"):
        CnnRecognizer(rate_hz=RATE_HZ).predict(x)


def test_the_more_frequent_class_weighs_less_in_the_loss():
    # The trial plan records twice as many no-gesture trials as each gesture (10/10/10/20).
    y = np.array(["no_gesture"] * 20 + ["push"] * 10 + ["slow_wave"] * 10 + ["fast_wave"] * 10)
    w = dict(zip(CLASS_LABELS, _class_weights(y)))
    # Inverse frequency, scaled so that a balanced set has weight 1: 50 / (4 * count).
    assert w["no_gesture"] == pytest.approx(0.625)
    assert w["push"] == w["slow_wave"] == w["fast_wave"] == pytest.approx(1.25)


@pytest.mark.parametrize("rate_hz", [0, -50.0, np.nan, "50", None])
def test_a_rate_that_is_not_a_positive_number_is_an_error(rate_hz):
    with pytest.raises(ValueError, match="rate"):
        CnnRecognizer(rate_hz=rate_hz)


@pytest.mark.parametrize("setting", [
    {"channels": 0},
    {"n_blocks": 0},
    {"kernel_size": 4},
    {"dropout": 1.0},
    {"dropout": -0.1},
    {"dropout": "high"},
    {"learning_rate": 0.0},
    {"weight_decay": -1e-2},
    {"batch_size": 0},
    {"batch_size": 1},  # BatchNorm cannot train on one window
    {"max_epochs": 0},
    {"patience": 0},
    {"augment_shift": "yes"},
    {"augment_scale": 1},
    {"augment_mask": None},
    {"device": "tpu"},
    {"num_threads": 0},
    {"seed": -1},
    {"seed": 1.5},
    {"seed": 2**63},  # torch seeds are 64-bit; a larger seed fails only inside fit
    {"per_packet_gain": 1},  # a plain bool only, so that 0, 1 or "no" are not guessed
    {"per_packet_gain": "no"},
    {"per_packet_gain": None},
])
def test_invalid_settings_give_a_clear_error(setting):
    name = next(iter(setting))
    with pytest.raises(ValueError, match=name):
        CnnRecognizer(rate_hz=RATE_HZ, **setting)


def test_numpy_number_settings_are_saved_as_plain_numbers(tmp_path):
    rec = CnnRecognizer(rate_hz=np.float64(RATE_HZ), seed=np.int64(4),
                        **{**TINY, "dropout": np.float32(0.25), "channels": np.int64(8)})
    rec.fit(*data(80)).save(tmp_path, dataset_version="synthetic-v1")  # json would fail on numpy
    assert CnnRecognizer.load(tmp_path).settings["dropout"] == 0.25


def test_cuda_when_it_is_not_available_is_an_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="cuda"):
        CnnRecognizer(rate_hz=RATE_HZ, device="cuda")


def test_the_same_seed_gives_identical_predictions():
    x_test, _ = make_set(5, np.random.default_rng(3), 20)
    a = fitted(seed=7).predict_proba(x_test)
    b = fitted(seed=7).predict_proba(x_test)
    np.testing.assert_array_equal(a, b)


def test_a_different_seed_gives_a_different_model():
    # Guards against a seed that is stored but never used: the run record would then lie.
    x_test, _ = make_set(5, np.random.default_rng(3), 20)
    data_ = data(100)
    a = CnnRecognizer(rate_hz=RATE_HZ, seed=1, **TINY).fit(*data_).predict_proba(x_test)
    b = CnnRecognizer(rate_hz=RATE_HZ, seed=2, **TINY).fit(*data_).predict_proba(x_test)
    assert not np.allclose(a, b)


def _fit_with_threads(n_threads):
    before = torch.get_num_threads()
    torch.set_num_threads(n_threads)
    try:
        rec = CnnRecognizer(rate_hz=RATE_HZ, seed=14, max_epochs=3, patience=3)
        rec.fit(*data(140, per_class_train=8, n_subcarriers=30))
        x_test, _ = make_set(3, np.random.default_rng(141), 30)
        return rec.predict_proba(x_test), torch.get_num_threads()
    finally:
        torch.set_num_threads(before)


def test_the_same_seed_gives_identical_predictions_whatever_the_cpu_thread_count():
    # Parallel sums add in a different order with more threads, so the weights drift apart.
    one, threads_after_one = _fit_with_threads(1)
    many, threads_after_many = _fit_with_threads(8)
    np.testing.assert_array_equal(one, many)
    assert (threads_after_one, threads_after_many) == (1, 8)  # the caller's setting is restored


def test_fit_does_not_change_the_global_random_state():
    # Seeding inside fit must not reset the random numbers of the code that calls it.
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    fitted(seed=5)
    np.testing.assert_array_equal(torch.rand(3), expected)


def _fit_with_validation(x_val, y_val, **settings):
    x_train, y_train, _, _ = data(40)
    rec = CnnRecognizer(rate_hz=RATE_HZ, seed=3, **{**TINY, **settings})
    return rec.fit(x_train, y_train, x_val, y_val)


def test_validation_windows_never_change_the_training_trajectory():
    # Same training windows and seed, completely different validation sets (one with shuffled
    # labels). If validation windows reached a weight update, or used random numbers that
    # training also uses, the training loss per epoch would differ.
    rng = np.random.default_rng(41)
    x_a, y_a = make_set(3, rng, 20)
    x_b, y_b = make_set(4, rng, 20)
    settings = {"max_epochs": 4, "patience": 4}
    a = _fit_with_validation(x_a, y_a, **settings)
    b = _fit_with_validation(x_b, rng.permutation(y_b), **settings)
    assert [h["train_loss"] for h in a.history_] == [h["train_loss"] for h in b.history_]


def test_validation_windows_do_not_reach_the_weights_or_batch_norm_statistics():
    # With one epoch there is only one model to keep, so the result must not depend on the
    # validation set at all. This also catches validation forward passes in training mode,
    # which would update the BatchNorm running statistics.
    rng = np.random.default_rng(42)
    x_a, y_a = make_set(3, rng, 20)
    x_b, y_b = make_set(4, rng, 20)
    x_test, _ = make_set(3, np.random.default_rng(43), 20)
    settings = {"max_epochs": 1, "patience": 1}
    a = _fit_with_validation(x_a, y_a, **settings)
    b = _fit_with_validation(x_b, rng.permutation(y_b), **settings)
    np.testing.assert_array_equal(a.predict_proba(x_test), b.predict_proba(x_test))


def test_training_stops_after_patience_and_keeps_the_best_validation_epoch():
    # A small network with a high learning rate, so the validation score rises and then
    # drops before training stops (checked below, otherwise best and last could not be told apart).
    x_train, y_train, x_val, y_val = data(44, per_class_train=8, per_class_val=4)
    rec = CnnRecognizer(rate_hz=RATE_HZ, seed=0, channels=16, n_blocks=3, batch_size=8,
                        learning_rate=1e-2, max_epochs=30, patience=4)
    rec.fit(x_train, y_train, x_val, y_val)
    scores = [h["val_macro_f1"] for h in rec.history_]
    assert rec.epochs_trained_ < 30
    assert rec.epochs_trained_ == rec.best_epoch_ + 4
    assert scores[-1] < max(scores)
    assert rec.val_macro_f1_ == pytest.approx(max(scores))
    # Measured again from the kept weights, not taken from the training loop.
    assert macro_f1(y_val, rec.predict(x_val)) == pytest.approx(max(scores))


def _batch():
    # Network input layout (windows, subcarriers, time); distinct values make moves visible.
    return torch.randn(6, 5, 150, generator=torch.Generator().manual_seed(50))


def _augment_batch(x, **switches):
    on = {"shift": False, "scale": False, "mask": False, **switches}
    return _augment(x, torch.Generator().manual_seed(51), RATE_HZ, **on)


def test_augmentation_switched_off_leaves_the_batch_unchanged():
    x = _batch()
    assert torch.equal(_augment_batch(x), x)


def test_time_shift_is_circular_and_the_same_for_every_subcarrier_of_a_window():
    x = _batch()
    out = _augment_batch(x, shift=True)
    assert not torch.equal(out, x)
    for i in range(x.shape[0]):
        # Some circular shift of the whole window must give the result exactly.
        matches = [k for k in range(x.shape[2]) if torch.equal(torch.roll(x[i], k, dims=1), out[i])]
        assert matches, i


def test_amplitude_scaling_is_one_factor_per_subcarrier_in_the_allowed_range():
    x = _batch()
    out = _augment_batch(x, scale=True)
    ratio = out / x
    factor = ratio[:, :, :1]
    torch.testing.assert_close(ratio, factor.expand_as(ratio))  # constant in time
    assert torch.all((factor >= SCALE_RANGE[0]) & (factor <= SCALE_RANGE[1]))
    assert torch.all(factor.std(dim=1) > 0)  # each subcarrier of a window has its own factor


def test_time_mask_zeroes_one_short_span_of_every_subcarrier():
    x = _batch()
    out = _augment_batch(x, mask=True)
    changed = out != x
    max_len = int(MASK_MAX_S * RATE_HZ)
    assert torch.all(out[changed] == 0)
    for i in range(x.shape[0]):
        cols = torch.nonzero(changed[i].any(dim=0)).flatten()
        assert 0 < cols.numel() <= max_len, i
        assert cols[-1] - cols[0] + 1 == cols.numel(), i  # one contiguous span
        assert torch.all(changed[i][:, cols]), i  # all subcarriers in the span


@pytest.mark.parametrize("switch", ["augment_shift", "augment_scale", "augment_mask"])
def test_each_augmentation_switch_changes_training(switch):
    # A switch that is stored but not used would leave the training loss unchanged.
    off = {"augment_shift": False, "augment_scale": False, "augment_mask": False}
    a = fitted(seed=8, **off)
    b = fitted(seed=8, **{**off, switch: True})
    assert [h["train_loss"] for h in a.history_] != [h["train_loss"] for h in b.history_]


def test_prediction_is_deterministic_and_does_not_depend_on_the_other_windows():
    # Catches augmentation, dropout or batch statistics at prediction time.
    rec = fitted(seed=9)
    x, _ = make_set(3, np.random.default_rng(52), 20)
    all_at_once = rec.predict_proba(x)
    np.testing.assert_array_equal(rec.predict_proba(x), all_at_once)
    one_by_one = np.concatenate([rec.predict_proba(x[i:i + 1]) for i in range(len(x))])
    np.testing.assert_allclose(one_by_one, all_at_once, rtol=1e-5, atol=1e-6)


def test_the_default_network_is_small():
    # The recipe asks for roughly 50k-150k parameters at the receiver's 108 subcarriers;
    # far more would overfit a few hundred recorded windows.
    assert 50_000 <= CnnRecognizer(rate_hz=RATE_HZ).n_parameters(108) <= 150_000


@pytest.mark.parametrize("n_subcarriers, rate_hz, window_s", [(52, 25.0, 3.0), (192, 100.0, 2.0)])
def test_subcarrier_count_rate_and_window_length_are_not_fixed(n_subcarriers, rate_hz, window_s):
    rng = np.random.default_rng(60)
    x_train, y_train = make_set(3, rng, n_subcarriers, rate_hz=rate_hz, window_s=window_s)
    x_val, y_val = make_set(2, rng, n_subcarriers, rate_hz=rate_hz, window_s=window_s)
    rec = CnnRecognizer(rate_hz=rate_hz, **TINY).fit(x_train, y_train, x_val, y_val)
    assert rec.predict(x_val).shape == (x_val.shape[0],)


def test_a_gain_change_per_packet_does_not_change_the_prediction():
    rec = fitted(seed=10, per_packet_gain=True)
    x_test, _ = make_set(3, np.random.default_rng(61), 20)
    # ESP32 AGC scales every subcarrier of a packet by the same factor.
    gain = np.random.default_rng(62).uniform(0.5, 2.0, (x_test.shape[0], x_test.shape[1], 1))
    np.testing.assert_allclose(rec.predict_proba(x_test * gain), rec.predict_proba(x_test),
                               rtol=1e-4, atol=1e-5)


def test_a_fixed_scale_per_subcarrier_hardly_changes_the_prediction():
    # How strongly each subcarrier responds depends on where the boards stand, not on the
    # gesture; each subcarrier is scaled to unit deviation per window. Not exact, because the
    # per-packet gain (a mean over subcarriers) moves a little with the scales.
    rec = fitted(seed=11, per_packet_gain=True)
    x_test, _ = make_set(3, np.random.default_rng(63), 20)
    scale = np.random.default_rng(64).uniform(0.8, 1.2, x_test.shape[2])
    scale = scale / scale.mean()
    np.testing.assert_allclose(rec.predict_proba(x_test * scale), rec.predict_proba(x_test),
                               rtol=1e-3, atol=1e-3)


@pytest.fixture(scope="module")
def trained():
    return fitted(seed=12)


@pytest.fixture(scope="module")
def trained_with_gain():
    return fitted(seed=12, per_packet_gain=True)


BOTH = ["trained", "trained_with_gain"]  # without and with the per-packet gain step


def _windows(n=2, n_subcarriers=20):
    x, _ = make_set(n, np.random.default_rng(70), n_subcarriers)
    return x


def test_wrong_subcarrier_count_at_prediction_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match="20 subcarriers"):
        trained.predict(_windows(n_subcarriers=30))


def test_training_and_validation_with_different_subcarrier_counts_is_an_error():
    x_train, y_train, _, _ = data(71)
    x_val, y_val = make_set(2, np.random.default_rng(72), 30)
    with pytest.raises(ValueError, match="subcarriers"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val, y_val)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_missing_or_infinite_values_give_a_clear_error(trained, value):
    x = _windows()
    x[0, 10, 5] = value
    with pytest.raises(ValueError, match="finite"):
        trained.predict(x)


def test_no_windows_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match="no windows"):
        trained.predict(_windows()[:0])


def test_windows_must_be_three_dimensional(trained):
    with pytest.raises(ValueError, match="shape"):
        trained.predict(_windows()[0])


def test_complex_csi_instead_of_amplitude_gives_a_clear_error(trained):
    with pytest.raises(ValueError, match="amplitude"):
        trained.predict(_windows().astype(complex))


@pytest.mark.parametrize("length", [0, 1])
def test_a_window_without_enough_time_samples_gives_a_clear_error(trained, length):
    with pytest.raises(ValueError, match="too short"):
        trained.predict(_windows()[:, :length, :])


def test_a_packet_with_zero_amplitude_gives_a_clear_error_with_the_gain_step(trained_with_gain):
    x = _windows()
    x[0, 10, :] = 0.0
    with pytest.raises(ValueError, match="positive"):
        trained_with_gain.predict(x)


@pytest.mark.parametrize("model", BOTH)
@pytest.mark.parametrize("level", [10.0, 0.0, -3.0])
def test_a_window_without_any_motion_gets_a_label_not_a_crash(model, level, request):
    # A perfectly flat window has zero deviation on every subcarrier (0/0 if not handled).
    # Zero and negative levels are only valid input without the gain step.
    rec = request.getfixturevalue(model)
    flat = np.full((1, 150, 20), level)
    if rec.settings["per_packet_gain"] and level <= 0:
        with pytest.raises(ValueError, match="positive"):
            rec.predict(flat)
        return
    assert np.all(np.isfinite(rec.predict_proba(flat)))
    assert rec.predict(flat)[0] in CLASS_LABELS


def test_unknown_class_label_is_an_error():
    x_train, y_train, x_val, y_val = data(73)
    y_train = y_train.astype(object)  # a '<U10' array would cut the label to 'double_pus'
    y_train[0] = "double_push"
    with pytest.raises(ValueError, match="double_push"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val, y_val)


def test_labels_of_the_wrong_length_are_an_error():
    x_train, y_train, x_val, y_val = data(74)
    with pytest.raises(ValueError, match="labels"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train[:-1], x_val, y_val)


@pytest.mark.parametrize("split", ["training", "validation"])
def test_a_split_without_every_class_is_an_error(split):
    x_train, y_train, x_val, y_val = data(75)
    keep_t = y_train != "push" if split == "training" else np.ones(len(y_train), bool)
    keep_v = y_val != "push" if split == "validation" else np.ones(len(y_val), bool)
    with pytest.raises(ValueError, match=f"{split}.*push"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train[keep_t], y_train[keep_t],
                                                     x_val[keep_v], y_val[keep_v])


def test_labels_given_as_a_list_are_accepted():
    x_train, y_train, x_val, y_val = data(76)
    rec = CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, list(y_train), x_val, list(y_val))
    assert rec.predict(x_val).shape == (len(y_val),)


# Saving and loading: the comparison (GES-90) and the real-time service load the saved model.

RECORD_FIELDS = {"settings", "seed", "rate_hz", "n_receivers", "n_subcarriers", "n_time_samples",
                 "class_labels", "dataset_version", "code_commit", "code_dirty", "versions",
                 "val_macro_f1", "epochs_trained", "created_utc"}


def _record(path):
    return json.loads((path / cnn_module.RECORD_FILE).read_text(encoding="utf-8"))


def test_a_saved_model_loads_and_predicts_identically(trained, tmp_path):
    trained.save(tmp_path / "run", dataset_version="synthetic-v1")
    loaded = CnnRecognizer.load(tmp_path / "run")
    x = _windows(3)
    np.testing.assert_array_equal(loaded.predict_proba(x), trained.predict_proba(x))
    np.testing.assert_array_equal(loaded.predict(x), trained.predict(x))
    assert loaded.settings == trained.settings
    assert (loaded.seed, loaded.rate_hz) == (trained.seed, trained.rate_hz)


def test_the_run_record_holds_what_is_needed_to_repeat_the_run(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1", extra={"split": "GES-86 v0"})
    record = _record(tmp_path)
    assert RECORD_FIELDS <= set(record)
    assert record["dataset_version"] == "synthetic-v1"
    assert record["seed"] == 12
    assert record["rate_hz"] == RATE_HZ
    assert record["n_receivers"] == 1
    assert record["n_subcarriers"] == 20
    assert record["n_time_samples"] == 150
    assert record["class_labels"] == list(CLASS_LABELS)
    assert record["settings"]["channels"] == TINY["channels"]
    assert record["epochs_trained"] == len(trained.history_)
    assert record["val_macro_f1"] == pytest.approx(trained.val_macro_f1_)
    assert record["extra"] == {"split": "GES-86 v0"}
    assert datetime.datetime.fromisoformat(record["created_utc"]).tzinfo is not None


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
                   cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A git repository with one commit; the expected commit is read from .git, not from git."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init")
    (path / "code.py").write_text("x = 1\n", encoding="utf-8")
    _git(path, "add", "code.py")
    _git(path, "commit", "-m", "first")
    ref = (path / ".git" / "HEAD").read_text(encoding="utf-8").split()[1]
    return path, (path / ".git" / ref).read_text(encoding="utf-8").strip()


def test_a_clean_working_tree_gives_its_commit_and_not_dirty(repo):
    path, commit = repo
    assert cnn_module._code_state(path) == (commit, False)


@pytest.mark.parametrize("change", ["edit", "new_file"])
def test_uncommitted_changes_mark_the_code_as_dirty(repo, change):
    # The commit alone would name code that does not contain the change.
    path, commit = repo
    name = "code.py" if change == "edit" else "other.py"
    (path / name).write_text("x = 2\n", encoding="utf-8")
    assert cnn_module._code_state(path) == (commit, True)


def test_the_run_record_holds_the_code_state(trained, tmp_path, monkeypatch):
    monkeypatch.setattr(cnn_module, "_code_state", lambda repo: ("abc123", True))
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    assert (record["code_commit"], record["code_dirty"]) == ("abc123", True)


@pytest.mark.parametrize("error", [FileNotFoundError("git"),
                                   subprocess.CalledProcessError(128, "git")])
def test_without_git_the_code_state_is_unknown_and_saving_still_works(trained, tmp_path,
                                                                      monkeypatch, error):
    def no_git(*args, **kwargs):
        raise error
    monkeypatch.setattr(cnn_module.subprocess, "run", no_git)
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    assert (record["code_commit"], record["code_dirty"]) == ("unknown", "unknown")


def test_the_run_record_names_the_library_versions_and_thread_count(trained, tmp_path):
    # The same seed gives other weights with another torch version or thread count.
    import platform
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    assert record["versions"] == {"python": platform.python_version(),
                                  "numpy": np.__version__, "torch": torch.__version__}
    assert record["settings"]["num_threads"] == 1


def test_no_window_data_is_saved(trained, tmp_path):
    # The repository is public; a run directory must be safe to keep next to the code.
    trained.save(tmp_path, dataset_version="synthetic-v1")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [cnn_module.RECORD_FILE, cnn_module.WEIGHTS_FILE])
    assert (tmp_path / cnn_module.RECORD_FILE).stat().st_size < 4096

    def lists(value):
        if isinstance(value, dict):
            for v in value.values():
                yield from lists(v)
        elif isinstance(value, list):
            yield value
            for v in value:
                yield from lists(v)
    assert all(len(v) <= len(CLASS_LABELS) for v in lists(_record(tmp_path)))
    state = torch.load(tmp_path / cnn_module.WEIGHTS_FILE, weights_only=True)
    n_values = sum(t.numel() for t in state.values())
    expected = sum(t.numel() for t in trained.network_.state_dict().values())
    assert n_values == expected  # weights and BatchNorm statistics only


def test_saving_before_fit_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="fit"):
        CnnRecognizer(rate_hz=RATE_HZ).save(tmp_path, dataset_version="synthetic-v1")


@pytest.mark.parametrize("version", ["", "   ", None, 3])
def test_the_dataset_version_is_required(trained, tmp_path, version):
    with pytest.raises(ValueError, match="dataset_version"):
        trained.save(tmp_path, dataset_version=version)


def test_extra_that_cannot_be_written_as_json_is_an_error_and_nothing_is_saved(trained, tmp_path):
    with pytest.raises(ValueError, match="extra"):
        trained.save(tmp_path / "run", dataset_version="synthetic-v1", extra={"x": object()})
    assert not (tmp_path / "run").exists()


def test_saving_does_not_overwrite_an_earlier_run(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    with pytest.raises(FileExistsError):
        trained.save(tmp_path, dataset_version="synthetic-v2")
    assert _record(tmp_path)["dataset_version"] == "synthetic-v1"


def test_loading_a_folder_without_a_run_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=cnn_module.RECORD_FILE):
        CnnRecognizer.load(tmp_path)


def test_the_model_does_not_import_app_training_or_runtime_code():
    # README "Rules between the folders": models are core; runtime will load this module.
    tree = ast.parse(Path(cnn_module.__file__).read_text(encoding="utf-8"))
    imported = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    forbidden = ("gestura.app", "gestura.training", "gestura.evaluation", "gestura.runtime")
    assert not [m for m in imported if m and m.startswith(forbidden)]


def test_loading_a_model_saved_with_other_class_labels_is_an_error(trained, tmp_path):
    # The output columns follow CLASS_LABELS; a changed order would silently swap the classes.
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    record["class_labels"] = list(reversed(record["class_labels"]))
    (tmp_path / cnn_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="class labels"):
        CnnRecognizer.load(tmp_path)


@pytest.mark.parametrize("model", BOTH)
def test_amplitudes_too_large_to_average_give_a_clear_error(model, request):
    # 1e307 is finite, but the packet mean overflows (with the gain step) or the variance in
    # time overflows (without it); the window must not pass as flat.
    x = _windows()
    x[0, 10, :] = 1e307
    with pytest.raises(ValueError, match="too large"):
        request.getfixturevalue(model).predict(x)


def _huge(kind):
    x = _windows()
    if kind == "variance":  # the squares of the deviations overflow
        x[0, 10, 3] = 1e200
    elif kind == "mean":  # the sum over time overflows
        x[0, :, 3] = 1.5e308
    elif kind == "deviation":  # value minus time mean overflows
        x[0, :, 3] = np.where(np.arange(150) % 2 == 0, 1.7e308, -1.7e308)
    return x


@pytest.mark.parametrize("kind", ["variance", "mean", "deviation"])
def test_huge_values_without_the_gain_step_give_a_clear_error_not_nan(trained, kind):
    # Without the gain step the values are used as given, so nothing bounds them near 1.
    with pytest.raises(ValueError, match="too large"):
        trained.predict(_huge(kind))
    x_train, y_train, x_val, y_val = data(79)
    x_train[0] = _huge(kind)[0]
    with pytest.raises(ValueError, match="too large"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val, y_val)


def test_a_last_training_batch_of_one_window_does_not_crash():
    # BatchNorm in training mode needs more than one value per channel. Short windows (4
    # samples) are pooled to one sample by the third block, so 20 training windows in batches
    # of 19 would leave a batch with one value per channel: "Expected more than 1 value".
    x_train, y_train, x_val, y_val = data(77)
    x_train, x_val = x_train[:, 70:74, :], x_val[:, 70:74, :]
    rec = CnnRecognizer(rate_hz=RATE_HZ, **{**TINY, "n_blocks": 3, "batch_size": 19})
    rec.fit(x_train, y_train, x_val, y_val)
    assert rec.epochs_trained_ >= 1


# Window length (finding: a model trained on 3 s windows must not silently take 2 s windows).

def test_windows_of_another_length_at_prediction_give_a_clear_error(trained):
    with pytest.raises(ValueError, match="150 time samples"):
        trained.predict(_windows()[:, :100, :])


def test_a_loaded_model_also_checks_the_window_length(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    with pytest.raises(ValueError, match="150 time samples"):
        CnnRecognizer.load(tmp_path).predict(_windows()[:, :100, :])


def test_training_and_validation_with_different_window_lengths_is_an_error():
    x_train, y_train, x_val, y_val = data(78)
    with pytest.raises(ValueError, match="time samples"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, x_val[:, :100, :], y_val)


# Loading on another machine and from damaged files.

def test_a_model_saved_on_cuda_loads_on_a_machine_without_cuda(trained, tmp_path, monkeypatch):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    record["settings"]["device"] = "cuda"
    (tmp_path / cnn_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loaded = CnnRecognizer.load(tmp_path)
    assert loaded.settings["device"] == "cpu"
    x = _windows(3)
    np.testing.assert_array_equal(loaded.predict_proba(x), trained.predict_proba(x))
    with pytest.raises(ValueError, match="cuda"):  # an explicit device still wins
        CnnRecognizer.load(tmp_path, device="cuda")


def _damage(record):
    return {
        "missing key": lambda r: r.pop("seed"),
        "unknown setting": lambda r: r["settings"].update(colour=1),
        "missing setting": lambda r: r["settings"].pop("channels"),
        "other model": lambda r: r.update(model="threshold"),
        "wrong subcarrier count": lambda r: r.update(n_subcarriers=21),
        "bad window length": lambda r: r.update(n_time_samples="long"),
        "no receiver count": lambda r: r.pop("n_receivers"),
    }[record]


@pytest.mark.parametrize("damage, message", [
    ("missing key", "seed"), ("unknown setting", "colour"), ("missing setting", "channels"),
    ("other model", "threshold"), ("wrong subcarrier count", "weights"),
    ("bad window length", "n_time_samples"), ("no receiver count", "n_receivers"),
])
def test_a_damaged_run_record_gives_a_clear_error(trained, tmp_path, damage, message):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    _damage(damage)(record)
    (tmp_path / cnn_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        CnnRecognizer.load(tmp_path)


@pytest.mark.parametrize("text", ["[1, 2, 3]", "{not json", ""])
def test_a_run_record_that_is_not_a_json_object_gives_a_clear_error(trained, tmp_path, text):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    (tmp_path / cnn_module.RECORD_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=cnn_module.RECORD_FILE):
        CnnRecognizer.load(tmp_path)


def test_missing_weights_give_a_clear_error(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    (tmp_path / cnn_module.WEIGHTS_FILE).unlink()
    with pytest.raises(FileNotFoundError, match=cnn_module.WEIGHTS_FILE):
        CnnRecognizer.load(tmp_path)


# Saving.

@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_extra_with_nan_or_infinity_is_an_error(trained, tmp_path, value):
    # Python writes these as NaN/Infinity, which is not valid JSON for other readers.
    with pytest.raises(ValueError, match="extra"):
        trained.save(tmp_path / "run", dataset_version="synthetic-v1", extra={"score": value})
    assert not (tmp_path / "run").exists()


def test_a_failure_while_saving_leaves_no_half_written_run(trained, tmp_path, monkeypatch):
    # Weights without a record (or the reverse) would look like a run that cannot be loaded.
    def disk_full(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(Path, "write_text", disk_full)
    with pytest.raises(OSError, match="disk full"):
        trained.save(tmp_path / "run", dataset_version="synthetic-v1")
    monkeypatch.undo()
    assert list(tmp_path.iterdir()) == []


# Shared windows (GES-87) are (windows, receivers, time, subcarriers); 3-D input is one receiver.

@pytest.fixture(scope="module")
def two_receivers():
    """A model trained on two receivers of 10 subcarriers each, and test windows for it."""
    x_train, y_train, x_val, y_val = data(150)
    rec = CnnRecognizer(rate_hz=RATE_HZ, seed=15, per_packet_gain=True, **TINY)
    rec.fit(split_receivers(x_train, 2), y_train, split_receivers(x_val, 2), y_val)
    x_test = split_receivers(make_set(3, np.random.default_rng(151), 20)[0], 2)
    return rec, x_test


def test_one_receiver_in_four_dimensions_gives_the_same_prediction_as_three(trained):
    x = _windows(3)
    np.testing.assert_array_equal(trained.predict_proba(x[:, None]), trained.predict_proba(x))


def test_float32_windows_are_accepted(trained):
    # GES-87 stores windows as float32.
    x = _windows(3)
    np.testing.assert_allclose(trained.predict_proba(x[:, None].astype(np.float32)),
                               trained.predict_proba(x), rtol=1e-4, atol=1e-5)


def test_two_receivers_are_trained_and_predicted(two_receivers):
    rec, x_test = two_receivers
    assert rec.n_receivers_ == 2
    assert set(rec.predict(x_test)) <= set(CLASS_LABELS)


def test_a_gain_change_on_one_receiver_does_not_change_the_prediction(two_receivers):
    # Each receiver has its own AGC, so its packets are scaled independently of the other's.
    rec, x_test = two_receivers
    changed = x_test.copy()
    changed[:, 1] *= np.random.default_rng(152).uniform(0.2, 5.0, (len(x_test), 150, 1))
    np.testing.assert_allclose(rec.predict_proba(changed), rec.predict_proba(x_test),
                               rtol=1e-4, atol=1e-5)


def test_another_receiver_count_at_prediction_gives_a_clear_error(two_receivers):
    rec, x_test = two_receivers
    with pytest.raises(ValueError, match="2 receivers"):
        rec.predict(x_test[:, :1])


def test_training_and_validation_with_different_receiver_counts_is_an_error():
    x_train, y_train, x_val, y_val = data(153)
    with pytest.raises(ValueError, match="receivers"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(split_receivers(x_train, 2), y_train,
                                                   x_val, y_val)


def test_a_saved_two_receiver_model_keeps_its_receiver_count(two_receivers, tmp_path):
    rec, x_test = two_receivers
    rec.save(tmp_path, dataset_version="synthetic-v1")
    assert _record(tmp_path)["n_receivers"] == 2
    loaded = CnnRecognizer.load(tmp_path)
    np.testing.assert_array_equal(loaded.predict_proba(x_test), rec.predict_proba(x_test))
    with pytest.raises(ValueError, match="2 receivers"):
        loaded.predict(x_test[:, :1])


# The per-packet gain step is a switch, off by default: the shared WindowConfig (GES-87) owns
# it, and its Normalizer z-scores windows, which then have negative values.

def _z_per_channel(x):
    """Each subcarrier of each receiver centred and scaled to unit deviation in time, as the
    network input (windows, receivers * subcarriers, time); no gain step."""
    x = x if x.ndim == 4 else x[:, None]
    z = (x - x.mean(axis=2, keepdims=True)) / x.std(axis=2, keepdims=True)
    n, r, t, s = z.shape
    return z.transpose(0, 1, 3, 2).reshape(n, r * s, t)


def _with_packet_gain(x, seed):
    """x with every packet of every receiver scaled by its own factor (ESP32 AGC)."""
    gain = np.random.default_rng(seed).uniform(0.5, 2.0, x.shape[:-1] + (1,))
    return x * gain


def test_the_per_packet_gain_step_is_off_by_default():
    assert CnnRecognizer(rate_hz=RATE_HZ).settings["per_packet_gain"] is False


@pytest.mark.parametrize("n_receivers", [1, 2])
def test_without_the_gain_step_packets_are_not_divided_by_their_gain(n_receivers):
    x = _with_packet_gain(split_receivers(_windows(3), n_receivers), 160)
    off, _ = _prepare(x, per_packet_gain=False)
    np.testing.assert_allclose(off.numpy(), _z_per_channel(x), rtol=1e-5, atol=1e-5)
    on, _ = _prepare(x, per_packet_gain=True)
    assert not np.allclose(off.numpy(), on.numpy(), atol=1e-2)


def test_with_and_without_the_gain_step_a_packet_gain_change_matters_only_without(trained,
                                                                                trained_with_gain):
    x = _windows(3)
    changed = _with_packet_gain(x, 161)
    np.testing.assert_allclose(trained_with_gain.predict_proba(changed),
                               trained_with_gain.predict_proba(x), rtol=1e-4, atol=1e-5)
    assert not np.allclose(trained.predict_proba(changed), trained.predict_proba(x), atol=1e-3)


def _training_z_score(x_train):
    """A per-channel affine map with statistics of the training windows only, like the
    shared Normalizer: (x - mean) / std per receiver and subcarrier."""
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True)
    return lambda x: (x - mean) / std


def test_without_the_gain_step_a_per_channel_affine_map_does_not_change_the_prediction(trained):
    # The per-window z-score per channel removes any a * x + b per channel (a > 0), so the
    # model gives the same answer on raw windows and on windows z-scored by the Normalizer.
    x_train, _, _, _ = data(112)  # the data of the trained fixture (seed 12)
    normalize = _training_z_score(x_train)
    x = _windows(4)
    np.testing.assert_allclose(trained.predict_proba(normalize(x)), trained.predict_proba(x),
                               rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(trained.predict(normalize(x)), trained.predict(x))


def test_without_the_gain_step_z_scored_windows_with_negative_values_train_and_predict():
    x_train, y_train, x_val, y_val = data(162)
    normalize = _training_z_score(x_train)
    z_train, z_val = normalize(x_train), normalize(x_val)
    assert z_train.min() < 0 and z_val.min() < 0
    rec = CnnRecognizer(rate_hz=RATE_HZ, seed=5, **TINY).fit(z_train, y_train, z_val, y_val)
    x_test, _ = make_set(3, np.random.default_rng(163), 20)
    proba = rec.predict_proba(normalize(x_test))
    assert np.all(np.isfinite(proba))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    assert set(rec.predict(normalize(x_test))) <= set(CLASS_LABELS)


@pytest.mark.parametrize("model", BOTH)
def test_a_saved_model_keeps_its_gain_setting(model, request, tmp_path):
    rec = request.getfixturevalue(model)
    rec.save(tmp_path, dataset_version="synthetic-v1")
    assert _record(tmp_path)["settings"]["per_packet_gain"] is rec.settings["per_packet_gain"]
    loaded = CnnRecognizer.load(tmp_path)
    assert loaded.settings["per_packet_gain"] is rec.settings["per_packet_gain"]
    x = _with_packet_gain(_windows(3), 164)
    np.testing.assert_array_equal(loaded.predict_proba(x), rec.predict_proba(x))


def test_a_run_saved_before_the_gain_setting_loads_with_the_gain_step(trained_with_gain,
                                                                     tmp_path):
    # Runs saved before the switch always divided by the packet gain.
    trained_with_gain.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    del record["settings"]["per_packet_gain"]
    (tmp_path / cnn_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    loaded = CnnRecognizer.load(tmp_path)
    assert loaded.settings["per_packet_gain"] is True
    x = _with_packet_gain(_windows(3), 165)
    np.testing.assert_array_equal(loaded.predict_proba(x), trained_with_gain.predict_proba(x))


@pytest.mark.parametrize("value", ["yes", 1, 0, None])
def test_a_gain_setting_that_is_not_true_or_false_in_the_run_record_is_an_error(trained, tmp_path,
                                                                               value):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    record["settings"]["per_packet_gain"] = value
    (tmp_path / cnn_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="per_packet_gain"):
        CnnRecognizer.load(tmp_path)


# Fit without validation windows (Sprint 5: one training session per fold, no validation).

def _train(seed):
    x_train, y_train, _, _ = data(seed)
    return x_train, y_train


@pytest.fixture(scope="module")
def trained_without_validation():
    x_train, y_train = _train(112)
    return CnnRecognizer(rate_hz=RATE_HZ, seed=12, **TINY).fit(x_train, y_train)


def test_without_validation_training_runs_every_epoch_without_early_stopping(monkeypatch):
    # patience=1 would stop a run with validation early; without validation it is not used.
    epochs = []
    batches = cnn_module._batches
    monkeypatch.setattr(cnn_module, "_batches", lambda *a: epochs.append(1) or batches(*a))
    rec = CnnRecognizer(rate_hz=RATE_HZ, seed=3, **{**TINY, "max_epochs": 5, "patience": 1})
    rec.fit(*_train(170))
    assert len(epochs) == 5
    assert rec.epochs_trained_ == rec.best_epoch_ == len(rec.history_) == 5
    assert [h["epoch"] for h in rec.history_] == [1, 2, 3, 4, 5]
    assert all(h["val_macro_f1"] is None for h in rec.history_)


def test_without_validation_the_weights_of_the_last_epoch_are_kept(monkeypatch):
    # Reference: the same training with validation, where every epoch scores higher than the
    # one before (a fake score), so that run keeps the weights of its last epoch.
    x_train, y_train, x_val, y_val = data(171)
    settings = {**TINY, "max_epochs": 4, "patience": 4}
    x_test, _ = make_set(3, np.random.default_rng(172), 20)
    no_val = CnnRecognizer(rate_hz=RATE_HZ, seed=6, **settings).fit(x_train, y_train)

    calls = []
    monkeypatch.setattr(cnn_module, "macro_f1", lambda *a: calls.append(1) or len(calls) / 10)
    last = CnnRecognizer(rate_hz=RATE_HZ, seed=6, **settings).fit(x_train, y_train, x_val, y_val)
    assert last.best_epoch_ == 4
    assert ([h["train_loss"] for h in no_val.history_]
            == [h["train_loss"] for h in last.history_])
    np.testing.assert_array_equal(no_val.predict_proba(x_test), last.predict_proba(x_test))


def test_without_validation_the_training_windows_need_every_class():
    x_train, y_train = _train(173)
    keep = y_train != "push"
    with pytest.raises(ValueError, match=r"training windows have no examples of: \['push'\]"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train[keep], y_train[keep])


@pytest.mark.parametrize("give", ["x_val", "y_val"])
def test_only_one_of_the_validation_arguments_is_an_error(give):
    x_train, y_train, x_val, y_val = data(174)
    kwargs = {"x_val": x_val} if give == "x_val" else {"y_val": y_val}
    with pytest.raises(ValueError, match="give both x_val and y_val, or neither of them"):
        CnnRecognizer(rate_hz=RATE_HZ, **TINY).fit(x_train, y_train, **kwargs)


def test_the_fit_records_which_windows_chose_the_kept_weights(trained, trained_without_validation):
    _, _, x_val, y_val = data(112)  # the data of both fixtures (seed 12)
    x_train, y_train = _train(112)
    assert trained.selected_on_ == "validation"
    assert trained.val_macro_f1_ == trained.fit_macro_f1_
    assert trained.fit_macro_f1_ == pytest.approx(macro_f1(y_val, trained.predict(x_val)))

    no_val = trained_without_validation
    assert no_val.selected_on_ == "training"
    assert no_val.val_macro_f1_ is None
    assert no_val.fit_macro_f1_ == pytest.approx(macro_f1(y_train, no_val.predict(x_train)))


def test_before_fit_nothing_is_recorded():
    rec = CnnRecognizer(rate_hz=RATE_HZ)
    assert rec.selected_on_ is None and rec.val_macro_f1_ is None and rec.fit_macro_f1_ is None


def test_without_validation_the_same_seed_gives_identical_predictions():
    x_train, y_train = _train(175)
    x_test, _ = make_set(3, np.random.default_rng(176), 20)
    a = CnnRecognizer(rate_hz=RATE_HZ, seed=8, **TINY).fit(x_train, y_train)
    b = CnnRecognizer(rate_hz=RATE_HZ, seed=8, **TINY).fit(x_train, y_train)
    np.testing.assert_array_equal(a.predict_proba(x_test), b.predict_proba(x_test))


def test_a_run_without_validation_is_saved_and_loaded(trained_without_validation, tmp_path):
    rec = trained_without_validation
    rec.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    assert record["selected_on"] == "training"
    assert record["val_macro_f1"] is None
    assert record["fit_macro_f1"] == pytest.approx(rec.fit_macro_f1_)
    assert record["epochs_trained"] == record["best_epoch"] == TINY["max_epochs"]
    loaded = CnnRecognizer.load(tmp_path)
    assert (loaded.selected_on_, loaded.val_macro_f1_) == ("training", None)
    assert loaded.fit_macro_f1_ == pytest.approx(rec.fit_macro_f1_)
    assert loaded.epochs_trained_ == loaded.best_epoch_ == TINY["max_epochs"]
    x = _windows(3)
    np.testing.assert_array_equal(loaded.predict_proba(x), rec.predict_proba(x))


def test_a_run_with_validation_records_it(trained, tmp_path):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    assert record["selected_on"] == "validation"
    assert record["fit_macro_f1"] == pytest.approx(record["val_macro_f1"])
    loaded = CnnRecognizer.load(tmp_path)
    assert loaded.selected_on_ == "validation"
    assert loaded.fit_macro_f1_ == pytest.approx(trained.val_macro_f1_)


def test_a_run_saved_before_fitting_without_validation_loads_as_a_validation_run(trained, tmp_path):
    # Runs saved before this change always had validation windows.
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = _record(tmp_path)
    del record["selected_on"], record["fit_macro_f1"]
    (tmp_path / cnn_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    loaded = CnnRecognizer.load(tmp_path)
    assert loaded.selected_on_ == "validation"
    assert loaded.val_macro_f1_ == loaded.fit_macro_f1_ == pytest.approx(trained.val_macro_f1_)


@pytest.mark.parametrize("change, message", [
    ({"selected_on": "test"}, "selected_on"),
    ({"selected_on": "validation", "val_macro_f1": None}, "val_macro_f1"),
    ({"selected_on": "training", "val_macro_f1": 0.5}, "val_macro_f1"),
    ({"fit_macro_f1": "high"}, "fit_macro_f1"),
])
def test_a_run_record_with_a_wrong_selection_gives_a_clear_error(trained, tmp_path, change,
                                                                  message):
    trained.save(tmp_path, dataset_version="synthetic-v1")
    record = {**_record(tmp_path), **change}
    (tmp_path / cnn_module.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        CnnRecognizer.load(tmp_path)
