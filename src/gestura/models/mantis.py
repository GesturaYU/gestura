"""Recognizer built on the pre-trained time-series encoder Mantis (GES-92).

Classifies each window as push, slow wave, fast wave or no gesture, with the same calls as
the threshold reference (models.threshold) and the CNN (models.cnn), so the three can be
compared. Mantis (package mantis-tsfm, checkpoint paris-noah/Mantis-8M) is an encoder of
8.1 M parameters that turns one time series of 512 samples into a vector of 256 numbers.

Input: windows of CSI amplitude, shape (windows, receivers, time, subcarriers) as made by
the shared window step (GES-87), or (windows, time, subcarriers) for one receiver, sampled
at a fixed rate. The window shape is fixed for the trained model.

Steps, in this order:
  1. optionally (per_packet_gain=True), each packet of each receiver is divided by its mean
     amplitude over that receiver's subcarriers (every ESP32 has its own AGC). This is off
     by default because the shared WindowConfig (GES-87) owns this step; doing it here as
     well would apply it twice, and it would fail on windows that its Normalizer has
     z-scored (negative values). Every subcarrier is then centred in time within its
     window, but not scaled, so a per-channel scale such as the Normalizer's 1/std does
     change what the PCA sees (unlike the CNN, whose per-window z-score removes it). The
     subcarriers of all receivers are the channels (receivers x subcarriers), 52-108 per
     receiver.
  2. channel reduction: Mantis encodes every channel on its own, so 100 or more channels
     would cost 100 or more encoder passes per window and give a very long feature vector
     for a few hundred windows. A PCA over channels (the package's MultichannelProjector)
     reduces them to n_channels. It is fitted on the training windows only; the validation
     and test windows are only transformed with it.
  3. length: every reduced channel is resized from the window length to 512 samples by
     linear interpolation, the length Mantis was pre-trained on (the encoder needs a
     multiple of its 32 patches). The shared window format does not change.
  4. each channel goes through the encoder; the channel vectors are joined to one vector
     of n_channels x 256 per window.

Two modes:
  - "frozen": the encoder is not changed. The vectors are standardised (StandardScaler) and
    classified with a logistic regression. Its regularisation C is either fixed in advance
    (the setting C) or, when C is None, chosen from C_GRID by the macro-F1 on the validation
    windows; the scaler and the regression are fitted on the training windows only.
  - "finetune": the encoder and a linear layer on top are trained together with AdamW and
    class weights. With validation windows they choose when to stop: after every epoch their
    macro-F1 is measured, and the weights of the best epoch are kept (as in models.cnn).
    Without them, training runs exactly max_epochs epochs and keeps the last weights.

Validation windows are optional (see MantisRecognizer.fit). In Sprint 5 there are none: each
evaluation fold trains on one session and tests on the other, and the split protocol does not
allow a session to be divided. The settings are then fixed in advance; for the frozen mode
that means a fixed C (C = 10 is the planned Sprint 5 setting), since there is nothing to
choose C on.

Weights: weights=None builds the encoder with random weights; this is only for tests and is
recorded as "random-init" in the run record. Otherwise weights is a local folder holding the
Mantis-8M download (model.safetensors, optionally config.json). Nothing is downloaded here.
The run record names three things about the weights, all taken at fit time and kept, so a
later change to the folder does not change them: the folder, the SHA-256 of the
model.safetensors bytes that were loaded (the real identity of the weights), and the
download commit. That commit is only read from the folder name when the folder is a
huggingface_hub snapshot (snapshots/<commit>), else "unknown"; it is a label, not a check of
the content. The encoder is MantisV1, the class the mantis-tsfm README names for this
checkpoint; it reads the checkpoint's legacy 'vit_unit.' key names.

Licence of the pre-trained weights, to be documented wherever the weights are used: the
model card of paris-noah/Mantis-8M (revision bc7d5ab40c02133386a28e2c127f35c17c86901d) says
license: apache-2.0, and that revision holds no LICENSE file (only README.md, config.json
and model.safetensors). The package mantis-tsfm 1.1.0 is Apache-2.0 (its LICENSE file and
package metadata), but the hub metadata in its code (mantis/architecture/version1.py, the
MantisV1 and Mantis8M classes) says license="mit".

save() writes the projection, the encoder and the classifier weights and a run record;
load() restores a recognizer from them without the original weights folder. No window data
is saved.
"""
import copy
import datetime
import functools
import hashlib
import importlib.metadata
import inspect
import json
import platform
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch import nn

from gestura.models.cnn import (DEVICES, MAX_SEED, _check_same_shape, _class_weights,
                                _code_state, _missing_classes, _number, _positive_int, _seeded,
                                _threads)
from gestura.models.threshold import (CLASS_LABELS, _check_labels, _check_windows,
                                      check_gain_flag, check_rate, macro_f1, packet_gain)

MODEL_NAME = "mantis"
MODES = ("frozen", "finetune")
SEQ_LEN = 512  # Mantis pre-training length; the encoder needs a multiple of its 32 patches
EMBED_DIM = 256  # length of the vector the encoder gives per channel
MIN_SAMPLES = 2  # a window needs two time samples to be interpolated
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)  # logistic regression regularisation, frozen mode
# Largest deviation from the time mean that is passed on. The encoder computes in 32-bit floats
# and takes variances of its input (and of its difference) over 512 samples; after the PCA a
# value can grow by 2 * sqrt(channels). 1e12 keeps those sums far below the float32 limit
# (3.4e38) for any channel count up to many thousands, while CSI amplitudes are at most a few
# hundred and Normalizer output a few tens.
MAX_DEVIATION = 1e12
HF_REPO_ID = "paris-noah/Mantis-8M"
RANDOM_INIT = "random-init"
PRETRAINED_FILE = "model.safetensors"
PRETRAINED_CONFIG = "config.json"
WEIGHTS_FILE = "model.pt"
RECORD_FILE = "run.json"
# Architecture settings that a config.json next to the weights must agree with (MantisV1 defaults).
ARCHITECTURE = {"seq_len": SEQ_LEN, "hidden_dim": EMBED_DIM, "num_patches": 32,
                "hidden_dim_scalar_enc": 32, "epsilon_scalar_enc": 1.1, "transf_depth": 6,
                "transf_num_heads": 8, "transf_mlp_dim": 512, "transf_dim_head": 128,
                "scalar_scales": None}
_SHA = re.compile(r"[0-9a-f]{40}")
# Constant buffers that the published checkpoint does not store (the constructor sets them).
OPTIONAL_PRETRAINED_KEYS = ("tokgen_unit.scalar_encoders.0.scales",
                            "tokgen_unit.scalar_encoders.1.scales")


def _check_weights_folder(weights):
    """None, or a folder with the Mantis weights file; a clear error naming the path otherwise."""
    if weights is None:
        return None
    if not isinstance(weights, (str, Path)):
        raise ValueError(f"weights must be None or the path of a folder, got {weights!r}")
    path = Path(weights)
    if not path.is_dir():
        raise ValueError(f"weights folder {path} does not exist; download {HF_REPO_ID} "
                         "into it first (nothing is downloaded here)")
    if not (path / PRETRAINED_FILE).is_file():
        raise ValueError(f"weights folder {path} has no {PRETRAINED_FILE}")
    return str(path)


def _new_encoder(device):
    from mantis.architecture import MantisV1
    return MantisV1(device=device)


def _one_line(error):
    return " ".join(str(error).split()) or type(error).__name__


def _load_pretrained(encoder, folder):
    """Copy the weights in folder into encoder (a fresh MantisV1) and return the SHA-256 of
    the bytes that were loaded; clear ValueError if they are damaged or belong to another
    architecture. The file is read once, so the hash is that of the weights actually used."""
    from safetensors.torch import load as load_bytes
    path = Path(folder)
    config_path = path / PRETRAINED_CONFIG
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ValueError(f"{config_path} is not valid JSON: {error}") from None
        if not isinstance(config, dict):
            raise ValueError(f"{config_path} must hold a JSON object")
        differ = {k: config[k] for k in ARCHITECTURE if k in config and config[k] != ARCHITECTURE[k]}
        if differ:
            raise ValueError(f"the weights in {path} do not fit the Mantis-8M architecture: "
                             f"{PRETRAINED_CONFIG} has {differ}")
    raw = (path / PRETRAINED_FILE).read_bytes()
    try:
        state = load_bytes(raw)
    except Exception as error:  # safetensors reports damage with its own exception type
        raise ValueError(f"the weights in {path} are damaged: {_one_line(error)}") from None
    # The published file keeps the legacy 'vit_unit.' names (MantisV1 renames them on load) and
    # leaves out the constant 'scales' buffers, which the constructor already sets.
    try:
        result = encoder.load_state_dict(state, strict=False)
        bad_missing = [k for k in result.missing_keys if k not in OPTIONAL_PRETRAINED_KEYS]
        if bad_missing or result.unexpected_keys:
            raise RuntimeError(f"missing {bad_missing[:3]}, unexpected "
                               f"{list(result.unexpected_keys)[:3]}")
    except RuntimeError as error:
        raise ValueError(f"the weights in {path} do not fit the Mantis-8M architecture: "
                         f"{_one_line(error)}") from None
    return hashlib.sha256(raw).hexdigest()


def _revision(folder):
    """The commit of the download when folder is a huggingface_hub snapshot, else 'unknown'."""
    path = Path(folder)
    if path.parent.name == "snapshots" and _SHA.fullmatch(path.name):
        return path.name
    return "unknown"


def _prepare(x, per_packet_gain):
    """Windows -> (windows, receivers * subcarriers, time) as float64, and the window shape
    (receivers, time samples, subcarriers).

    With per_packet_gain the gain is removed per receiver (each has its own AGC; positive
    amplitude needed); without it the values are used as given and may be negative. Every
    channel is then centred in time within its window (not scaled). Both use only the window
    itself. The channels are the subcarriers of the first receiver, then those of the
    second, ...
    """
    x = _check_windows(x)
    n, n_receivers, length, n_subcarriers = x.shape
    if length < MIN_SAMPLES:
        raise ValueError(f"windows are too short: {length} time samples, at least "
                         f"{MIN_SAMPLES} are needed")
    z = x / packet_gain(x) if per_packet_gain else x
    # Without the gain step the values are not bounded near 1, so the time mean or the
    # deviation from it can overflow, or be too large for the 32-bit encoder; that is an
    # error, not NaN or infinite input to the PCA and the encoder. (NaN fails the comparison.)
    with np.errstate(over="ignore", invalid="ignore"):
        z = z - z.mean(axis=2, keepdims=True)
        bounded = np.all(np.abs(z) <= MAX_DEVIATION)
    if not bounded:
        raise ValueError(f"amplitude values are too large: their deviation from the time mean "
                         f"must stay within {MAX_DEVIATION:g} (the encoder computes in 32-bit "
                         "floats)")
    z = z.transpose(0, 1, 3, 2).reshape(n, n_receivers * n_subcarriers, length)
    return z, (n_receivers, length, n_subcarriers)


def _fit_projection(z, n_channels):
    """PCA over channels fitted on prepared training windows z (windows, channels, time) with
    the package's MultichannelProjector; returns (mean, components) as plain arrays.

    The full SVD solver is asked for so that the result does not depend on a random solver.
    """
    from mantis.adapters import MultichannelProjector
    from sklearn.decomposition import PCA
    projector = MultichannelProjector(n_channels, base_projector=functools.partial(
        PCA, svd_solver="full"))
    projector.fit(z)
    pca = projector.base_projector_
    return pca.mean_.copy(), pca.components_.copy()


def _project(z, mean, components):
    """(windows, channels, time) -> (windows, n_channels, time); the same formula as
    MultichannelProjector.transform with a PCA, written out so a loaded model needs no sklearn
    object."""
    return np.einsum("nct,kc->nkt", z - mean[None, :, None], components)


def _resize(x):
    """(windows, channels, time) -> float32 tensor (windows * channels, 1, SEQ_LEN).

    Linear interpolation as in the mantis-tsfm README (torch interpolate, align_corners=False);
    every channel becomes one series for the encoder, window by window.
    """
    n, channels, length = x.shape
    series = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).reshape(
        n * channels, 1, length)
    return nn.functional.interpolate(series, size=SEQ_LEN, mode="linear", align_corners=False)


class _Standardize(nn.Module):
    """StandardScaler as a layer: (x - mean) / scale with fitted, fixed values."""

    def __init__(self, n_features):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("scale", torch.ones(n_features))

    def forward(self, x):
        return (x - self.mean) / self.scale


def _new_head(mode, n_features):
    """Frozen: scaler + logistic regression (filled in by fit); finetune: one linear layer."""
    linear = nn.Linear(n_features, len(CLASS_LABELS))
    return nn.Sequential(_Standardize(n_features), linear) if mode == "frozen" else linear


def _check_c(c):
    """None (choose C from C_GRID on validation windows) or a positive finite number."""
    if c is None:
        return None
    if (isinstance(c, bool) or not isinstance(c, (int, float, np.integer, np.floating))
            or not np.isfinite(c) or c <= 0):
        raise ValueError(f"C must be None or a positive finite number, got {c!r}")
    return float(c)


def _check_settings(s):
    if not isinstance(s["mode"], str) or s["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {s['mode']!r}")
    s["C"] = _check_c(s["C"])
    if s["mode"] == "finetune" and s["C"] is not None:
        raise ValueError(f"C is only used in the frozen mode; the finetune mode has no "
                         f"logistic regression, got C={s['C']!r}")
    for name in ("n_channels", "batch_size", "max_epochs", "patience", "num_threads"):
        s[name] = _positive_int(name, s[name])
    for name in ("learning_rate", "weight_decay"):
        s[name] = _number(name, s[name])
    if not np.isfinite(s["learning_rate"]) or s["learning_rate"] <= 0:
        raise ValueError(f"learning_rate must be a positive number, got {s['learning_rate']!r}")
    if not np.isfinite(s["weight_decay"]) or s["weight_decay"] < 0:
        raise ValueError(f"weight_decay must be zero or positive, got {s['weight_decay']!r}")
    if s["device"] not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {s['device']!r}")
    if s["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("device 'cuda' was asked for but CUDA is not available; use 'cpu'")
    s["weights"] = _check_weights_folder(s["weights"])
    s["per_packet_gain"] = check_gain_flag(s["per_packet_gain"])
    return s


class MantisRecognizer:
    def __init__(self, rate_hz, seed=0, *, mode="frozen", n_channels=8, weights=None,
                 learning_rate=2e-4, weight_decay=0.05, batch_size=16, max_epochs=30, patience=5,
                 device="cpu", num_threads=1, per_packet_gain=False, C=None):
        self.rate_hz = check_rate(rate_hz)
        if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
                or not 0 <= seed <= MAX_SEED):
            raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}, got {seed!r}")
        self.seed = int(seed)
        self.settings = _check_settings({
            "mode": mode, "n_channels": n_channels, "weights": weights,
            "learning_rate": learning_rate, "weight_decay": weight_decay,
            "batch_size": batch_size, "max_epochs": max_epochs, "patience": patience,
            "device": device, "num_threads": num_threads, "per_packet_gain": per_packet_gain,
            "C": C,
        })
        self.encoder_ = None
        self.selected_on_ = None
        self.val_macro_f1_ = None
        self.fit_macro_f1_ = None

    def _build_encoder(self):
        """Mantis encoder with random weights, or with the weights of the weights folder; also
        the SHA-256 of the loaded weights file and the download commit (None for random)."""
        encoder = _new_encoder(self.settings["device"])
        folder = self.settings["weights"]
        if folder is None:
            return encoder, None, None
        return encoder, _load_pretrained(encoder, folder), _revision(folder)

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        """Fit on the training windows; validation windows, if given, only choose C (frozen,
        when C is None) or the epoch to keep (finetune), and give the validation score.

        The projection, the scaler and the classifier are fitted on the training windows only.

        Without validation windows (both None):
          - frozen: the fixed C setting is used; without one this is an error, as there is
            nothing to choose C on. C = 10 is the planned Sprint 5 setting.
          - finetune: training runs exactly max_epochs epochs, with no early stopping, and keeps
            the weights of the last epoch; patience is not used.
        This is the Sprint 5 case: each evaluation fold trains on one session and tests on the
        other, and the split protocol does not allow a session to be divided, so there is no
        validation data and the settings are fixed in advance. With validation windows and a
        fixed C, that C is used (no grid search) and the validation score is still measured.
        Giving only one of x_val and y_val is an error.

        The training windows, and the validation windows if given, must hold all four classes.

        After fitting:
          selected_on_     "validation" or "training": the windows behind fit_macro_f1_;
          fit_macro_f1_    macro-F1 of the kept model on the validation windows, or on the
                           training windows without them (then an optimistic number, not a
                           test result);
          val_macro_f1_    the same number with validation windows, None without them;
          c_, c_scores_    frozen: the C used, and the validation macro-F1 of every C tried
                           (None without validation windows);
          best_epoch_, epochs_trained_, history_
                           finetune: the epoch kept and the epochs run (both max_epochs without
                           validation), and per epoch the training loss and the validation
                           macro-F1 (None without validation).
        """
        if (x_val is None) != (y_val is None):
            raise ValueError("give both x_val and y_val, or neither of them")
        with_val = x_val is not None
        if not with_val and self.settings["mode"] == "frozen" and self.settings["C"] is None:
            raise ValueError("the frozen mode without validation windows has nothing to choose "
                             "C on; give a fixed C (C = 10 is the planned Sprint 5 setting)")
        gain = self.settings["per_packet_gain"]
        z_train, shape = _prepare(x_train, gain)
        y_train = _check_labels(y_train, z_train.shape[0])
        splits = [("training", y_train)]
        if with_val:
            z_val, val_shape = _prepare(x_val, gain)
            y_val = _check_labels(y_val, z_val.shape[0])
            _check_same_shape(shape, val_shape, "training windows have")
            splits.append(("validation", y_val))
        for name, y in splits:
            missing = _missing_classes(y)
            if missing:
                raise ValueError(f"{name} windows have no examples of: {missing}")
        s = self.settings
        n_inputs = z_train.shape[1]
        if s["n_channels"] > n_inputs:
            raise ValueError(f"n_channels is {s['n_channels']}, but the windows have only "
                             f"{n_inputs} channels (receivers x subcarriers)")

        # Everything is fitted on a staged copy and taken over only on success, so a refit that
        # fails leaves the previous model as it was.
        staged = object.__new__(type(self))
        staged.rate_hz, staged.seed, staged.settings = self.rate_hz, self.seed, dict(s)
        staged.n_receivers_, staged.n_time_samples_, staged.n_subcarriers_ = shape
        staged.projection_ = _fit_projection(z_train, s["n_channels"])
        x_train = _resize(_project(z_train, *staged.projection_))
        x_val = _resize(_project(z_val, *staged.projection_)) if with_val else None
        with _threads(s["num_threads"]), _seeded(self.seed, s["device"]) as generator:
            staged.encoder_, staged.weights_sha256_, staged.hf_revision_ = staged._build_encoder()
            staged.head_ = _new_head(s["mode"], s["n_channels"] * EMBED_DIM).to(s["device"])
            if s["mode"] == "frozen":
                staged._fit_frozen(x_train, y_train, x_val, y_val)
            else:
                staged._fit_finetune(x_train, y_train, x_val, y_val, generator)
        staged.selected_on_ = "validation" if with_val else "training"
        self.__dict__ = staged.__dict__
        return self

    def _embed(self, series):
        """Encoder vectors (windows, n_channels * EMBED_DIM) of resized series, no gradients."""
        self.encoder_.eval()
        device = self.settings["device"]
        step = self.settings["batch_size"] * self.settings["n_channels"]
        with torch.no_grad():
            out = torch.cat([self.encoder_(series[i:i + step].to(device)).cpu()
                             for i in range(0, series.shape[0], step)])
        return out.reshape(-1, self.settings["n_channels"] * EMBED_DIM)

    def _fit_frozen(self, x_train, y_train, x_val, y_val):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        e_train = self._embed(x_train).double().numpy()
        scaler = StandardScaler().fit(e_train)
        self.head_[0].mean.copy_(torch.from_numpy(scaler.mean_))
        self.head_[0].scale.copy_(torch.from_numpy(scaler.scale_))
        targets = np.array([CLASS_LABELS.index(label) for label in y_train])
        fixed = self.settings["C"]
        grid = C_GRID if fixed is None else (fixed,)
        e_val = None if x_val is None else self._embed(x_val)
        best, scores = None, {}
        for c in grid:
            classifier = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
            classifier.fit(scaler.transform(e_train), targets)
            linear = self.head_[1]
            with torch.no_grad():
                linear.weight.copy_(torch.from_numpy(classifier.coef_))
                linear.bias.copy_(torch.from_numpy(classifier.intercept_))
            if e_val is None:  # only a fixed C gets here (checked in fit)
                best = (c, None)
                break
            scores[c] = macro_f1(y_val, self._labels(self._head_logits(e_val)))
            if best is None or scores[c] > scores[best[0]]:  # ties keep the smaller C
                best = (c, copy.deepcopy(linear.state_dict()))
        if e_val is None:
            e_train = torch.from_numpy(e_train).float()
            self.c_, self.c_scores_ = best[0], None
            self.val_macro_f1_ = None
            self.fit_macro_f1_ = macro_f1(y_train, self._labels(self._head_logits(e_train)))
            return
        self.head_[1].load_state_dict(best[1])
        self.c_, self.c_scores_ = best[0], scores
        self.val_macro_f1_ = self.fit_macro_f1_ = scores[best[0]]

    def _fit_finetune(self, x_train, y_train, x_val, y_val, generator):
        s = self.settings
        device = s["device"]
        k = s["n_channels"]
        targets = torch.tensor([CLASS_LABELS.index(label) for label in y_train])
        weights = torch.tensor(_class_weights(y_train), dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        parameters = list(self.encoder_.parameters()) + list(self.head_.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=s["learning_rate"],
                                      weight_decay=s["weight_decay"])
        series = x_train.reshape(-1, k, 1, SEQ_LEN)  # (windows, channels, 1, SEQ_LEN)
        n = series.shape[0]
        history = []
        best_score, best_state, best_epoch = -1.0, None, 0
        for epoch in range(1, s["max_epochs"] + 1):
            self.encoder_.train()
            self.head_.train()
            total = 0.0
            for idx in torch.randperm(n, generator=generator).split(s["batch_size"]):
                batch = series[idx].reshape(-1, 1, SEQ_LEN).to(device)
                logits = self.head_(self.encoder_(batch).reshape(idx.numel(), k * EMBED_DIM))
                loss = loss_fn(logits, targets[idx].to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * idx.numel()
            if x_val is None:  # no early stopping: every epoch runs, the last one is kept
                history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": None})
                continue
            score = macro_f1(y_val, self._labels(self._logits_resized(x_val)))
            history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": score})
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy((self.encoder_.state_dict(), self.head_.state_dict()))
            elif epoch - best_epoch >= s["patience"]:
                break
        self.history_ = history
        self.epochs_trained_ = len(history)
        if x_val is None:
            self.best_epoch_ = len(history)
            self.val_macro_f1_ = None
            self.fit_macro_f1_ = macro_f1(y_train, self._labels(self._logits_resized(x_train)))
            return
        self.encoder_.load_state_dict(best_state[0])
        self.head_.load_state_dict(best_state[1])
        self.best_epoch_ = best_epoch
        self.val_macro_f1_ = self.fit_macro_f1_ = best_score

    def _head_logits(self, embeddings):
        self.head_.eval()
        with torch.no_grad():
            return self.head_(embeddings.to(self.settings["device"])).cpu()

    def _logits_resized(self, series):
        return self._head_logits(self._embed(series))

    @staticmethod
    def _labels(logits):
        return np.array(CLASS_LABELS)[logits.argmax(dim=1).numpy()]

    def _logits(self, x):
        if self.encoder_ is None:
            raise RuntimeError("call fit before predict")
        z, shape = _prepare(x, self.settings["per_packet_gain"])
        expected = (self.n_receivers_, self.n_time_samples_, self.n_subcarriers_)
        _check_same_shape(expected, shape, "the model was trained on")
        with _threads(self.settings["num_threads"]):
            return self._logits_resized(_resize(_project(z, *self.projection_)))

    def predict_proba(self, x):
        """Return class probabilities, shape (windows, 4), columns in CLASS_LABELS order."""
        return torch.softmax(self._logits(x).double(), dim=1).numpy()

    def predict(self, x):
        """Return one class label per window."""
        return self._labels(self._logits(x))

    def save(self, path_dir, dataset_version, extra=None):
        """Write the weights (projection, encoder, classifier) and the run record to a new
        folder; return the folder.

        dataset_version names the data the model was trained on (given by the caller);
        extra is any further JSON information about the run, such as the split used.
        Both files are written to a temporary folder first, so a failure leaves no half run.
        The encoder is saved even in frozen mode, so a run loads without the weights folder.
        """
        if self.encoder_ is None:
            raise RuntimeError("call fit before save")
        if not isinstance(dataset_version, str) or not dataset_version.strip():
            raise ValueError(f"dataset_version must be a non-empty string, got {dataset_version!r}")
        s = self.settings
        folder = s["weights"]
        commit, dirty = _code_state(Path(__file__).parent)
        finetune = s["mode"] == "finetune"
        record = {
            "model": MODEL_NAME,
            "dataset_version": dataset_version,
            "code_commit": commit,
            "code_dirty": dirty,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "torch": torch.__version__, "scikit-learn": sklearn.__version__,
                         "mantis-tsfm": importlib.metadata.version("mantis-tsfm")},
            "weights_source": RANDOM_INIT if folder is None else folder,
            "pretrained": folder is not None,
            "hf_repo_id": HF_REPO_ID,
            "hf_revision": self.hf_revision_,
            "weights_sha256": self.weights_sha256_,
            "encoder_class": "MantisV1",
            "seq_len": SEQ_LEN,
            "seed": self.seed,
            "rate_hz": self.rate_hz,
            "n_receivers": self.n_receivers_,
            "n_subcarriers": self.n_subcarriers_,
            "n_time_samples": self.n_time_samples_,
            "class_labels": list(CLASS_LABELS),
            "settings": s,
            "selected_on": self.selected_on_,
            "val_macro_f1": self.val_macro_f1_,
            "fit_macro_f1": self.fit_macro_f1_,
            "c": None if finetune else self.c_,
            "best_epoch": self.best_epoch_ if finetune else None,
            "epochs_trained": self.epochs_trained_ if finetune else None,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "extra": extra,
        }
        try:
            text = json.dumps(record, indent=2, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"extra must hold JSON values only (no NaN or infinity): "
                             f"{error}") from None

        state = {"projection.mean": torch.from_numpy(self.projection_[0]),
                 "projection.components": torch.from_numpy(self.projection_[1])}
        state.update({f"encoder.{k}": v for k, v in self.encoder_.state_dict().items()})
        state.update({f"head.{k}": v for k, v in self.head_.state_dict().items()})

        path = Path(path_dir)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"{path} already exists and is not empty; use a new folder")
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
        try:
            torch.save(state, staging / WEIGHTS_FILE)
            (staging / RECORD_FILE).write_text(text, encoding="utf-8")
            if path.exists():
                path.rmdir()
            staging.replace(path)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return path

    @classmethod
    def load(cls, path_dir, device=None):
        """Restore a recognizer saved with save(); the original weights folder is not needed.

        device overrides the saved device; without it a model saved on CUDA loads on the CPU
        when CUDA is not available.
        """
        path = Path(path_dir)
        record = _read_record(path)
        settings = dict(record["settings"])
        weights_folder = settings.pop("weights")
        if weights_folder is not None and not isinstance(weights_folder, str):
            raise ValueError(f"{path / RECORD_FILE}: the 'weights' setting must be a path or "
                             f"null, got {weights_folder!r}")
        if device is not None:
            settings["device"] = device
        elif settings["device"] == "cuda" and not torch.cuda.is_available():
            settings["device"] = "cpu"
        rec = cls(record["rate_hz"], seed=record["seed"], weights=None, **settings)
        rec.settings["weights"] = weights_folder
        rec.n_receivers_ = record["n_receivers"]
        rec.n_subcarriers_ = record["n_subcarriers"]
        rec.n_time_samples_ = record["n_time_samples"]

        weights = path / WEIGHTS_FILE
        if not weights.is_file():
            raise FileNotFoundError(f"no saved run in {path}: {WEIGHTS_FILE} is missing")
        s = rec.settings
        try:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        except Exception as error:  # torch reports damage with several exception types
            raise ValueError(f"the weights in {weights} are damaged: "
                             f"{str(error).splitlines()[0]}") from None
        try:
            mean = state["projection.mean"].numpy()
            components = state["projection.components"].numpy()
            n_inputs = rec.n_receivers_ * rec.n_subcarriers_
            if mean.shape != (n_inputs,) or components.shape != (s["n_channels"], n_inputs):
                raise RuntimeError(f"projection of shape {components.shape}")
            with _seeded(rec.seed, s["device"]):  # the random start is overwritten below
                encoder = _new_encoder(s["device"])
            encoder.load_state_dict(_part(state, "encoder."))
            head = _new_head(s["mode"], s["n_channels"] * EMBED_DIM).to(s["device"])
            head.load_state_dict(_part(state, "head."))
        except (KeyError, RuntimeError) as error:
            raise ValueError(f"the weights in {weights} do not match the run record: "
                             f"{_one_line(error)}") from None
        rec.projection_ = (mean, components)
        rec.encoder_, rec.head_ = encoder.to(s["device"]), head
        rec.selected_on_ = record["selected_on"]
        rec.val_macro_f1_ = record["val_macro_f1"]
        rec.fit_macro_f1_ = record["fit_macro_f1"]
        rec.c_ = record["c"]
        rec.weights_sha256_ = record.get("weights_sha256")
        rec.hf_revision_ = record.get("hf_revision")
        rec.best_epoch_ = record["best_epoch"]
        rec.epochs_trained_ = record["epochs_trained"]
        rec.history_ = None  # not saved; the run record keeps the summary
        return rec


def _part(state, prefix):
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


SETTING_NAMES = tuple(name for name, p in inspect.signature(MantisRecognizer).parameters.items()
                      if p.kind is p.KEYWORD_ONLY)
_NUMBER = (int, float)
# Runs saved before the per-packet gain switch have no such setting; they always divided by
# the packet gain, so they load with it. Runs saved before the fixed C setting always chose C
# from the grid on validation windows.
LEGACY_SETTINGS = {"per_packet_gain": True, "C": None}
RECORD_TYPES = {"model": str, "rate_hz": _NUMBER, "seed": int, "n_receivers": int,
                "n_subcarriers": int, "n_time_samples": int, "class_labels": list,
                "settings": dict}
SELECTIONS = ("validation", "training")
OPTIONAL_TYPES = {"c": _NUMBER, "best_epoch": int, "epochs_trained": int,
                  "weights_sha256": str, "hf_revision": str}


def _read_record(path):
    """The run record in path, checked so that a damaged file gives one clear ValueError."""
    record_path = path / RECORD_FILE
    if not record_path.is_file():
        raise FileNotFoundError(f"no saved run in {path}: {RECORD_FILE} is missing")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{record_path} is not valid JSON: {error}") from None
    if not isinstance(record, dict):
        raise ValueError(f"{record_path} must hold a JSON object, got {type(record).__name__}")
    if "model" in record and record["model"] != MODEL_NAME:
        raise ValueError(f"{record_path} is a run of model {record['model']!r}, not {MODEL_NAME!r}")
    # Runs saved before fitting without validation was possible always had validation windows,
    # and their only score was the validation score.
    record.setdefault("selected_on", "validation")
    if record["selected_on"] not in SELECTIONS:
        raise ValueError(f"{record_path}: 'selected_on' must be one of {SELECTIONS}, "
                         f"got {record['selected_on']!r}")
    if record["selected_on"] == "validation":
        record.setdefault("fit_macro_f1", record.get("val_macro_f1"))
        scores = {"val_macro_f1": _NUMBER, "fit_macro_f1": _NUMBER}
    else:
        scores = {"val_macro_f1": type(None), "fit_macro_f1": _NUMBER}
    for key, kind in {**RECORD_TYPES, **scores}.items():
        if key not in record:
            raise ValueError(f"{record_path} has no {key!r}")
        if isinstance(record[key], bool) or not isinstance(record[key], kind):
            raise ValueError(f"{record_path}: {key!r} has the wrong type: {record[key]!r}")
    for key, kind in OPTIONAL_TYPES.items():
        value = record.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, kind)):
            raise ValueError(f"{record_path}: {key!r} has the wrong type: {value!r}")
    if record["class_labels"] != list(CLASS_LABELS):
        raise ValueError(f"the model was saved with class labels {record['class_labels']}, "
                         f"this code uses {list(CLASS_LABELS)}")
    for key in ("n_receivers", "n_subcarriers", "n_time_samples"):
        if record[key] < 1:
            raise ValueError(f"{record_path}: {key!r} must be positive, got {record[key]}")
    record["settings"] = {**LEGACY_SETTINGS, **record["settings"]}
    missing = sorted(set(SETTING_NAMES) - set(record["settings"]))
    unknown = sorted(set(record["settings"]) - set(SETTING_NAMES))
    if missing or unknown:
        raise ValueError(f"{record_path}: settings missing {missing}, unknown {unknown}")
    fixed = _check_c(record["settings"]["C"])
    if fixed is not None and record.get("c") != fixed:
        raise ValueError(f"{record_path}: 'c' is {record.get('c')!r}, but the fixed C setting "
                         f"is {fixed!r}")
    return record
