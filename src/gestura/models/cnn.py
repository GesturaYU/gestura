"""Recognizer trained from scratch: a small 1D convolutional network (GES-89).

Classifies each window as push, slow wave, fast wave or no gesture, with the same
calls as the threshold reference (models.threshold), so the two can be compared.

Input: windows of CSI amplitude, shape (windows, receivers, time, subcarriers) as made by
the shared window step (GES-87), or (windows, time, subcarriers) for one receiver, sampled
at a fixed rate. Any rate, window length and receiver and subcarrier count can be trained;
the window shape is then fixed for the trained model.

Input to the network, computed per window without learned statistics, so nothing
from the validation or test windows can leak into it:
  - optionally (per_packet_gain=True), each packet of each receiver is divided by its mean
    amplitude over that receiver's subcarriers, which removes the gain that each receiver
    applies to a whole packet (every ESP32 has its own AGC). This is off by default because
    the shared WindowConfig (GES-87) owns this step; doing it here as well would apply it
    twice, and it would fail on windows that its Normalizer has z-scored (negative values);
  - each subcarrier of each receiver is then centred and scaled to unit standard
    deviation in time. This removes any per-channel a * x + b (a > 0), so without the gain
    step the model gives the same answer on raw windows and on Normalizer output;
  - the receivers' subcarriers are the input channels of the network (receivers x
    subcarriers) and time is the sequence axis.

Network: a few blocks of Conv1d + BatchNorm + ReLU (max pooling between blocks),
global average pooling over time, dropout and a linear layer to the four classes.

Training uses only the training windows for the weight updates. With validation windows,
they choose when to stop: after every epoch their macro-F1 is measured, and the weights of
the best epoch are kept (early stopping with patience). Without validation windows, training
runs exactly max_epochs epochs and keeps the weights of the last one (see CnnRecognizer.fit).

save() writes the weights and a run record (settings, seed, dataset version, code commit
and whether the working tree had uncommitted changes, library versions, whether validation
windows were used, their score and the epochs trained);
load() restores a recognizer from them without any training code. No window data is saved.

Reproducibility: on the CPU the same seed, settings (including num_threads), data and library
versions give identical weights. CUDA uses other kernels, so a CUDA run and a CPU run of the
same seed give different (equally valid) models; the CPU run is the reproducible reference.
"""
import contextlib
import copy
import datetime
import inspect
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gestura.models.threshold import (CLASS_LABELS, _check_labels, _check_windows,
                                      check_gain_flag, check_rate, macro_f1, packet_gain)

DEVICES = ("cpu", "cuda")
MIN_SAMPLES = 2  # a window needs at least two time samples to have a fluctuation
STD_FLOOR = 1e-8  # a subcarrier that does not change in time stays zero instead of 0/0
SCALE_RANGE = (0.75, 1.25)  # amplitude scaling factor per subcarrier
MASK_MAX_S = 0.3  # longest span of time that a time mask sets to zero
MODEL_NAME = "cnn"
MAX_SEED = 2**63 - 1  # torch seeds are 64-bit integers
WEIGHTS_FILE = "model.pt"
RECORD_FILE = "run.json"


def _prepare(x, per_packet_gain):
    """Windows -> network input (windows, receivers * subcarriers, time) and the window
    shape (receivers, time samples, subcarriers).

    Windows are (windows, receivers, time, subcarriers), or (windows, time, subcarriers)
    for one receiver. With per_packet_gain the gain is removed per receiver (each has its
    own AGC; positive amplitude needed); without it the values are used as given and may be
    negative. The input channels are the subcarriers of the first receiver, then those of
    the second, ...
    """
    x = _check_windows(x)
    n, n_receivers, length, n_subcarriers = x.shape
    if length < MIN_SAMPLES:
        raise ValueError(f"windows are too short: {length} time samples, at least "
                         f"{MIN_SAMPLES} are needed")
    z = x / packet_gain(x) if per_packet_gain else x
    # Without the gain step the values are not bounded near 1, so the time mean, the
    # deviation from it and the variance can overflow; that is an error, not NaN or infinite
    # network input (or a channel that silently becomes zero).
    with np.errstate(over="ignore", invalid="ignore"):
        z = z - z.mean(axis=2, keepdims=True)
        std = z.std(axis=2, keepdims=True)
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(std))):
        raise ValueError("amplitude values are too large to take their variance over time")
    z = z / np.maximum(std, STD_FLOOR)
    z = z.transpose(0, 1, 3, 2).reshape(n, n_receivers * n_subcarriers, length)
    tensor = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))
    return tensor, (n_receivers, length, n_subcarriers)


def _check_same_shape(expected, got, what):
    """Compare window shapes (receivers, time samples, subcarriers) with a clear error."""
    for name, e, g in zip(("receivers", "time samples", "subcarriers"), expected, got):
        if e != g:
            raise ValueError(f"{what} {e} {name}, got windows with {g} {name}")


def _augment(x, generator, rate_hz, shift=True, scale=True, mask=True):
    """Randomly changed copy of a training batch (windows, subcarriers, time).

    shift: every window is rolled in time by a random number of samples (circularly);
    scale: every subcarrier of every window is multiplied by a factor from SCALE_RANGE;
    mask:  one random span of at most MASK_MAX_S seconds is set to zero in every window.
    Used only on training batches, never on validation or prediction windows.
    """
    n, channels, length = x.shape
    out = x
    if shift:
        offsets = torch.randint(0, length, (n, 1, 1), generator=generator)
        index = (torch.arange(length).view(1, 1, length) - offsets) % length
        out = torch.gather(out, 2, index.expand(n, channels, length))
    if scale:
        low, high = SCALE_RANGE
        out = out * (low + (high - low) * torch.rand(n, channels, 1, generator=generator))
    if mask:
        max_len = max(1, min(length - 1, int(MASK_MAX_S * rate_hz)))
        span = torch.randint(1, max_len + 1, (n, 1, 1), generator=generator)
        start = (torch.rand(n, 1, 1, generator=generator) * (length - span + 1)).long()
        t = torch.arange(length).view(1, 1, length)
        out = out.masked_fill((t >= start) & (t < start + span), 0.0)
    return out


def _class_weights(y):
    """Loss weight per class (in CLASS_LABELS order): inverse frequency, 1 for a balanced set."""
    counts = np.array([np.sum(y == label) for label in CLASS_LABELS], dtype=float)
    return y.size / (len(CLASS_LABELS) * counts)


def _batches(order, batch_size):
    """Split the shuffled indices into batches; a last batch of one joins the one before it.

    BatchNorm in training mode needs more than one value per channel, and a window pooled
    down to one time sample in a batch of one would give exactly one.
    """
    batches = list(order.split(batch_size))
    if len(batches) > 1 and batches[-1].numel() == 1:
        batches[-2:] = [torch.cat(batches[-2:])]
    return batches


def _missing_classes(y):
    return [label for label in CLASS_LABELS if label not in set(y.tolist())]


class Network(nn.Module):
    def __init__(self, n_inputs, channels, n_blocks, kernel_size, dropout):
        super().__init__()
        layers = []
        width = n_inputs
        for i in range(n_blocks):
            if i > 0:
                # ceil_mode keeps a time sample when the length is odd or 1
                layers.append(nn.MaxPool1d(2, ceil_mode=True))
            layers += [nn.Conv1d(width, channels, kernel_size, padding=kernel_size // 2),
                       nn.BatchNorm1d(channels), nn.ReLU()]
            width = channels
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels, len(CLASS_LABELS))

    def forward(self, x):
        return self.head(self.dropout(self.features(x).mean(dim=2)))


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True,
                          timeout=10).stdout


def _code_state(repo):
    """(commit, dirty) of the git repository at repo; ("unknown", "unknown") without git.

    dirty is True when the working tree has uncommitted changes or new files, so the commit
    alone does not hold the code that ran.
    """
    try:
        commit = _git(repo, "rev-parse", "HEAD").strip()
        dirty = bool(_git(repo, "status", "--porcelain").strip())
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unknown"
    return (commit, dirty) if commit else ("unknown", "unknown")


@contextlib.contextmanager
def _seeded(seed, device):
    """Seed torch for the block and restore the caller's random state and cuDNN flags after it.

    Weight initialisation and dropout use torch's global generator, so it is seeded here;
    the caller's random numbers are not changed. On CUDA, cuDNN is asked for deterministic
    kernels; exact repeatability is only promised on the CPU.
    """
    cuda = device == "cuda"
    flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        try:
            yield torch.Generator().manual_seed(seed)
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags


@contextlib.contextmanager
def _threads(n):
    """Use n CPU threads for the block: sums over more threads add in another order, so the
    same seed gives different weights with a different thread count."""
    before = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def _check_settings(s):
    for name in ("dropout", "learning_rate", "weight_decay"):
        s[name] = _number(name, s[name])
    for name in ("channels", "n_blocks", "kernel_size", "batch_size", "max_epochs", "patience",
                 "num_threads"):
        s[name] = _positive_int(name, s[name])
    if s["batch_size"] < 2:
        raise ValueError(f"batch_size must be at least 2 (BatchNorm), got {s['batch_size']}")
    if s["kernel_size"] % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {s['kernel_size']}")
    if not 0.0 <= s["dropout"] < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {s['dropout']!r}")
    if not np.isfinite(s["learning_rate"]) or s["learning_rate"] <= 0:
        raise ValueError(f"learning_rate must be a positive number, got {s['learning_rate']!r}")
    if not np.isfinite(s["weight_decay"]) or s["weight_decay"] < 0:
        raise ValueError(f"weight_decay must be zero or positive, got {s['weight_decay']!r}")
    for name in ("augment_shift", "augment_scale", "augment_mask"):
        if not isinstance(s[name], bool):
            raise ValueError(f"{name} must be True or False, got {s[name]!r}")
    s["per_packet_gain"] = check_gain_flag(s["per_packet_gain"])
    if s["device"] not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {s['device']!r}")
    if s["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("device 'cuda' was asked for but CUDA is not available; use 'cpu'")
    return s


class CnnRecognizer:
    def __init__(self, rate_hz, seed=0, *, channels=64, n_blocks=4, kernel_size=7, dropout=0.4,
                 learning_rate=1e-3, weight_decay=1e-2, batch_size=32, max_epochs=60, patience=10,
                 augment_shift=True, augment_scale=True, augment_mask=True, device="cpu",
                 num_threads=1, per_packet_gain=False):
        self.rate_hz = check_rate(rate_hz)
        if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
                or not 0 <= seed <= MAX_SEED):
            raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}, got {seed!r}")
        self.seed = int(seed)
        self.settings = _check_settings({
            "channels": channels, "n_blocks": n_blocks, "kernel_size": kernel_size,
            "dropout": dropout, "learning_rate": learning_rate, "weight_decay": weight_decay,
            "batch_size": batch_size, "max_epochs": max_epochs, "patience": patience,
            "augment_shift": augment_shift, "augment_scale": augment_scale,
            "augment_mask": augment_mask, "device": device, "num_threads": num_threads,
            "per_packet_gain": per_packet_gain,
        })
        self.network_ = None
        self.selected_on_ = None
        self.val_macro_f1_ = None
        self.fit_macro_f1_ = None

    def _build(self, n_subcarriers, n_receivers=1):
        s = self.settings
        return Network(n_receivers * n_subcarriers, s["channels"], s["n_blocks"], s["kernel_size"],
                       s["dropout"]).to(s["device"])

    def n_parameters(self, n_subcarriers, n_receivers=1):
        """Number of trainable parameters of the network for this window shape."""
        return sum(p.numel() for p in self._build(n_subcarriers, n_receivers).parameters())

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        """Train on the training windows; validation windows, if given, choose the epoch to keep.

        With validation windows (x_val and y_val), their macro-F1 is measured after every
        epoch, training stops when it has not improved for `patience` epochs, and the weights
        of the best epoch are kept. The validation windows never reach a weight update.

        Without validation windows (both None), training runs exactly max_epochs epochs, with
        no early stopping, and keeps the weights of the last epoch; patience is not used. This
        is the Sprint 5 case: each evaluation fold trains on one session and tests on the
        other, and the split protocol does not allow a session to be divided, so there is no
        validation data. The settings, including the number of epochs, are fixed in advance,
        so there is nothing to choose and no epoch is picked on the training windows. Giving
        only one of x_val and y_val is an error.

        The training windows, and the validation windows if given, must hold all four classes.

        After fitting:
          selected_on_     "validation" or "training": the windows behind fit_macro_f1_;
          fit_macro_f1_    macro-F1 of the kept weights on the validation windows, or on the
                           training windows without them (then an optimistic number, not a
                           test result);
          val_macro_f1_    the same number with validation windows, None without them;
          best_epoch_      the epoch whose weights are kept (max_epochs without validation);
          epochs_trained_  the epochs that ran (max_epochs without validation);
          history_         per epoch: training loss and validation macro-F1 (None without).
        """
        if (x_val is None) != (y_val is None):
            raise ValueError("give both x_val and y_val, or neither of them")
        gain = self.settings["per_packet_gain"]
        x_train, shape = _prepare(x_train, gain)
        y_train = _check_labels(y_train, x_train.shape[0])
        splits = [("training", y_train)]
        if x_val is not None:
            x_val, val_shape = _prepare(x_val, gain)
            y_val = _check_labels(y_val, x_val.shape[0])
            _check_same_shape(shape, val_shape, "training windows have")
            splits.append(("validation", y_val))
        for name, y in splits:
            missing = _missing_classes(y)
            if missing:
                raise ValueError(f"{name} windows have no examples of: {missing}")

        with (_threads(self.settings["num_threads"]),
              _seeded(self.seed, self.settings["device"]) as generator):
            self._train(x_train, y_train, x_val, y_val, shape, generator)
        return self

    def _train(self, x_train, y_train, x_val, y_val, shape, generator):
        s = self.settings
        device = s["device"]
        targets = torch.tensor([CLASS_LABELS.index(label) for label in y_train])
        weights = torch.tensor(_class_weights(y_train), dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)

        self.n_receivers_, self.n_time_samples_, self.n_subcarriers_ = shape
        self.network_ = network = self._build(self.n_subcarriers_, self.n_receivers_)
        optimizer = torch.optim.AdamW(network.parameters(), lr=s["learning_rate"],
                                      weight_decay=s["weight_decay"])
        n = x_train.shape[0]
        history = []
        best_score, best_state, best_epoch = -1.0, None, 0
        for epoch in range(1, s["max_epochs"] + 1):
            network.train()
            total = 0.0
            for idx in _batches(torch.randperm(n, generator=generator), s["batch_size"]):
                batch = _augment(x_train[idx], generator, self.rate_hz, s["augment_shift"],
                                s["augment_scale"], s["augment_mask"]).to(device)
                loss = loss_fn(network(batch), targets[idx].to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * idx.numel()
            if x_val is None:  # no early stopping: every epoch runs, the last one is kept
                history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": None})
                continue
            score = macro_f1(y_val, self._predict_prepared(x_val))
            history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": score})
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy(network.state_dict())
            elif epoch - best_epoch >= s["patience"]:
                break

        self.history_ = history
        self.epochs_trained_ = len(history)
        if x_val is None:
            self.selected_on_ = "training"
            self.best_epoch_ = len(history)
            self.val_macro_f1_ = None
            self.fit_macro_f1_ = macro_f1(y_train, self._predict_prepared(x_train))
        else:
            network.load_state_dict(best_state)
            self.selected_on_ = "validation"
            self.best_epoch_ = best_epoch
            self.val_macro_f1_ = self.fit_macro_f1_ = best_score

    def _logits(self, x):
        self.network_.eval()
        with torch.no_grad(), _threads(self.settings["num_threads"]):
            return self.network_(x.to(self.settings["device"])).cpu()

    def _predict_prepared(self, x):
        return np.array(CLASS_LABELS)[self._logits(x).argmax(dim=1).numpy()]

    def _prepare_for_predict(self, x):
        if self.network_ is None:
            raise RuntimeError("call fit before predict")
        x, shape = _prepare(x, self.settings["per_packet_gain"])
        expected = (self.n_receivers_, self.n_time_samples_, self.n_subcarriers_)
        _check_same_shape(expected, shape, "the model was trained on")
        return x

    def predict_proba(self, x):
        """Return class probabilities, shape (windows, 4), columns in CLASS_LABELS order."""
        return torch.softmax(self._logits(self._prepare_for_predict(x)), dim=1).numpy()

    def predict(self, x):
        """Return one class label per window."""
        return self._predict_prepared(self._prepare_for_predict(x))

    def save(self, path_dir, dataset_version, extra=None):
        """Write the weights and the run record to a new folder; return the folder.

        dataset_version names the data the model was trained on (given by the caller);
        extra is any further JSON information about the run, such as the split used.
        Both files are written to a temporary folder first, so a failure leaves no half run.
        """
        if self.network_ is None:
            raise RuntimeError("call fit before save")
        if not isinstance(dataset_version, str) or not dataset_version.strip():
            raise ValueError(f"dataset_version must be a non-empty string, got {dataset_version!r}")
        commit, dirty = _code_state(Path(__file__).parent)
        record = {
            "model": MODEL_NAME,
            "dataset_version": dataset_version,
            "code_commit": commit,
            "code_dirty": dirty,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "torch": torch.__version__},
            "seed": self.seed,
            "rate_hz": self.rate_hz,
            "n_receivers": self.n_receivers_,
            "n_subcarriers": self.n_subcarriers_,
            "n_time_samples": self.n_time_samples_,
            "class_labels": list(CLASS_LABELS),
            "settings": self.settings,
            "n_parameters": sum(p.numel() for p in self.network_.parameters()),
            "selected_on": self.selected_on_,
            "val_macro_f1": self.val_macro_f1_,
            "fit_macro_f1": self.fit_macro_f1_,
            "best_epoch": self.best_epoch_,
            "epochs_trained": self.epochs_trained_,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "extra": extra,
        }
        try:
            text = json.dumps(record, indent=2, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"extra must hold JSON values only (no NaN or infinity): "
                             f"{error}") from None

        path = Path(path_dir)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"{path} already exists and is not empty; use a new folder")
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
        try:
            torch.save(self.network_.state_dict(), staging / WEIGHTS_FILE)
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
        """Restore a recognizer saved with save().

        device overrides the saved device; without it a model saved on CUDA loads on the CPU
        when CUDA is not available.
        """
        path = Path(path_dir)
        record = _read_record(path)
        settings = dict(record["settings"])
        if device is not None:
            settings["device"] = device
        elif settings["device"] == "cuda" and not torch.cuda.is_available():
            settings["device"] = "cpu"
        rec = cls(record["rate_hz"], seed=record["seed"], **settings)
        rec.n_receivers_ = record["n_receivers"]
        rec.n_subcarriers_ = record["n_subcarriers"]
        rec.n_time_samples_ = record["n_time_samples"]

        weights = path / WEIGHTS_FILE
        if not weights.is_file():
            raise FileNotFoundError(f"no saved run in {path}: {WEIGHTS_FILE} is missing")
        network = rec._build(rec.n_subcarriers_, rec.n_receivers_)
        try:
            state = torch.load(weights, map_location=settings["device"], weights_only=True)
            network.load_state_dict(state)
        except Exception as error:  # torch reports damage with several exception types
            raise ValueError(f"the weights in {weights} do not match the run record "
                             f"or are damaged: {str(error).splitlines()[0]}") from None
        rec.network_ = network
        rec.selected_on_ = record["selected_on"]
        rec.val_macro_f1_ = record["val_macro_f1"]
        rec.fit_macro_f1_ = record["fit_macro_f1"]
        rec.best_epoch_ = record["best_epoch"]
        rec.epochs_trained_ = record["epochs_trained"]
        rec.history_ = None  # not saved; the run record keeps the summary
        return rec


SETTING_NAMES = tuple(name for name, p in inspect.signature(CnnRecognizer).parameters.items()
                      if p.kind is p.KEYWORD_ONLY)
_NUMBER = (int, float)
# Runs saved before the per-packet gain switch have no such setting; they always divided by
# the packet gain, so they load with it.
LEGACY_SETTINGS = {"per_packet_gain": True}
RECORD_TYPES = {"model": str, "rate_hz": _NUMBER, "seed": int, "n_receivers": int,
                "n_subcarriers": int,
                "n_time_samples": int, "class_labels": list, "settings": dict,
                "best_epoch": int, "epochs_trained": int}
SELECTIONS = ("validation", "training")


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
    if record["model"] != MODEL_NAME:
        raise ValueError(f"{record_path} is a run of model {record['model']!r}, not {MODEL_NAME!r}")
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
    return record
