"""The fixed Sprint 5 settings of the three recognizers, and one call to make each of them.

Sprint 5 has no validation data (docs/evaluation-splits-v1.md, Section 8), so no setting is
chosen on Sprint 5 data: the values below were fixed in advance on the October feasibility
recordings and are written on the Confluence page "Sprint 5 Fixed Model Settings". Every value
is written out here, also where it equals the recognizer's default, so that a later change of a
default does not change the Sprint 5 models.

    rec = make_recognizer("cnn", windows.rate_hz, seed=s)        # or "threshold", "mantis"
    rec.fit(train.X, train.class_label)                          # training session(s) only
    labels = rec.predict(test.X)                                 # one label per window, in order

The GES-87 windows are used with WindowConfig defaults (per_packet_gain=False) and without the
Normalizer. The threshold rule is deterministic: it takes a seed so that every model is called
alike, and ignores it. Mantis needs the folder of the pre-trained Mantis-8M weights; nothing is
downloaded here.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

MODELS = ("threshold", "cnn", "mantis")

# Revision of paris-noah/Mantis-8M on the Hugging Face hub that the settings were chosen with.
MANTIS_REVISION = "bc7d5ab40c02133386a28e2c127f35c17c86901d"
# SHA-256 of model.safetensors in that revision: the identity of the weights themselves.
MANTIS_SHA256 = "d5077b60438c477a627feeef0e7365588bdb351eaa5b5bcfb0b3d5fc5804f8c8"

FIXED_SETTINGS = {
    "threshold": {"per_packet_gain": False},
    "cnn": {
        "max_epochs": 40, "learning_rate": 1e-3, "weight_decay": 1e-2, "batch_size": 32,
        "dropout": 0.4, "channels": 64, "n_blocks": 4, "kernel_size": 7,
        "augment_shift": True, "augment_scale": True, "augment_mask": True,
        "num_threads": 1, "per_packet_gain": False,
    },
    "mantis": {"mode": "frozen", "n_channels": 8, "C": 10.0, "num_threads": 1,
               "per_packet_gain": False},
}

# The seed limit of models.cnn, repeated here because importing that module needs torch and
# the threshold model must work without it.
MAX_SEED = 2**63 - 1

_NETWORKS = ("cnn", "mantis")


def _check_seed(seed):
    # The same rule as the CNN and Mantis recognizers, so the threshold rule refuses alike.
    import numpy as np
    if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
            or not 0 <= seed <= MAX_SEED):
        raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}, got {seed!r}")


def _check_mantis_revision(folder):
    """Refuse a hub snapshot of another revision; a copied folder has no revision to check
    (_check_mantis_file checks the weights themselves)."""
    from gestura.models.mantis import _revision
    revision = _revision(folder)
    if revision not in ("unknown", MANTIS_REVISION):
        raise ValueError(f"mantis_weights {folder} is revision {revision}; the Sprint 5 "
                         f"settings use revision {MANTIS_REVISION}")


def _check_mantis_file(folder):
    """Refuse weights that are not the agreed file, whatever the folder is called."""
    from gestura.models.mantis import PRETRAINED_FILE
    path = folder / PRETRAINED_FILE
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != MANTIS_SHA256:
        raise ValueError(f"{path} has SHA-256 {found}; the Sprint 5 settings use the file of "
                         f"revision {MANTIS_REVISION}, SHA-256 {MANTIS_SHA256}")


def make_recognizer(model, rate_hz, seed=0, *, mantis_weights=None, device="cpu"):
    """A new, unfitted recognizer of `model` with the fixed Sprint 5 settings.

    model: "threshold", "cnn" or "mantis". rate_hz: the window rate (Windows.rate_hz). seed:
    the seed of the CNN and Mantis (the runner loops over the CNN seeds); the threshold rule
    ignores it. mantis_weights: folder of the Mantis-8M weights, required for "mantis" and
    refused for the others. device: "cpu" (the reproducible reference) or a torch device, for
    the CNN and Mantis only.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {', '.join(MODELS)}, got {model!r}")
    _check_seed(seed)
    if model != "mantis" and mantis_weights is not None:
        raise ValueError(f"mantis_weights is only for mantis, not for {model}")
    if model not in _NETWORKS and device != "cpu":
        raise ValueError(f"device is only for the CNN and Mantis; {model} runs on the CPU")
    settings = copy.deepcopy(FIXED_SETTINGS[model])

    if model == "threshold":
        from gestura.models.threshold import ThresholdRecognizer
        return ThresholdRecognizer(rate_hz, **settings)
    if model == "cnn":
        from gestura.models.cnn import CnnRecognizer
        return CnnRecognizer(rate_hz, seed=seed, device=device, **settings)
    if mantis_weights is None:
        raise ValueError("mantis needs mantis_weights: the folder of the pre-trained Mantis-8M "
                         f"weights, revision {MANTIS_REVISION} (random weights are not the "
                         "fixed setting)")
    _check_mantis_revision(Path(mantis_weights))
    from gestura.models.mantis import MantisRecognizer
    rec = MantisRecognizer(rate_hz, seed=seed, weights=mantis_weights, device=device, **settings)
    _check_mantis_file(Path(mantis_weights))  # after the recognizer checked that it exists
    return rec
