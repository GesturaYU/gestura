"""GES-102: the replay with a real saved CNN run (GES-89), trained on a synthetic session.

Needs torch (requirements-models.txt); skipped without it. In CI the `models` job runs it
(CONTRIBUTING.md). It checks that a saved run loads and runs, not how well it recognizes: the
network is tiny and barely trained.
"""
import json

import numpy as np
import pytest

pytest.importorskip("torch", reason="torch not installed; install requirements-models.txt")

from gestura.models.cnn import CnnRecognizer  # noqa: E402
from gestura.processing import load_windows  # noqa: E402
from gestura.processing.synthetic import make_synthetic_session  # noqa: E402
from gestura.runtime.replay import load_recognizer, main, read_command_log  # noqa: E402


def test_a_saved_cnn_run_is_replayed_from_the_command_line(tmp_path):
    folder = make_synthetic_session(tmp_path / "ds")
    windows = load_windows(folder)
    rec = CnnRecognizer(windows.rate_hz, seed=0, channels=8, n_blocks=2, max_epochs=2)
    rec.fit(windows.X, windows.class_label)
    run = rec.save(tmp_path / "run", "synthetic")

    loaded, record = load_recognizer(run)
    assert record["model"] == "cnn" and record["dataset_version"] == "synthetic"
    np.testing.assert_allclose(loaded.predict_proba(windows.X), rec.predict_proba(windows.X), atol=1e-6)

    out = tmp_path / "commands.ndjson"
    assert main([folder, "--model", str(run), "--out", str(out), "--threshold", "0.3"]) == 0
    header, events, summary = read_command_log(out)
    assert header["model"]["model"] == "cnn" and header["threshold"] == 0.3
    assert summary["windows_used"] > 0 and summary["trials"] == len(windows) == 8
    assert all(e["confidence"] >= 0.3 for e in events if e["kind"] == "gesture")
    json.dumps(events, allow_nan=False)
