"""GES-87: sessions -> labeled, normalized amplitude windows, on synthetic sessions."""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pytest

from gestura.dataset.validate import validate_session
from gestura.processing import (Normalizer, SUBCARRIERS, WindowConfig, Windows, load_session, load_windows,
                                make_windows, window_at)
from gestura.processing.__main__ import _inside, main
from gestura.processing.synthetic import make_synthetic_session
from gestura.processing.windows import amplitude

COUNTS = {"push": 2, "slow_wave": 2, "fast_wave": 2, "no_gesture": 2}


@pytest.fixture(scope="module")
def session_dir(tmp_path_factory):
    return make_synthetic_session(tmp_path_factory.mktemp("ds"), counts=COUNTS)


def test_the_fixture_follows_the_contract(session_dir):
    report = validate_session(session_dir)
    assert report.passed, [str(f) for f in report.findings]


def test_one_window_per_trial_with_its_label_and_shape(session_dir):
    w = load_windows(session_dir)
    assert w.X.shape == (8, 1, 150, 52) and w.X.dtype == np.float32
    assert list(w.trial_id) == list(range(1, 9))
    assert sorted(w.class_label) == sorted(c for c, n in COUNTS.items() for _ in range(n))
    assert w.receiver_ids == ("rx1",) and w.subcarriers == SUBCARRIERS and w.rate_hz == 50
    assert w.skipped == []
    with open(os.path.join(session_dir, "trials.csv"), encoding="utf-8") as f:
        rows = f.read().splitlines()[1:]
    assert [r.split(",")[2] for r in rows] == list(w.class_label)  # labels in trial order


def test_windows_carry_the_signal_of_their_own_trial(session_dir):
    w = load_windows(session_dir)
    motion = w.X.std(axis=2).mean(axis=(1, 2))
    still = motion[w.class_label == "no_gesture"]
    moving = motion[w.class_label != "no_gesture"]
    assert still.max() * 3 < moving.min()  # windows are not shifted into the neighbouring rest
    fast = w.X[w.class_label == "fast_wave"][0, 0, :, 0]
    spectrum = np.abs(np.fft.rfft(fast - fast.mean()))
    assert np.fft.rfftfreq(150, 1 / 50)[spectrum.argmax()] == pytest.approx(3.0, abs=0.34)


def test_relative_amplitude_has_mean_one_per_subcarrier(session_dir):
    w = load_windows(session_dir)
    assert np.allclose(w.X.mean(axis=2), 1.0, atol=1e-4)
    raw = load_windows(session_dir, WindowConfig(relative=False))
    assert raw.X.mean() > 10  # raw amplitude keeps the level


def test_failed_gap_and_warm_up_trials_are_left_out_with_a_reason(tmp_path):
    folder = make_synthetic_session(tmp_path, counts=COUNTS, failed={2: "wrong_gesture"},
                                    drop_in_trials=[4], restart_in_trials=[6])
    w = load_windows(folder)
    assert list(w.trial_id) == [1, 3, 5, 7, 8]
    assert {s["trial_id"]: s["reason"] for s in w.skipped} == {2: "failed_trial", 4: "missing_ids",
                                                                6: "warm_up"}


def test_scattered_loss_is_interpolated(tmp_path):
    folder = make_synthetic_session(tmp_path, counts=COUNTS, drop_ids=range(0, 100_000, 10))  # 10 %
    w = load_windows(folder)
    assert len(w) == 8 and np.isfinite(w.X).all()


def test_sliding_windows_inside_the_cue_window(session_dir):
    w = load_windows(session_dir, WindowConfig(length_s=1.0, step_s=0.5))
    assert w.X.shape == (8 * 5, 1, 50, 52)  # 0-1, 0.5-1.5, ..., 2-3 s
    assert list(w.trial_id[:5]) == [1] * 5


def test_normalization_uses_only_training_sessions(tmp_path):
    a = make_synthetic_session(tmp_path, counts=COUNTS, seed=1)
    b = make_synthetic_session(tmp_path, counts=COUNTS, seed=2,
                               start_utc=datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc))
    w = load_windows([a, b])
    train_id = load_session(a).session_id
    norm = Normalizer.fit(w, [train_id])
    assert norm.training_sessions == (train_id,)
    train = norm.transform(w.of_sessions([train_id]))
    assert np.allclose(train.X.mean(axis=(0, 2)), 0, atol=1e-4)
    assert np.allclose(train.X.std(axis=(0, 2)), 1, atol=1e-3)
    other = Normalizer.fit(w, [load_session(b).session_id])
    assert not np.allclose(norm.std, other.std)  # the other session would give other statistics
    with pytest.raises(ValueError):
        Normalizer.fit(w, [])
    with pytest.raises(ValueError):
        Normalizer.fit(w, ["S20990101-000000"])


def test_normalizer_round_trips_through_json(tmp_path, session_dir):
    w = load_windows(session_dir)
    norm = Normalizer.fit(w, set(w.session_id))
    path = tmp_path / "norm.json"
    norm.save(path)
    again = Normalizer.load(path)
    assert np.array_equal(again.transform(w).X, norm.transform(w).X)
    assert json.loads(path.read_text())["training_sessions"] == list(norm.training_sessions)


def test_per_packet_gain_removes_a_level_shared_by_all_subcarriers(tmp_path):
    folder = make_synthetic_session(tmp_path, counts=COUNTS, gain_jitter=0.09)
    plain = load_windows(folder)
    flat = load_windows(folder, WindowConfig(per_packet_gain=True))
    assert flat.config.per_packet_gain and not plain.config.per_packet_gain
    still = plain.class_label == "no_gesture"
    assert flat.X[still].std(axis=2).mean() < 0.5 * plain.X[still].std(axis=2).mean()
    motion = flat.X.std(axis=2).mean(axis=(1, 2))  # the gesture is still there
    assert motion[still].max() * 3 < motion[~still].min()
    assert flat.X.min() > 0  # positive amplitude for a threshold recognizer


def test_push_is_one_short_movement(session_dir):
    w = load_windows(session_dir)
    push = w.X[w.class_label == "push"][0, 0]           # (150, 52)
    moving = np.abs(push - 1).mean(axis=1) > 0.05
    assert moving[int(0.6 * 50):int(1.2 * 50)].mean() > 0.5
    assert moving[int(1.5 * 50):].mean() < 0.1         # still after the bump


def test_statistics_refuse_windows_made_with_other_settings(tmp_path, session_dir):
    norm = Normalizer.fit(load_windows(session_dir), [load_session(session_dir).session_id])
    with pytest.raises(ValueError, match="per_packet_gain True"):
        norm.transform(load_windows(session_dir, WindowConfig(per_packet_gain=True)))
    with pytest.raises(ValueError, match="n_steps 50"):
        norm.transform(load_windows(session_dir, WindowConfig(length_s=1.0, step_s=0.5)))
    path = tmp_path / "norm.json"
    norm.save(path)
    assert Normalizer.load(path).window_config == WindowConfig()


def test_statistics_fit_sliding_windows_of_the_training_length(session_dir):
    # The real-time service slides a 3 s window: same values and size as the training windows.
    norm = Normalizer.fit(load_windows(session_dir), [load_session(session_dir).session_id])
    sliding = norm.transform(load_windows(session_dir, WindowConfig(length_s=3.0, step_s=0.5)))
    assert sliding.X.shape[2] == 150 and len(sliding) == 8  # one 3 s window fits a 3 s cue


def test_windows_or_statistics_without_settings_are_refused(tmp_path, session_dir):
    w = load_windows(session_dir)
    sid = load_session(session_dir).session_id
    bare = w.select(np.ones(len(w), dtype=bool))
    bare.config = None
    with pytest.raises(ValueError, match="no WindowConfig"):
        Normalizer.fit(bare, [sid])
    norm = Normalizer.fit(w, [sid])
    with pytest.raises(ValueError, match="no WindowConfig"):
        norm.transform(bare)
    old = norm.to_dict()
    del old["window_config"]  # a file saved before the settings were stored
    with pytest.raises(ValueError, match="fit them again"):
        Normalizer.from_dict(old).transform(w)


def test_select_concat_and_transform_keep_the_settings(session_dir):
    cfg = WindowConfig(per_packet_gain=True)
    w = load_windows(session_dir, cfg)
    sid = load_session(session_dir).session_id
    assert w.config == cfg
    assert w.of_sessions([sid]).config == cfg
    assert w.select(w.class_label == "push").config == cfg
    assert Windows.concat([w, w]).config == cfg
    assert Normalizer.fit(w, [sid]).transform(w).config == cfg
    with pytest.raises(ValueError, match="settings"):
        Windows.concat([w, load_windows(session_dir)])


def test_a_cue_window_a_few_ms_long_or_short_keeps_150_steps(tmp_path, session_dir):
    # The flow stops the cue after a sleep that can wake late on Windows (review of PR #18).
    import csv
    import shutil
    copy = tmp_path / "s"
    shutil.copytree(session_dir, copy)
    path = copy / "trials.csv"
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        columns = list(rows[0])
    change_ms = {2: 11, 3: 25, 5: -20, 6: -200}  # trial id -> change of the cue end
    for r in rows:
        r["cue_end_monotonic_ns"] = str(int(r["cue_end_monotonic_ns"]) + change_ms.get(int(r["trial_id"]), 0) * 10**6)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    w = load_windows(str(copy))
    assert w.X.shape == (7, 1, 150, 52)
    assert w.skipped == [{"session_id": load_session(str(copy)).session_id, "trial_id": 6, "reason": "short_cue"}]
    original = load_windows(session_dir)
    for tid in (2, 3, 5):  # same window as before: the first 3 s after the start beep
        assert np.allclose(w.X[w.trial_id == tid], original.X[original.trial_id == tid], atol=0.05)


def test_amplitude_takes_the_used_lltf_subcarriers_in_order():
    data = [0] * 256
    data[2 * 1 + 1] = 3     # subcarrier +1, real part
    data[2 * 2] = 4         # subcarrier +2, imaginary part
    data[2 * 63 + 1] = 5    # subcarrier -1
    data[2 * 38 + 1] = 6    # subcarrier -26
    data[2 * 27 + 1] = 99   # guard slot, never used
    amp = amplitude(data)
    assert len(amp) == 52 and 99 not in amp
    assert amp[SUBCARRIERS.index(1)] == 3 and amp[SUBCARRIERS.index(2)] == 4
    assert amp[SUBCARRIERS.index(-1)] == 5 and amp[SUBCARRIERS.index(-26)] == 6
    assert amplitude(data, first_word=1)[SUBCARRIERS.index(1)] == 4  # invalid +1 takes +2


def test_a_session_without_stream_files_is_refused(tmp_path, session_dir):
    import shutil
    copy = tmp_path / "s"
    shutil.copytree(session_dir, copy)
    os.remove(copy / "receivers" / "rx1.ndjson")
    with pytest.raises(FileNotFoundError, match="rx1"):
        make_windows(load_session(str(copy)))


def test_cli_summarizes_and_refuses_output_in_the_repository(session_dir, tmp_path, capsys):
    assert main([session_dir, "--out", str(tmp_path / "w.npz")]) == 0
    assert "8 windows" in capsys.readouterr().out
    assert np.load(tmp_path / "w.npz", allow_pickle=False)["X"].shape == (8, 1, 150, 52)
    with pytest.raises(SystemExit):
        main([session_dir, "--out", os.path.join(os.path.dirname(__file__), "w.npz")])


def test_cli_per_packet_gain_and_saved_settings(session_dir, tmp_path, capsys):
    assert main([session_dir, "--per-packet-gain", "--out", str(tmp_path / "w.npz")]) == 0
    assert "per-packet gain on" in capsys.readouterr().out
    saved = np.load(tmp_path / "w.npz", allow_pickle=False)
    assert WindowConfig(**json.loads(str(saved["window_config"]))) == WindowConfig(per_packet_gain=True)


def test_a_continuous_recording_gives_no_windows_and_does_not_stop_the_dataset(tmp_path):
    import shutil
    real = make_synthetic_session(tmp_path, counts=COUNTS)
    continuous = os.path.join(tmp_path, "sessions", "2026-12-02_S20261202-090000")
    shutil.copytree(real, continuous)
    os.remove(os.path.join(continuous, "trials.csv"))
    meta = json.loads(open(os.path.join(continuous, "session.json"), encoding="utf-8").read())
    meta.update(session_id="S20261202-090000", session_type="continuous_no_gesture")
    with open(os.path.join(continuous, "session.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    w = load_windows(tmp_path)
    assert w.X.shape == (8, 1, 150, 52) and set(w.session_id) == {load_session(real).session_id}


@pytest.mark.skipif(os.name != "nt", reason="drive letters exist only on Windows")
def test_output_on_another_drive_is_outside_the_repository():
    assert _inside(r"Z:\data\w.npz", r"C:\repo") is False


def test_window_at_gives_the_window_of_any_time_span(session_dir):
    """GES-102 slides window_at over the whole session; on a cue window it equals make_windows."""
    s = load_session(session_dir)
    w = make_windows(s)
    t = s.trials[0]
    a, b = int(t["cue_start_monotonic_ns"]), int(t["cue_start_monotonic_ns"]) + int(3e9)
    x, reason = window_at(s, a, b)
    assert reason is None and x.shape == (1, 150, 52)
    np.testing.assert_array_equal(x, w.X[0])
    x, reason = window_at(s, a + int(1.3e9), b + int(1.3e9))  # between two cues
    assert reason is None and x.shape == (1, 150, 52)
    first = int(s.receivers["rx1"].host_ns[0])
    assert window_at(s, first, first + int(3e9)) == (None, "warm_up")
    assert window_at(s, first - int(10e9), first - int(7e9)) == (None, "no_packets")
