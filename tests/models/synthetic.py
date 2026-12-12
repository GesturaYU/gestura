"""Synthetic CSI amplitude windows for the recognizer tests.

Each window is (time, subcarrier) amplitude: a positive per-subcarrier level, a shared
motion signal spread over the subcarriers with random weights, and white noise. The
shapes follow the classes of the recording procedure: no motion, one short push, a
slow wave of about 1 Hz and a fast wave of about 3 Hz.
"""
import numpy as np

RATE_HZ = 50.0
WINDOW_S = 3.0


def motion_signal(label, rng, rate_hz=RATE_HZ, window_s=WINDOW_S):
    t = np.arange(int(round(rate_hz * window_s))) / rate_hz
    amplitude = rng.uniform(1.5, 2.5)
    if label == "no_gesture":
        return np.zeros_like(t)
    if label == "push":
        centre = rng.uniform(0.8, window_s - 0.8)
        return amplitude * np.exp(-(((t - centre) / 0.25) ** 2))
    if label == "slow_wave":
        freq = rng.uniform(0.8, 1.2)
    elif label == "fast_wave":
        freq = rng.uniform(2.8, 3.5)
    else:
        raise ValueError(label)
    return amplitude * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))


def make_window(label, rng, n_subcarriers=108, rate_hz=RATE_HZ, window_s=WINDOW_S):
    s = motion_signal(label, rng, rate_hz, window_s)
    level = rng.uniform(8.0, 12.0, n_subcarriers)
    weights = rng.uniform(0.5, 1.5, n_subcarriers) * rng.choice([-1.0, 1.0], n_subcarriers)
    noise = rng.normal(0.0, 0.1, (s.size, n_subcarriers))
    return level + np.outer(s, weights) + noise


def make_set(labels_per_class, rng, n_subcarriers=108, rate_hz=RATE_HZ, window_s=WINDOW_S,
             counts=None):
    """`counts` maps class label to number of windows and overrides `labels_per_class`."""
    if counts is None:
        counts = {label: labels_per_class
                  for label in ("no_gesture", "push", "slow_wave", "fast_wave")}
    labels = [label for label, n in counts.items() for _ in range(n)]
    windows = np.stack([make_window(label, rng, n_subcarriers, rate_hz, window_s)
                        for label in labels])
    return windows, np.array(labels)


def split_receivers(windows, n_receivers):
    """(windows, time, R * S) -> (windows, R, time, S): receivers that see the same motion."""
    n, length, total = windows.shape
    return windows.reshape(n, length, n_receivers, total // n_receivers).transpose(0, 2, 1, 3)
