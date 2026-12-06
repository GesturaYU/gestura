"""Z-score normalization with statistics from training sessions only (GES-87, FR-23).

The mean and standard deviation are computed per receiver and subcarrier over all time steps of
the training windows. They are never computed from validation or test sessions
(docs/evaluation-splits-v1.md, Section 3: feature normalization statistics are decided on
training data only). `fit` therefore takes the training session ids explicitly and refuses to
fit on anything else. The statistics are saved as JSON, so that evaluation and the real-time
service apply the same values.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from gestura.processing.windows import Windows

MIN_STD = 1e-6


@dataclass
class Normalizer:
    receiver_ids: tuple
    subcarriers: tuple
    mean: np.ndarray            # (receivers, subcarriers)
    std: np.ndarray             # (receivers, subcarriers)
    training_sessions: tuple    # the session ids the statistics come from

    @classmethod
    def fit(cls, windows: Windows, training_sessions):
        training_sessions = tuple(sorted(set(training_sessions)))
        if not training_sessions:
            raise ValueError("fit needs the ids of the training sessions")
        train = windows.of_sessions(training_sessions)
        if len(train) == 0:
            raise ValueError("no windows from the given training sessions")
        used = tuple(sorted(set(train.session_id)))
        mean = train.X.mean(axis=(0, 2))
        std = np.maximum(train.X.std(axis=(0, 2)), MIN_STD)
        return cls(windows.receiver_ids, windows.subcarriers, mean.astype(np.float32),
                   std.astype(np.float32), used)

    def transform(self, windows: Windows) -> Windows:
        if windows.receiver_ids != self.receiver_ids or tuple(windows.subcarriers) != tuple(self.subcarriers):
            raise ValueError("the windows have other receivers or subcarriers than the statistics")
        X = (windows.X - self.mean[None, :, None, :]) / self.std[None, :, None, :]
        return Windows(X.astype(np.float32), windows.session_id, windows.trial_id,
                       windows.class_label, windows.start_ns, windows.receiver_ids,
                       windows.rate_hz, windows.subcarriers, list(windows.skipped))

    def to_dict(self):
        return {"receiver_ids": list(self.receiver_ids), "subcarriers": list(self.subcarriers),
                "mean": self.mean.tolist(), "std": self.std.tolist(),
                "training_sessions": list(self.training_sessions)}

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(d["receiver_ids"]), tuple(d["subcarriers"]),
                   np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32),
                   tuple(d["training_sessions"]))

    def save(self, path):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
