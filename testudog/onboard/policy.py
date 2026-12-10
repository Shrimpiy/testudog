"""The exported network and clip, in plain numpy: 565 -> 512 -> 256 -> 128 -> 12, ELU."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from testudog.control_law import JOINT_ORDER
from testudog.onboard import contract

DATA = Path(__file__).resolve().parents[2] / "data" / "onboard"
DEFAULT_BUNDLE = DATA / "dog_ready_11997.npz"
DEFAULT_TRACE = DATA / "golden_trace.npz"  # the reference for check_phase0


class PolicyBundle:
    """Written by ``export_bundle``. The clip tables are in model joint order."""

    def __init__(self, path: str | Path = DEFAULT_BUNDLE):
        with np.load(path) as data:
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(4)]
            self.mean, self.std = data["obs_mean"], data["obs_std"]
            self.clip_q, self.clip_qd = data["clip_q"], data["clip_qd"]
            self.clip_base_quat = data["clip_base_quat"]
            self.joint_lower, self.joint_upper = data["joint_lower"], data["joint_upper"]
        order = [JOINT_ORDER.index(name) for name in contract.MODEL_JOINT_ORDER]
        from_home = np.linalg.norm(self.clip_q - contract.HOME[order], axis=1)
        # A policy taught to stand has the home pose as an extra last frame, outside the loop.
        self.stand_frame = len(self.clip_q) - 1 if from_home[-1] < 1e-5 else None
        self.num_frames = self.stand_frame or len(self.clip_q)
        # Walking starts from standing, at the clip frame nearest the home pose.
        self.start_frame = int(from_home[: self.num_frames].argmin())

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = (obs - self.mean) / self.std
        for w, b in self.layers[:-1]:
            x = x @ w.T + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        w, b = self.layers[-1]
        return x @ w.T + b
