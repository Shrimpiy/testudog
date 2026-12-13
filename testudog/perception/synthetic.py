"""A simulated L2 over simple terrain, to test the pipeline without the robot. Development only.

Terrain is a height function z = f(x, y). The L2 is modelled as rays spread evenly over the
hemisphere above its mounting plane (its 360 x 90 degree field of view), each hitting the
terrain with the L2's 2 cm range noise. Odometry is exact unless drift is added, so the
error that is left is the mapping's own: cell quantization, the blind zone and occlusion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from testudog.perception.frames import Pose, lidar_in_base

Terrain = Callable[[np.ndarray, np.ndarray], np.ndarray]

L2_POINTS_PER_S = 64_000
L2_RANGE_STD_M = 0.02
L2_MIN_RANGE_M = 0.05


def flat(x, y):
    return np.zeros(np.broadcast(x, y).shape)


def step(height: float = 0.10, at: float = 1.2) -> Terrain:
    """One step up, edge across x = ``at`` (Phase 4's measured step)."""
    return lambda x, y: np.where(np.asarray(x) >= at, height, 0.0) + 0.0 * np.asarray(y)


def ramp(degrees: float = 15.0, at: float = 1.2, length: float = 1.5) -> Terrain:
    slope = np.tan(np.radians(degrees))
    return lambda x, y: slope * np.clip(np.asarray(x) - at, 0.0, length) + 0.0 * np.asarray(y)


def stairs(rise: float = 0.128, tread: float = 0.25, at: float = 1.2, count: int = 6) -> Terrain:
    """Stairs up: training's hard row (12.8 cm), where the policy is weakest."""
    return lambda x, y: rise * np.clip(np.floor((np.asarray(x) - at) / tread) + 1, 0, count) + 0.0 * np.asarray(y)


TERRAINS = {"flat": flat, "step": step(), "ramp": ramp(), "stairs": stairs()}


def hemisphere(n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` unit vectors, uniform over z >= 0 (the L2's dome side, its own frame)."""
    v = rng.normal(size=(n, 3))
    v[:, 2] = np.abs(v[:, 2])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def cast(terrain: Terrain, origin: np.ndarray, dirs: np.ndarray, max_range: float = 3.0, step_m: float = 0.01) -> np.ndarray:
    """Range to the first terrain hit along each ray, NaN if none within ``max_range``.

    Marches in ``step_m`` steps, then bisects the last step, so vertical step faces are hit
    as well as tops.
    """
    t = np.arange(step_m, max_range, step_m)
    pts = origin + dirs[:, None, :] * t[None, :, None]  # [N, T, 3]
    below = pts[..., 2] <= terrain(pts[..., 0], pts[..., 1])
    hit = below.any(axis=1)
    first = np.argmax(below, axis=1)
    lo = np.where(first > 0, t[np.maximum(first - 1, 0)], 0.0)
    hi = t[first]
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        p = origin + dirs * mid[:, None]
        inside = p[:, 2] <= terrain(p[:, 0], p[:, 1])
        hi = np.where(inside, mid, hi)
        lo = np.where(inside, lo, mid)
    return np.where(hit, hi, np.nan)


@dataclass
class L2Sim:
    terrain: Terrain
    base_from_lidar: Pose = None
    rate_hz: float = 10.0  # Point-LIO publishes a registered cloud about every 0.1 s
    seed: int = 0

    def __post_init__(self):
        self.base_from_lidar = self.base_from_lidar or lidar_in_base()
        self.rng = np.random.default_rng(self.seed)

    def scan(self, world_from_base: Pose) -> tuple[np.ndarray, np.ndarray]:
        """One registered cloud (N, 3, world) and the sensor origin."""
        lidar = world_from_base.compose(self.base_from_lidar)
        n = int(L2_POINTS_PER_S / self.rate_hz)
        dirs = hemisphere(n, self.rng) @ lidar.rotation.T
        r = cast(self.terrain, lidar.position, dirs)
        r = r + self.rng.normal(scale=L2_RANGE_STD_M, size=r.shape)
        ok = np.isfinite(r) & (r > L2_MIN_RANGE_M)
        return lidar.position + dirs[ok] * r[ok, None], lidar.position


def walk_pose(terrain: Terrain, t: float, speed: float = 0.4, base_height: float = 0.337, wobble: bool = True) -> Pose:
    """The base walking along +x from x = 0, its height following the ground under it,
    with trot-like roll, pitch and yaw wobble (3, 3 and 5 degrees) when ``wobble``."""
    x = speed * t
    y = 0.02 * np.sin(2 * np.pi * 0.5 * t) if wobble else 0.0
    z = float(terrain(np.array(x), np.array(y))) + base_height
    if wobble:
        roll, pitch, yaw = np.radians([3 * np.sin(2 * np.pi * 2 * t), 3 * np.sin(2 * np.pi * 2 * t + 1), 5 * np.sin(2 * np.pi * 0.3 * t)])
    else:
        roll = pitch = yaw = 0.0
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Pose(rz @ ry @ rx, np.array([x, y, z]))


def exact_scan(terrain: Terrain, world_from_base: Pose) -> np.ndarray:
    """What training's ray-caster would give here: the reference for the pipeline."""
    from testudog.onboard import contract
    from testudog.perception.sampler import cell_positions

    xy = cell_positions(world_from_base)
    return contract.scan_from_heights(world_from_base.position[2], terrain(xy[:, 0], xy[:, 1]))
