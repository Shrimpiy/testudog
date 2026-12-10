"""Turns a path into the locomotion policy's velocity command (pure pursuit).

Commands stay inside what the policy was trained on: forward 0.3-1.0 m/s for
forward-only commands (slower ones are rare in training, and the policy climbs on
momentum), yaw rate +-0.8 rad/s. Big heading errors are fixed by turning in place.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FollowParams:
    cruise_speed: float = 0.5  # m/s, the speed the evaluations use
    min_speed: float = 0.3
    max_yaw_rate: float = 0.8  # rad/s, the training range
    yaw_gain: float = 1.5  # rad/s per rad of heading error
    turn_in_place_rad: float = math.radians(50.0)
    lookahead_m: float = 0.35  # shorter cuts corners less; at 0.5 m the path clipped pillars
    goal_tolerance_m: float = 0.3


def lookahead_point(path_xy: np.ndarray, pos: np.ndarray, lookahead: float) -> np.ndarray:
    """The point lookahead metres along the path past the point closest to pos."""
    if len(path_xy) == 1:
        return path_xy[0]
    seg = path_xy[1:] - path_xy[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    rel = pos - path_xy[:-1]
    t = np.clip(np.einsum("ij,ij->i", rel, seg) / np.maximum(seg_len ** 2, 1e-9), 0.0, 1.0)
    closest = path_xy[:-1] + t[:, None] * seg
    k = int(np.argmin(np.linalg.norm(closest - pos, axis=1)))
    remaining = lookahead
    point, s = closest[k], k
    while s < len(seg):
        to_end = np.linalg.norm(path_xy[s + 1] - point)
        if to_end >= remaining:
            return point + (path_xy[s + 1] - point) * (remaining / max(to_end, 1e-9))
        remaining -= to_end
        point = path_xy[s + 1]
        s += 1
    return path_xy[-1]


def follow(path_xy: np.ndarray, pos: np.ndarray, yaw: float, p: FollowParams = FollowParams()) -> tuple[float, float, bool]:
    """(forward m/s, yaw rate rad/s, reached goal) for a robot at pos with heading yaw."""
    goal = path_xy[-1]
    dist = float(np.linalg.norm(goal - pos))
    if dist < p.goal_tolerance_m:
        return 0.0, 0.0, True
    target = lookahead_point(path_xy, pos, p.lookahead_m)
    err = math.atan2(target[1] - pos[1], target[0] - pos[0]) - yaw
    err = (err + math.pi) % (2 * math.pi) - math.pi
    rate = float(np.clip(p.yaw_gain * err, -p.max_yaw_rate, p.max_yaw_rate))
    if abs(err) > p.turn_in_place_rad:
        return 0.0, rate, False
    speed = p.cruise_speed * math.cos(err)
    return max(p.min_speed, speed), rate, False
