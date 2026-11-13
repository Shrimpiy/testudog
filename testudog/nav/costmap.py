"""Traversability cost from an elevation grid.

The grid is world-aligned: ``height[i, j]`` is the ground height (m) at
x = origin_x + i * resolution, y = origin_y + j * resolution; NaN where unknown.

What counts as blocked comes from the evaluations of the Stage 2b student
(runs/eval/*_8112667.json): it crosses 10.3 cm steps reliably and 12.8 cm ones
rarely, climbs 25 degree planar slopes and descends steep ones 53-66 % of the time,
but falls on curved hills of 22 degrees and more, so slopes stop at 18 degrees.
Anything it cannot cross is blocked, and the blocked area is grown by the robot's
turning radius so the path keeps the body clear of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostParams:
    max_step_m: float = 0.11  # crossable height change within one foot-sized window (10.3 cm steps: 100 %, 12.8 cm: 16 %)
    step_window_m: float = 0.15  # about a foot placement plus margin
    max_slope_deg: float = 18.0  # 25 let it onto 22-28 deg wave hills, where it fell 67-83 % of the time (nav_course, 2026-11-08)
    soft_slope_deg: float = 12.0  # above this slopes cost more (steep descents fail often)
    slope_window_m: float = 0.60  # spans two 28 cm stair treads, so a flight reads as its mean slope
    robot_radius_m: float = 0.28  # the L2 housing sits 0.32 m ahead of the base centre; at 0.20 m the nose hit pillars
    margin_m: float = 0.20  # extra band around obstacles that costs more, to keep paths off edges
    unknown_cost: float = 2.0  # optimistic: unknown cells are allowed but avoided if a known way exists


def _window_max_min(h: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Max and min of h over a (2k+1)^2 window, NaN-aware (NaN cells ignored)."""
    pad = np.pad(h, k, mode="edge")
    hi = np.full(h.shape, -np.inf)
    lo = np.full(h.shape, np.inf)
    n = h.shape
    for di in range(2 * k + 1):
        for dj in range(2 * k + 1):
            v = pad[di:di + n[0], dj:dj + n[1]]
            hi = np.fmax(hi, v)
            lo = np.fmin(lo, v)
    return hi, lo


def _box_mean(h: np.ndarray, k: int) -> np.ndarray:
    """Mean of h over a (2k+1)^2 window (edges padded with the edge value)."""
    pad = np.pad(h, k, mode="edge")
    c = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    w = 2 * k + 1
    n = h.shape
    total = c[w:w + n[0], w:w + n[1]] - c[0:n[0], w:w + n[1]] - c[w:w + n[0], 0:n[1]] + c[0:n[0], 0:n[1]]
    return total / (w * w)


def _dilate(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Grow a boolean mask by a disc of the given radius."""
    if radius_cells <= 0:
        return mask.copy()
    out = mask.copy()
    pad = np.pad(mask, radius_cells)
    n = mask.shape
    r = radius_cells
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj <= r * r:
                out |= pad[r + di:r + di + n[0], r + dj:r + dj + n[1]]
    return out


def traversability(height: np.ndarray, resolution: float, params: CostParams = CostParams()) -> np.ndarray:
    """Cost per cell: 1 on easy known ground, more on slopes, near obstacles and
    unknown ground, inf where blocked."""
    known = ~np.isnan(height)
    k = max(1, int(params.step_window_m / resolution + 1e-6) // 2)  # 0.15 m at 5 cm -> 3 cells
    hi, lo = _window_max_min(height, k)
    step = np.where(np.isfinite(hi) & np.isfinite(lo), hi - lo, 0.0)

    # Slope over a wider window: box-average the heights first, so a stair flight
    # reads as its mean incline rather than spiking where a window holds an extra riser.
    ks = max(1, round(params.slope_window_m / resolution / 2))
    filled = np.where(known, height, np.nanmean(height) if known.any() else 0.0)
    smooth = _box_mean(filled, ks)
    pad = np.pad(smooth, ks, mode="edge")
    n = height.shape
    gx = (pad[2 * ks:2 * ks + n[0], ks:ks + n[1]] - pad[0:n[0], ks:ks + n[1]]) / (2 * ks * resolution)
    gy = (pad[ks:ks + n[0], 2 * ks:2 * ks + n[1]] - pad[ks:ks + n[0], 0:n[1]]) / (2 * ks * resolution)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Next to a step edge the wide slope window sees the step; there the step test decides.
    too_tall = known & (step > params.max_step_m)
    too_steep = known & (slope > params.max_slope_deg) & ~_dilate(too_tall, ks)
    blocked = too_tall | too_steep
    blocked_grown = _dilate(blocked, round(params.robot_radius_m / resolution))
    near = _dilate(blocked, round((params.robot_radius_m + params.margin_m) / resolution)) & ~blocked_grown

    cost = np.ones(height.shape)
    steep = np.clip((slope - params.soft_slope_deg) / (params.max_slope_deg - params.soft_slope_deg), 0.0, 1.0)
    cost += 3.0 * steep + 2.0 * np.clip(step / params.max_step_m, 0.0, 1.0)
    cost[near] += 3.0
    cost[~known] = params.unknown_cost
    cost[blocked_grown] = np.inf
    return cost
