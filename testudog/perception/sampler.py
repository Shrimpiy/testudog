"""The 29 x 17 scan the policy reads, sampled from the elevation map.

Matches the training ray-caster (``env_cfg_rough.terrain_scan``, ``mdp.height_scan``): a
grid fixed to the base in x, y and yaw, level in roll and pitch, one point per cell, x
fastest from cell (x, y) = (-0.5, -0.4), each cell ``base_z - terrain_z - 0.35`` clipped to
+-1. Each cell reads the map cell its point falls in (nearest, not interpolated: a ray-cast
at a step edge reads one side, never the average).

Cells the map has never seen are not gaps: the belly-mounted L2 cannot see tread tops above
its own height on stairs, and those would read as a pit at the clip. Each one takes the
nearest known cell behind it in its row (the ground continues), as training's missing
cells keep a stale value. Only a row with nothing known reads the clip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from testudog.onboard import contract
from testudog.perception.elevation_map import ElevationMap
from testudog.perception.frames import Pose, heading
from testudog.rl import policy_contract


def cell_offsets() -> np.ndarray:
    """(493, 2) cell positions in the yaw-aligned base frame, in the policy's order."""
    nx, ny = policy_contract.height_scan_shape()
    xs = np.linspace(*policy_contract.HEIGHT_SCAN_X_RANGE_M, nx)
    ys = np.linspace(*policy_contract.HEIGHT_SCAN_Y_RANGE_M, ny)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")  # [ny, nx]: x fastest when flattened
    return np.stack((gx.ravel(), gy.ravel()), axis=-1)


CELLS = cell_offsets()


def cell_positions(world_from_base: Pose) -> np.ndarray:
    """(493, 2) world xy of the scan cells."""
    yaw = heading(world_from_base.rotation)
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, -s], [s, c]])
    return CELLS @ turn.T + world_from_base.position[:2]


def fill_unknown(terrain_z: np.ndarray) -> np.ndarray:
    """NaN cells take the nearest known cell behind them (lower x) in their row, else ahead."""
    nx, ny = policy_contract.height_scan_shape()
    rows = terrain_z.reshape(ny, nx).copy()
    for row in rows:
        known = np.flatnonzero(np.isfinite(row))
        if len(known) == 0 or len(known) == nx:
            continue
        idx = np.arange(nx)
        behind = np.searchsorted(known, idx, side="right") - 1  # last known at or before
        src = np.where(behind >= 0, known[np.maximum(behind, 0)], known[0])
        row[:] = row[src]
    return rows.ravel()


@dataclass
class Sample:
    scan: np.ndarray  # 493 values, what the policy reads
    terrain_z: np.ndarray  # 493 ground heights, NaN where the map has nothing
    coverage: float  # share of cells the map had a height for, before filling


def sample(elevation: ElevationMap, world_from_base: Pose, heights: np.ndarray | None = None) -> Sample:
    """``heights``: the map layer to read, ``elevation.inpainted()`` if not given."""
    if heights is None:
        heights = elevation.inpainted()
    ix, iy, inside = elevation.index(cell_positions(world_from_base))
    terrain_z = np.full(len(CELLS), np.nan)
    terrain_z[inside] = heights[ix[inside], iy[inside]]
    coverage = float(np.isfinite(terrain_z).mean())
    scan = contract.scan_from_heights(world_from_base.position[2], fill_unknown(terrain_z))
    return Sample(scan, terrain_z, coverage)
