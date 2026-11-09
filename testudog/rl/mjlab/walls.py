"""Long walls the navigator has to walk around, not step over.

Pillars are at most 1 m wide, so a short sidestep clears any of them, and a navigator trained only on
pillars never learns to pick a side and keep going. Here each tile holds 1-3 box walls, 0.5-0.7 m tall,
at a random angle, with length growing with difficulty from 1.5 m to 4.5 m (wider than a 4 m height
map at the top rows). Walls stay inside the tile and clear of its centre, where robots start.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane

WALL_COLOR = (0.75, 0.35, 0.25, 1.0)


@dataclass(kw_only=True)
class BoxWallsTerrainCfg(SubTerrainCfg):
    length_range: tuple[float, float] = (1.5, 4.5)
    """Wall length at difficulty 0 and 1, in metres."""
    num_walls_range: tuple[int, int] = (1, 3)
    """Walls per tile at difficulty 0 and 1."""
    height_range: tuple[float, float] = (0.5, 0.7)
    thickness: float = 0.3
    """Thicker than the 0.2 m spacing of the navigator's height-map rays, so no wall slips between them."""
    centre_clearance: float = 0.7
    """No wall closer than this to the tile centre."""
    edge_margin: float = 0.1

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        geoms = [TerrainGeometry(geom=make_plane(body, self.size, 0.0, center_zero=False)[0], color=(0.5, 0.5, 0.5, 1.0))]
        cx, cy = self.size[0] / 2, self.size[1] / 2
        half_tile = min(cx, cy) - self.edge_margin
        length = self.length_range[0] + difficulty * (self.length_range[1] - self.length_range[0])
        count = int(round(self.num_walls_range[0] + difficulty * (self.num_walls_range[1] - self.num_walls_range[0])))
        placed = 0
        for _ in range(50 * count):
            if placed == count:
                break
            wall_length = length * rng.uniform(0.7, 1.0)
            angle = rng.uniform(0.0, math.pi)
            distance = rng.uniform(self.centre_clearance + self.thickness / 2, half_tile - 0.3)
            bearing = rng.uniform(0.0, 2 * math.pi)
            mx, my = distance * math.cos(bearing), distance * math.sin(bearing)  # relative to the tile centre
            ux, uy = math.cos(angle), math.sin(angle)
            ends = np.array([[mx - ux * wall_length / 2, my - uy * wall_length / 2],
                             [mx + ux * wall_length / 2, my + uy * wall_length / 2]])
            # Corners stay in the tile; the closest point of the centre line stays clear of the start.
            corners = np.abs(ends) + self.thickness / 2
            if corners.max() > half_tile:
                continue
            along = float(np.clip(-(mx * ux + my * uy), -wall_length / 2, wall_length / 2))
            if math.hypot(mx + along * ux, my + along * uy) < self.centre_clearance + self.thickness / 2:
                continue
            height = rng.uniform(*self.height_range)
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[wall_length / 2, self.thickness / 2, height / 2],
                pos=[cx + mx, cy + my, height / 2],
                quat=[math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)],
            )
            geoms.append(TerrainGeometry(geom=geom, color=WALL_COLOR))
            placed += 1
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)
