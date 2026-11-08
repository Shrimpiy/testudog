"""Smooth hills that meet the ground at the tile edge, for walking up and down long slopes.

mjlab's wave and Perlin terrains leave a cliff of up to half a metre where the surface meets the
tile's flat border. Here the height is

    h(x, y) = sign * A * sin^2(n pi x / L) * sin^2(n pi y / L)

over the inner L x L square, zero on its edge. n = 1 is one hill per tile, n = 2 four smaller ones;
the sign is random, so half the tiles are valleys. The steepest slope is A n pi / L, so A is set
from the slope the difficulty asks for.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.heightfield_terrains import _compute_flat_patches, color_by_height
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class HfHillsTerrainCfg(SubTerrainCfg):
    slope_range: tuple[float, float]
    """Steepest slope (rise over run) at difficulty 0 and 1."""
    num_hills: int = 1
    """Hills along each side of the tile."""
    horizontal_scale: float = 0.1
    vertical_scale: float = 0.005
    border_width: float = 0.25

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        slope = self.slope_range[0] + difficulty * (self.slope_range[1] - self.slope_range[0])
        inner = self.size[0] - 2 * self.border_width
        amplitude = slope * inner / (self.num_hills * math.pi) * rng.choice((-1.0, 1.0))

        cells = int(round(self.size[0] / self.horizontal_scale)) + 1
        coord = np.linspace(0.0, self.size[0], cells) - self.border_width
        inside = (coord >= 0) & (coord <= inner)
        wave = np.where(inside, np.sin(self.num_hills * math.pi * np.clip(coord, 0, inner) / inner) ** 2, 0.0)
        heights = amplitude * np.outer(wave, wave)

        low, high = float(heights.min()), float(heights.max())
        span = max(high - low, self.vertical_scale)
        normalized = (heights - low) / span
        noise = np.rint(heights / self.vertical_scale).astype(np.int16)  # for colouring and flat patches
        unique_id = uuid.uuid4().hex
        field = spec.add_hfield(
            name=f"hfield_{unique_id}",
            size=[self.size[0] / 2, self.size[1] / 2, span, max(0.25 * span, 0.05)],
            nrow=cells,
            ncol=cells,
            userdata=normalized.flatten().astype(np.float32).tolist(),
        )
        material = color_by_height(spec, noise, unique_id, heights)
        geom = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=field.name,
            pos=[self.size[0] / 2, self.size[1] / 2, low],
            material=material,
        )
        centre = heights[cells // 2, cells // 2]
        origin = np.array([self.size[0] / 2, self.size[1] / 2, centre])
        patches = _compute_flat_patches(
            noise, self.vertical_scale, self.horizontal_scale, 0.0, self.flat_patch_sampling, rng
        )
        return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)], flat_patches=patches)
