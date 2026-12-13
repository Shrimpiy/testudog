"""A 2.5D elevation map on the CPU, numpy only: the stand-in for ``elevation_mapping_cupy``.

A square grid of 5 cm cells in the odometry (world) frame that follows the robot in whole
cells. Each cell keeps a height, its variance and when it was last seen. It is built to give
what the training ray-caster gives: the top surface below the base.

- Per scan, each cell takes its dominant surface: the points near the cell's median
  height (see ``integrate``), so range noise on a riser does not move the step edge.
- Points above the base origin are dropped: the training rays start at base height, so
  they never see anything higher (a table top, a doorframe).
- Points on the robot's own body are dropped (``BODY_BOX``, base frame).
- The new reading fuses with the old one by variance. A reading far outside the old
  one's spread replaces it only if it has at least half as many points behind it as the
  old value has (``support``, which fades with a 1 s half-life). A few points spilled off
  a nearby edge, or seen past an occluding corner, cannot overwrite a cell that was seen
  well, but a real change wins within a second or two.
- Variance grows over time, so cells seen long ago give way to new readings.

Cells never seen stay NaN; ``inpainted`` fills small holes (leg shadows) from neighbours,
and ``seed_ground`` fills the ground under the robot at start-up, where the L2 cannot see.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from testudog.perception.frames import Pose


@dataclass
class ElevationMapConfig:
    resolution: float = 0.05  # same as the policy's scan, so one map cell per scan cell
    size_m: float = 4.0  # square, centred on the robot
    recenter_m: float = 0.5  # move the grid once the robot is this far from its centre
    min_range_m: float = 0.05  # L2 blind zone
    max_range_m: float = 3.0  # far points add drift error, not useful cells
    range_std_m: float = 0.02  # L2 range accuracy
    range_std_per_m: float = 0.005  # plus pose error growing with distance
    process_std_per_s: float = 0.01  # odometry height drift between visits
    max_variance: float = 0.5**2
    replace_sigma: float = 3.0  # a reading this far outside the old spread may replace it
    replace_support: float = 0.5  # if it has this share of the old value's points
    support_half_life_s: float = 1.0
    above_base_m: float = 0.0  # keep points up to this far above the base origin
    # The body, base frame: x, y, z ranges. Legs below it are kept (feet stand on the ground).
    body_box: tuple = ((-0.38, 0.42), (-0.17, 0.17), (-0.20, 0.12))
    inpaint_passes: int = 3  # fills holes up to about 2 * passes cells wide


class ElevationMap:
    def __init__(self, config: ElevationMapConfig | None = None):
        self.cfg = config or ElevationMapConfig()
        self.n = round(self.cfg.size_m / self.cfg.resolution)
        self.height = np.full((self.n, self.n), np.nan)  # [ix, iy]
        self.variance = np.full((self.n, self.n), np.nan)
        self.seen = np.full((self.n, self.n), -np.inf)  # time of the last reading
        self.support = np.zeros((self.n, self.n))  # points behind the height, fading
        self.origin = np.zeros(2)  # world xy of cell [0, 0]'s lower corner
        self.time = None  # time of the newest integrated scan
        self._centred = False

    # -- geometry -------------------------------------------------------------------
    def index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cell indices of world points (..., 2) and whether they are inside the grid."""
        ij = np.floor((xy - self.origin) / self.cfg.resolution).astype(np.int64)
        inside = (ij >= 0).all(-1) & (ij < self.n).all(-1)
        return ij[..., 0], ij[..., 1], inside

    def centre(self) -> np.ndarray:
        return self.origin + 0.5 * self.n * self.cfg.resolution

    def follow(self, base_xy: np.ndarray) -> None:
        """Keep the robot near the centre, shifting by whole cells; cells that leave are lost."""
        base_xy = np.asarray(base_xy, dtype=float)[:2]
        r = self.cfg.resolution
        if not self._centred:
            self.origin = np.floor(base_xy / r) * r - 0.5 * self.n * r
            self._centred = True
            return
        if np.max(np.abs(base_xy - self.centre())) < self.cfg.recenter_m:
            return
        shift = np.round((base_xy - self.centre()) / r).astype(int)
        for layer, empty in ((self.height, np.nan), (self.variance, np.nan), (self.seen, -np.inf), (self.support, 0.0)):
            moved = np.full_like(layer, empty)
            sx, sy = shift
            src_x = slice(max(sx, 0), self.n + min(sx, 0))
            dst_x = slice(max(-sx, 0), self.n + min(-sx, 0))
            src_y = slice(max(sy, 0), self.n + min(sy, 0))
            dst_y = slice(max(-sy, 0), self.n + min(-sy, 0))
            moved[dst_x, dst_y] = layer[src_x, src_y]
            layer[...] = moved
        self.origin = self.origin + shift * r

    # -- updates --------------------------------------------------------------------
    def seed_ground(self, world_from_base: Pose, base_height: float, half_size=(0.45, 0.25)) -> None:
        """At start-up, standing: the ground under the body is ``base_height`` below the base.

        Only fills cells never seen, with a large variance, so the first real reading wins.
        """
        self.follow(world_from_base.position)
        r = self.cfg.resolution
        xs = np.arange(-half_size[0], half_size[0] + 1e-9, r / 2)
        ys = np.arange(-half_size[1], half_size[1] + 1e-9, r / 2)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        local = np.stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)), axis=-1)
        world = world_from_base.apply(local)
        ix, iy, inside = self.index(world[:, :2])
        ix, iy = ix[inside], iy[inside]
        empty = np.isnan(self.height[ix, iy])
        ground = world_from_base.position[2] - base_height
        self.height[ix[empty], iy[empty]] = ground
        self.variance[ix[empty], iy[empty]] = 0.05**2

    def integrate(self, points_world: np.ndarray, sensor_origin: np.ndarray, world_from_base: Pose, stamp: float) -> int:
        """Add one registered scan (N, 3, world frame, as Point-LIO's ``cloud_registered``).

        Returns the number of points used.
        """
        cfg = self.cfg
        self.follow(world_from_base.position)
        if self.time is not None and stamp > self.time:
            grow = (cfg.process_std_per_s**2) * (stamp - self.time)
            self.variance = np.minimum(self.variance + grow, cfg.max_variance)
            self.support *= 0.5 ** ((stamp - self.time) / cfg.support_half_life_s)
        self.time = stamp if self.time is None else max(self.time, stamp)

        pts = np.asarray(points_world, dtype=float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        rng = np.linalg.norm(pts - sensor_origin, axis=1)
        keep = (rng > cfg.min_range_m) & (rng < cfg.max_range_m)
        local = world_from_base.inverse().apply(pts)
        (x0, x1), (y0, y1), (z0, z1) = cfg.body_box
        on_body = (
            (local[:, 0] > x0) & (local[:, 0] < x1)
            & (local[:, 1] > y0) & (local[:, 1] < y1)
            & (local[:, 2] > z0) & (local[:, 2] < z1)
        )  # fmt: skip
        above = pts[:, 2] > world_from_base.position[2] + cfg.above_base_m
        keep &= ~on_body & ~above
        pts, rng = pts[keep], rng[keep]

        ix, iy, inside = self.index(pts[:, :2])
        pts, rng, ix, iy = pts[inside], rng[inside], ix[inside], iy[inside]
        if len(pts) == 0:
            return 0

        # The dominant surface per cell in this scan: the densest band of heights, two range
        # sigmas wide, and the mean of the points within two sigmas of its middle. Not the
        # highest point, nor the median: range noise on a riser spills points spread over
        # the riser's whole height into the cell in front of it, and those can outnumber
        # the ground seen there, which would move every step edge 5 cm early. A surface
        # bunches its points; a riser spreads them.
        flat = ix * self.n + iy
        order = np.lexsort((pts[:, 2], flat))  # by cell, then height
        flat, z, rng = flat[order], pts[order, 2], rng[order]
        starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
        sizes = np.diff(np.r_[starts, len(flat)])
        cells = flat[starts]
        group = np.repeat(np.arange(len(cells)), sizes)
        band = 2 * cfg.range_std_m
        key = group * 1e3 + (z - z.min())  # sorted; cells far apart in key
        in_band = np.searchsorted(key, key + band, side="right") - np.arange(len(key))
        # Per cell, the point starting the fullest band (the highest such band on ties).
        best = np.lexsort((z, in_band, group))
        last = np.r_[group[best][1:] != group[best][:-1], True]
        centre = z[best[last]] + 0.5 * band
        near = np.abs(z - centre[group]) <= band
        count = np.bincount(group, weights=near, minlength=len(cells))
        z_new = np.bincount(group, weights=np.where(near, z, 0.0), minlength=len(cells)) / count
        r_new = np.bincount(group, weights=np.where(near, rng, 0.0), minlength=len(cells)) / count
        var_new = (cfg.range_std_m**2 + (cfg.range_std_per_m * r_new) ** 2) / count
        cx, cy = np.divmod(cells, self.n)

        h_old, v_old = self.height[cx, cy], self.variance[cx, cy]
        fresh = np.isnan(h_old)
        s_old = self.support[cx, cy]
        jump = np.abs(z_new - h_old) > cfg.replace_sigma * np.sqrt(v_old + var_new)
        replace = fresh | (jump & (count >= cfg.replace_support * s_old))
        ignore = jump & ~replace
        gain = np.where(replace, 1.0, np.where(ignore, 0.0, v_old / (v_old + var_new)))
        h = np.where(replace, z_new, h_old + gain * (z_new - h_old))
        v = np.where(replace, var_new, np.where(ignore, v_old, (1 - gain) * v_old))
        self.support[cx, cy] = np.where(replace, count, np.where(ignore, s_old, s_old + count))
        cx, cy, h, v = cx[~ignore], cy[~ignore], h[~ignore], v[~ignore]
        self.height[cx, cy] = h
        self.variance[cx, cy] = v
        self.seen[cx, cy] = stamp
        return len(pts)

    def inpainted(self) -> np.ndarray:
        """Heights with small holes filled by the mean of their known neighbours."""
        h = self.height.copy()
        for _ in range(self.cfg.inpaint_passes):
            holes = np.isnan(h)
            if not holes.any():
                break
            padded = np.pad(h, 1, constant_values=np.nan)
            stack = np.stack([padded[1 + dx : 1 + dx + self.n, 1 + dy : 1 + dy + self.n]
                              for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy])  # fmt: skip
            known = np.isfinite(stack)
            count = known.sum(0)
            total = np.where(known, stack, 0.0).sum(0)
            fill = holes & (count >= 3)
            h[fill] = total[fill] / count[fill]
        return h
