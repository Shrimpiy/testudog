"""Walking distance to the goal around walls, pillars and pits, for the navigator's progress reward.

Straight-line progress punishes every detour: to get round a wall the robot has to walk sideways or
away from the goal first, and pays for each of those steps. Progress along the shortest walkable path
pays for walking toward the end of the wall instead, because that end is on the way.

1. Once, at start-up: cast a vertical ray every 0.1 m over the whole terrain to get its height map,
   and mark as blocked every place where the ground jumps more than STEP_M within 0.1 m (a wall or
   pillar edge, the rim of a pit). Slopes, hills, stairs and rough ground stay walkable.
2. On each new goal: a distance field over a 16 x 16 m patch around the goal (0.2 m cells), by
   repeatedly letting each cell take min(its own value, a neighbour's value + the step between them),
   until nothing changes. Blocked cells cost BLOCKED_COST times as much to cross as free ones:
   so much that no path goes through one, yet finite, so a robot touching a wall still has a
   distance. Cells within MARGIN_M of a blocked one cost MARGIN_COST, so the best path keeps the
   whole body clear instead of grazing corners (the first path-reward navigator, model_1499 of
   2026-11-15, followed a path 0.2 m from walls and clipped them with its legs).
3. Each walker step: the field at the robot's position, interpolated between the four nearest cells.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

HEIGHT_RESOLUTION_M = 0.1
FIELD_RESOLUTION_M = 0.2
STEP_M = 0.15  # a taller jump within 0.1 m blocks: the stairs (at most 0.12 m) and 25 deg slopes do not
BLOCKED_COST = 50.0  # a 0.4 m wall costs 20 m to cross: longer than any detour on the patch
MARGIN_M = 0.4  # body centre to obstacle: the hips and feet stick out about 0.3 m
MARGIN_COST = 4.0  # discouraged, not forbidden: a narrow gap between pillars still has a path
PATCH_CELLS = 81  # 16 m at 0.2 m, centred on the goal cell
BORDER_M = 3.0  # flat border mapped around the generated tiles


def terrain_heights(model: mujoco.MjModel, data: mujoco.MjData, generator) -> tuple[np.ndarray, np.ndarray]:
    """Ground height every HEIGHT_RESOLUTION_M over the tiles plus BORDER_M, and the world (x, y) of
    cell [0, 0]. ``data`` must have the robot out of the way."""
    half_x = generator.num_rows * generator.size[0] / 2 + BORDER_M
    half_y = generator.num_cols * generator.size[1] / 2 + BORDER_M
    xs = np.arange(-half_x, half_x, HEIGHT_RESOLUTION_M) + HEIGHT_RESOLUTION_M / 2
    ys = np.arange(-half_y, half_y, HEIGHT_RESOLUTION_M) + HEIGHT_RESOLUTION_M / 2
    heights = np.zeros((len(xs), len(ys)), dtype=np.float32)
    geom_id = np.full(1, -1, dtype=np.int32)
    down = np.array([0.0, 0.0, -1.0])
    start = np.array([0.0, 0.0, 10.0])
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            start[0], start[1] = x, y
            distance = mujoco.mj_ray(model, data, start, down, None, 1, -1, geom_id)
            heights[i, j] = 10.0 - distance if geom_id[0] >= 0 else -1.0  # no ground: a hole
    return heights, np.array([xs[0], ys[0]]) - HEIGHT_RESOLUTION_M / 2


def cost_grid(heights: np.ndarray) -> torch.Tensor:
    """Cost of crossing each FIELD_RESOLUTION_M cell: BLOCKED_COST where any of its height cells sits
    at a jump taller than STEP_M, MARGIN_COST within MARGIN_M of such a cell, 1 elsewhere."""
    h = torch.from_numpy(heights)[None, None]
    jump = F.max_pool2d(h, 3, 1, 1) + F.max_pool2d(-h, 3, 1, 1)  # max - min over 3 x 3 cells
    blocked = (jump > STEP_M).float()
    factor = round(FIELD_RESOLUTION_M / HEIGHT_RESOLUTION_M)
    blocked = F.max_pool2d(blocked, factor, factor, ceil_mode=True)
    reach = round(MARGIN_M / FIELD_RESOLUTION_M)
    near = F.max_pool2d(blocked, 2 * reach + 1, 1, reach)  # a square: up to 0.57 m on the diagonals
    cost = torch.where(near > 0, MARGIN_COST, 1.0)
    return torch.where(blocked > 0, BLOCKED_COST, cost)[0, 0]


class PathField:
    """Per-robot distance field to its goal, on a patch of the shared cost grid."""

    def __init__(self, cost: torch.Tensor, corner_xy: np.ndarray, num_envs: int, device: torch.device):
        self.device = device
        self.cost = cost.to(device)
        self.corner = torch.as_tensor(corner_xy, dtype=torch.float32, device=device)
        self.field = torch.zeros(num_envs, PATCH_CELLS, PATCH_CELLS, device=device)
        self.patch_corner = torch.zeros(num_envs, 2, device=device)  # world (x, y) of patch cell [0, 0]'s centre
        half = PATCH_CELLS // 2
        self.offsets = torch.arange(-half, half + 1, device=device)
        self.neighbours = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]

    def set_goals(self, ids: torch.Tensor, goals: torch.Tensor) -> None:
        if len(ids) == 0:
            return
        k, n, half = len(ids), PATCH_CELLS, PATCH_CELLS // 2
        centre = torch.floor((goals - self.corner) / FIELD_RESOLUTION_M).long()  # goal's cell in the grid
        rows = centre[:, 0:1] + self.offsets  # [k, n]
        cols = centre[:, 1:2] + self.offsets
        inside = ((rows >= 0) & (rows < self.cost.shape[0]))[:, :, None] & ((cols >= 0) & (cols < self.cost.shape[1]))[:, None, :]
        cost = self.cost[rows.clamp(0, self.cost.shape[0] - 1)[:, :, None], cols.clamp(0, self.cost.shape[1] - 1)[:, None, :]]
        cost = torch.where(inside, cost, torch.ones_like(cost))  # off the map: flat border

        # Step cost to each neighbour: its length times the mean cost of the two cells.
        padded_cost = F.pad(cost, (1, 1, 1, 1), value=1.0)
        steps = []
        for di, dj in self.neighbours:
            other = padded_cost[:, 1 + di:1 + di + n, 1 + dj:1 + dj + n]
            steps.append(FIELD_RESOLUTION_M * math.hypot(di, dj) * (cost + other) / 2)

        field = torch.full((k, n, n), float("inf"), device=self.device)
        field[:, half, half] = 0.0
        for sweep in range(6 * n):
            padded = F.pad(field, (1, 1, 1, 1), value=float("inf"))
            new = field
            for (di, dj), step in zip(self.neighbours, steps):
                new = torch.minimum(new, padded[:, 1 + di:1 + di + n, 1 + dj:1 + dj + n] + step)
            if sweep % 8 == 7 and torch.equal(new, field):
                break
            field = new
        self.field[ids] = field
        self.patch_corner[ids] = self.corner + (centre - half).float() * FIELD_RESOLUTION_M + FIELD_RESOLUTION_M / 2

    def distance(self, xy: torch.Tensor) -> torch.Tensor:
        """Path distance of each robot to its goal, bilinear between cell centres. Off the patch
        it is the patch edge's value, so leaving the patch earns no progress."""
        n = PATCH_CELLS
        uv = ((xy - self.patch_corner) / FIELD_RESOLUTION_M).clamp(0.0, n - 1.0)
        i0 = uv.floor().long().clamp(max=n - 2)
        f = uv - i0
        rows = torch.arange(len(xy), device=self.device)
        a = self.field[rows, i0[:, 0], i0[:, 1]]
        b = self.field[rows, i0[:, 0] + 1, i0[:, 1]]
        c = self.field[rows, i0[:, 0], i0[:, 1] + 1]
        d = self.field[rows, i0[:, 0] + 1, i0[:, 1] + 1]
        fx, fy = f[:, 0], f[:, 1]
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
