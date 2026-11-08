"""NavController: elevation grid + goal in, velocity command out.

Replans every ``replan_period_s`` (the map changes as the lidar sees more) and
follows the current path in between. Call ``step`` at the command rate (5 Hz is
enough; the locomotion policy holds the last command).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from testudog.nav.costmap import CostParams, traversability
from testudog.nav.follower import FollowParams, follow
from testudog.nav.planner import astar, shortcut

ESCAPE_COST = 30.0  # per cell, for leaving an obstacle's margin the robot already stands in


@dataclass
class NavController:
    resolution: float
    origin: tuple[float, float]  # world x, y of cell (0, 0)
    goal: tuple[float, float]
    cost_params: CostParams = field(default_factory=CostParams)
    follow_params: FollowParams = field(default_factory=FollowParams)
    replan_period_s: float = 1.0
    path_xy: np.ndarray | None = None
    status: str = "planning"  # planning, moving, reached, no_path
    _since_plan: float = float("inf")

    def cell(self, xy) -> tuple[int, int]:
        return (int(round((xy[0] - self.origin[0]) / self.resolution)),
                int(round((xy[1] - self.origin[1]) / self.resolution)))

    def xy(self, cells) -> np.ndarray:
        c = np.asarray(cells, dtype=float)
        return c * self.resolution + np.asarray(self.origin)

    def plan(self, height: np.ndarray, pos) -> None:
        cost = traversability(height, self.resolution, self.cost_params)
        start = self.cell(pos)
        start = (min(max(start[0], 0), cost.shape[0] - 1), min(max(start[1], 0), cost.shape[1] - 1))
        # Inside an obstacle's safety margin every neighbour is blocked; let the robot
        # back out through the margin, at a high cost, rather than stop for good.
        r = round(self.cost_params.robot_radius_m / self.resolution) + 1
        i0, j0 = max(start[0] - r, 0), max(start[1] - r, 0)
        patch = cost[i0:start[0] + r + 1, j0:start[1] + r + 1]
        patch[np.isinf(patch)] = ESCAPE_COST
        path = astar(cost, start, self.cell(self.goal))
        if path is None:
            self.path_xy = None
            self.status = "no_path"
            return
        pts = self.xy(shortcut(cost, path))
        pts[-1] = self.goal
        self.path_xy = pts
        self.status = "moving"

    def step(self, height: np.ndarray, pos, yaw: float, dt: float) -> tuple[float, float]:
        """(forward m/s, yaw rate rad/s). Stops when the goal is reached or no path exists."""
        if self.status == "reached":
            return 0.0, 0.0
        self._since_plan += dt
        if self._since_plan >= self.replan_period_s or self.path_xy is None:
            self.plan(height, pos)
            self._since_plan = 0.0
        if self.path_xy is None:
            return 0.0, 0.0
        speed, rate, reached = follow(self.path_xy, np.asarray(pos, dtype=float), yaw, self.follow_params)
        if reached:
            self.status = "reached"
        return speed, rate
