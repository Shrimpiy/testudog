"""A* on a cost grid, 8-connected, with line-of-sight shortcutting of the result."""

from __future__ import annotations

import heapq
import math

import numpy as np

_MOVES = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


def astar(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    """Cheapest path from start to goal cell; a step costs its length times the mean
    cost of the two cells. None if the goal cannot be reached. A blocked start cell
    is allowed (the robot may stand at an obstacle's grown edge); a blocked goal is not."""
    n, m = cost.shape
    if not (0 <= goal[0] < n and 0 <= goal[1] < m) or not np.isfinite(cost[goal]):
        return None
    floor = float(np.nanmin(cost[np.isfinite(cost)])) if np.isfinite(cost).any() else 1.0
    def h(c):  # admissible: straight-line length at the cheapest cell cost
        return floor * math.hypot(c[0] - goal[0], c[1] - goal[1])
    g = {start: 0.0}
    parent = {start: None}
    heap = [(h(start), start)]
    closed = set()
    while heap:
        _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1]
        closed.add(cur)
        c0 = cost[cur] if np.isfinite(cost[cur]) else 1.0
        for di, dj, length in _MOVES:
            nxt = (cur[0] + di, cur[1] + dj)
            if not (0 <= nxt[0] < n and 0 <= nxt[1] < m) or nxt in closed:
                continue
            c1 = cost[nxt]
            if not np.isfinite(c1):
                continue
            new_g = g[cur] + length * 0.5 * (c0 + c1)
            if new_g < g.get(nxt, math.inf):
                g[nxt] = new_g
                parent[nxt] = cur
                heapq.heappush(heap, (new_g + h(nxt), nxt))
    return None


def _line_ok(cost: np.ndarray, a: tuple[int, int], b: tuple[int, int], max_cost: float) -> bool:
    """True if every cell on the segment a-b is finite and no costlier than max_cost."""
    steps = max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1)
    for t in np.linspace(0.0, 1.0, 2 * steps + 1):
        c = cost[round(a[0] + t * (b[0] - a[0])), round(a[1] + t * (b[1] - a[1]))]
        if not np.isfinite(c) or c > max_cost:
            return False
    return True


def shortcut(cost: np.ndarray, path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Drop waypoints the robot can skip by going straight, without crossing cells
    costlier than the worst one on the original stretch."""
    if len(path) <= 2:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            worst = max(cost[p] if np.isfinite(cost[p]) else 1.0 for p in path[i:j + 1])
            if _line_ok(cost, path[i], path[j], worst):
                break
            j -= 1
        out.append(path[j])
        i = j
    return out
