"""Rasterize a LiDAR point cloud into a top and a side view (pure NumPy).

Used by the Isaac Sim L1 panel and its headless snapshots. Points are drawn in
the robot base frame (+X forward, +Y left, +Z up) and coloured by height, the
way the Unitree point-cloud viewer colours L1 output.
"""

import numpy as np

BACKGROUND = np.array([18, 20, 26], dtype=np.uint8)
GRID = np.array([48, 52, 62], dtype=np.uint8)
ROBOT = np.array([255, 255, 255], dtype=np.uint8)

# Perceptually ordered turbo-like ramp (low = blue, high = red).
_RAMP = np.array(
    [
        [48, 18, 59],
        [70, 107, 227],
        [40, 187, 236],
        [49, 242, 153],
        [162, 252, 60],
        [237, 208, 58],
        [251, 128, 34],
        [208, 47, 5],
    ],
    dtype=float,
)


def height_colors(z: np.ndarray, z_min: float, z_max: float) -> np.ndarray:
    """RGB uint8 colours for heights, clipped to [z_min, z_max]."""
    z = np.nan_to_num(np.asarray(z, dtype=float), nan=z_min)
    t = np.clip((z - z_min) / max(z_max - z_min, 1e-9), 0.0, 1.0)
    pos = t * (len(_RAMP) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(_RAMP) - 1)
    frac = (pos - lo)[:, None]
    return (_RAMP[lo] * (1 - frac) + _RAMP[hi] * frac).astype(np.uint8)


def _panel(u, v, colors, size, u_range, v_range, grid_step):
    """Scatter (u, v) into a size x size RGB image; +u right, +v up."""
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:] = BACKGROUND
    scale = (size - 1) / max(u_range[1] - u_range[0], v_range[1] - v_range[0])

    def to_px(a, b):
        col = np.round((a - u_range[0]) * scale).astype(int)
        row = np.round((v_range[1] - b) * scale).astype(int)
        return row, col

    for g in np.arange(np.ceil(u_range[0] / grid_step), u_range[1] / grid_step + 1):
        _, col = to_px(np.array([g * grid_step]), np.array([0.0]))
        if 0 <= col[0] < size:
            image[:, col[0]] = GRID
    for g in np.arange(np.ceil(v_range[0] / grid_step), v_range[1] / grid_step + 1):
        row, _ = to_px(np.array([0.0]), np.array([g * grid_step]))
        if 0 <= row[0] < size:
            image[row[0], :] = GRID

    row, col = to_px(u, v)
    keep = (row >= 0) & (row < size) & (col >= 0) & (col < size)
    row, col, colors = row[keep], col[keep], colors[keep]
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):  # 2 x 2 px points
        image[np.minimum(row + dr, size - 1), np.minimum(col + dc, size - 1)] = colors
    return image, to_px


def render_cloud_views(
    points_base: np.ndarray,
    *,
    size: int = 480,
    half_extent: float = 3.0,
    z_range: tuple[float, float] = (-0.35, 0.6),
    sensor_base: np.ndarray | None = None,
) -> np.ndarray:
    """Top view (X up, Y left) beside a side view (X right, Z up), as RGB.

    ``points_base`` is (N, 3) in the base frame. ``sensor_base`` marks the L1.
    """
    points = np.asarray(points_base, dtype=float).reshape(-1, 3)
    colors = height_colors(points[:, 2], *z_range)
    extent = (-half_extent, half_extent)
    # Top view: forward (+X) is up the image, left (+Y) is left.
    top, top_px = _panel(-points[:, 1], points[:, 0], colors, size, extent, extent, 0.5)
    # Side view from the robot's right: forward (+X) right, up (+Z) up.
    z_mid = 0.5 * (z_range[0] + z_range[1])
    side_v = (z_mid - half_extent, z_mid + half_extent)
    side, side_px = _panel(points[:, 0], points[:, 2], colors, size, extent, side_v, 0.5)
    if sensor_base is not None:
        for panel, to_px, (a, b) in (
            (top, top_px, (-sensor_base[1], sensor_base[0])),
            (side, side_px, (sensor_base[0], sensor_base[2])),
        ):
            r, c = to_px(np.array([a]), np.array([b]))
            panel[max(r[0] - 3, 0) : r[0] + 4, max(c[0] - 3, 0) : c[0] + 4] = ROBOT
    gap = np.empty((size, 6, 3), dtype=np.uint8)
    gap[:] = 0
    return np.concatenate((top, gap, side), axis=1)
