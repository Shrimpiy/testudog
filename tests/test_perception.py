"""The lidar height-map pipeline (testudog.perception). Numpy only: ``python -m pytest tests``."""

from __future__ import annotations

import time

import numpy as np
import pytest

from testudog.onboard import contract
from testudog.onboard.robot_io import FixedFlatMap
from testudog.perception import link
from testudog.perception.elevation_map import ElevationMap
from testudog.perception.frames import Pose, heading, imu_in_base, lidar_in_base
from testudog.perception.sampler import CELLS, cell_positions, fill_unknown, sample
from testudog.perception.synthetic import TERRAINS, L2Sim, exact_scan, walk_pose
from testudog.rl import policy_contract


def yaw_pose(x, y, z, yaw) -> Pose:
    c, s = np.cos(yaw), np.sin(yaw)
    return Pose(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([x, y, z]))


def test_cells_match_the_policy_layout():
    """x fastest from (-0.5, -0.4), as mjlab's GridPatternCfg flattens its 'xy' meshgrid."""
    nx, ny = policy_contract.height_scan_shape()
    assert CELLS.shape == (nx * ny, 2) == (493, 2)
    np.testing.assert_allclose(CELLS[0], [-0.5, -0.4])
    np.testing.assert_allclose(CELLS[1], [-0.45, -0.4])
    np.testing.assert_allclose(CELLS[nx], [-0.5, -0.35])
    np.testing.assert_allclose(CELLS[-1], [0.9, 0.4])


def test_cells_turn_with_heading_not_tilt():
    pose = yaw_pose(1.0, 2.0, 0.3, np.pi / 2)
    xy = cell_positions(pose)
    np.testing.assert_allclose(xy[-1], [1.0 - 0.4, 2.0 + 0.9], atol=1e-12)  # ahead is +y
    tilted = Pose(pose.rotation @ np.array([[1, 0, 0], [0, np.cos(0.3), -np.sin(0.3)], [0, np.sin(0.3), np.cos(0.3)]]), pose.position)
    np.testing.assert_allclose(heading(tilted.rotation), np.pi / 2)
    np.testing.assert_allclose(cell_positions(tilted), xy, atol=1e-12)


def test_lidar_mount_points_down_and_forward():
    lidar = lidar_in_base()
    np.testing.assert_allclose(lidar.position, [0.31532708, -0.00512888, -0.06918352])
    dome = lidar.rotation[:, 2]  # the L2 sees the hemisphere on its +z side
    assert dome[2] < -0.95 and dome[0] > 0.1  # down, tilted forward (10 degrees)
    assert np.linalg.norm(imu_in_base().position - lidar.position) < 0.02


def test_flat_map_reads_like_training():
    emap = ElevationMap()
    pose = yaw_pose(0.0, 0.0, 0.337, 0.3)
    emap.seed_ground(pose, 0.337)
    xy = cell_positions(pose)
    _, _, inside = emap.index(xy)
    assert inside.all()
    emap.height[:] = 0.0
    emap.variance[:] = 0.01**2
    got = sample(emap, pose)
    np.testing.assert_allclose(got.scan, 0.337 - 0.35)
    assert got.coverage == 1.0


def test_unknown_cells_hold_the_ground_behind_not_a_pit():
    nx, ny = policy_contract.height_scan_shape()
    z = np.zeros(nx * ny)
    z.reshape(ny, nx)[:, 20:] = np.nan  # the far end unseen
    z.reshape(ny, nx)[3, :] = np.nan  # one whole row unseen
    filled = fill_unknown(z).reshape(ny, nx)
    assert np.all(filled[np.arange(ny) != 3] == 0.0)
    assert np.isnan(filled[3]).all()  # nothing to hold: reads the clip, as a gap in training
    scan = contract.scan_from_heights(0.35, filled.ravel())
    assert scan.max() == policy_contract.HEIGHT_SCAN_CLIP_M


def test_map_follows_the_robot():
    emap = ElevationMap()
    emap.seed_ground(yaw_pose(0, 0, 0.337, 0), 0.337)
    ix, iy, _ = emap.index(np.array([[0.0, 0.0]]))
    assert emap.height[ix, iy] == pytest.approx(0.0)
    emap.follow(np.array([1.0, 0.0]))
    np.testing.assert_allclose(emap.centre(), [1.0, 0.0], atol=emap.cfg.resolution)
    ix, iy, inside = emap.index(np.array([[0.0, 0.0]]))
    assert inside[0] and emap.height[ix, iy] == pytest.approx(0.0)  # kept after the shift


def test_self_hits_and_points_above_the_base_are_dropped():
    emap = ElevationMap()
    pose = yaw_pose(0, 0, 0.337, 0)
    emap.seed_ground(pose, 0.337)
    before = emap.height.copy()
    points = np.array([[0.1, 0.0, 0.30], [1.0, 0.0, 0.5]])  # on the body; above the base
    assert emap.integrate(points, pose.position, pose, 0.0) == 0
    np.testing.assert_array_equal(np.isnan(before), np.isnan(emap.height))


def test_spill_cannot_overwrite_a_well_seen_cell():
    emap = ElevationMap()
    pose = yaw_pose(0, 0, 0.337, 0)
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(1.0, 1.05, 200), rng.uniform(0.0, 0.05, 200), rng.normal(0, 0.005, 200)]
    emap.integrate(ground, np.array([0.3, 0, 0.27]), pose, 0.0)
    spill = np.c_[np.full(5, 1.04), np.full(5, 0.02), np.full(5, 0.12)]
    emap.integrate(spill, np.array([0.3, 0, 0.27]), pose, 0.1)
    ix, iy, _ = emap.index(np.array([[1.02, 0.02]]))
    assert emap.height[ix, iy][0] == pytest.approx(0.0, abs=0.01)
    many = np.c_[rng.uniform(1.0, 1.05, 200), rng.uniform(0.0, 0.05, 200), np.full(200, 0.12)]
    emap.integrate(many, np.array([0.3, 0, 0.27]), pose, 0.2)  # a real change
    assert emap.height[ix, iy][0] == pytest.approx(0.12, abs=0.01)


@pytest.mark.parametrize("name", ["flat", "step"])
def test_simulated_l2_matches_the_exact_scan(name):
    terrain = TERRAINS[name]
    lidar, emap = L2Sim(terrain, seed=0), ElevationMap()
    errors = []
    for k in range(150):
        t = k / 50
        pose = walk_pose(terrain, max(t - 1.0, 0.0), wobble=t > 1.0)
        if k == 0:
            emap.seed_ground(pose, 0.337)
        if k % 5 == 0:
            points, origin = lidar.scan(pose)
            emap.integrate(points, origin, pose, t)
        if t >= 1.0:
            errors.append(sample(emap, pose).scan - exact_scan(terrain, pose))
    err = np.abs(np.concatenate(errors))
    assert np.median(err) < 0.01
    assert (err <= 0.04).mean() > 0.97


def test_link_carries_scan_and_age():
    now = [100.0]
    try:
        source = link.UdpMapSource(port=0, clock=lambda: now[0])
    except OSError:
        pytest.skip("no localhost sockets here")
    port = source.sock.getsockname()[1]
    first = source.latest()
    assert first.age == np.inf  # nothing yet: the controller's map-age fault fires
    np.testing.assert_allclose(first.scan, FixedFlatMap().latest().scan)
    sender = link.UdpMapSender(port=port)
    scan = np.linspace(-1, 1, link.NUM_CELLS)
    sender.send(scan * 0, stamp=99.0)
    sender.send(scan, stamp=99.9, coverage=0.8)
    for _ in range(100):
        frame = source.latest()
        if source.seq == 2:
            break
        time.sleep(0.001)
    assert source.seq == 2 and source.coverage == pytest.approx(0.8)
    np.testing.assert_allclose(frame.scan, scan, atol=1e-6)
    assert frame.age == pytest.approx(0.1)
    sender.close()
    source.close()


def test_link_rejects_wrong_sizes():
    with pytest.raises(ValueError):
        link.pack(0, 0.0, 1.0, np.zeros(10))
    assert link.unpack(b"junk") is None
