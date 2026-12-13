"""Poses and the L2 mount: where the base is, given the pose Point-LIO reports.

Quaternions are (w, x, y, z), as in MuJoCo. A pose is (R, p): world_from_frame.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_XML = Path(__file__).resolve().parents[1] / "robot_mjlab.xml"

# unilidar_sdk2 README, "coordinate system definition": the IMU axes are parallel to the
# lidar axes, its origin at this offset in the lidar frame. Same numbers as the L1
# (lidar_assembly.json "imu_pos").
L2_IMU_IN_LIDAR = np.array([-0.007698, -0.014655, 0.00667])


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def heading(rotation: np.ndarray) -> float:
    """Yaw of the body's x axis in the world: mjlab's ``heading_w`` and the scan's yaw alignment."""
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


@dataclass(frozen=True)
class Pose:
    rotation: np.ndarray  # world_from_frame, 3 x 3
    position: np.ndarray  # frame origin in the world

    def compose(self, other: Pose) -> Pose:
        return Pose(self.rotation @ other.rotation, self.rotation @ other.position + self.position)

    def inverse(self) -> Pose:
        rt = self.rotation.T
        return Pose(rt, -rt @ self.position)

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Points (N, 3) in this frame -> world."""
        return points @ self.rotation.T + self.position

    @staticmethod
    def identity() -> Pose:
        return Pose(np.eye(3), np.zeros(3))


def lidar_in_base(model_xml: Path = MODEL_XML) -> Pose:
    """base_from_lidar, read from the ``lidar`` body of the training model (a child of the base).

    The body's frame is the unilidar SDK frame (lidar_assembly.json ``frame_reference``).
    That was checked for the L1; confirm the L2 cloud uses the same axes before Phase 4.
    """
    for body in ET.parse(model_xml).iter("body"):
        if body.get("name") == "lidar":
            pos = np.array([float(v) for v in body.get("pos").split()])
            quat = np.array([float(v) for v in body.get("quat").split()])
            return Pose(quat_to_matrix(quat), pos)
    raise ValueError(f"no lidar body in {model_xml}")


def imu_in_base(model_xml: Path = MODEL_XML) -> Pose:
    """base_from_imu for the L2's own IMU, the frame Point-LIO's odometry reports."""
    lidar = lidar_in_base(model_xml)
    return lidar.compose(Pose(np.eye(3), L2_IMU_IN_LIDAR))


def base_from_odometry(world_from_imu: Pose, base_from_imu: Pose) -> Pose:
    """world_from_base, from Point-LIO's world_from_imu."""
    return world_from_imu.compose(base_from_imu.inverse())
