"""What the controller exchanges with the hardware, or with ``sim_robot`` in its place."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from testudog.onboard.contract import SCAN


@dataclass
class ImuSample:
    accel: np.ndarray  # specific force at the base origin, body axes (imu_mount.py)
    gyro: np.ndarray
    dt: float


@dataclass
class Sensors:
    joint_pos: np.ndarray  # JOINT_ORDER
    joint_vel: np.ndarray
    imu: list[ImuSample]  # every sample since the last read
    age: float = 0.0  # seconds since the newest motor reply
    motor_temp: np.ndarray | None = None  # deg C, when the motors report it
    motor_error: np.ndarray | None = None  # driver fault code per joint, 0 = none, when reported


@dataclass
class MotorCommand:
    """One MIT command per joint: tau = kp (position - q) - kd qdot. JOINT_ORDER."""

    position: np.ndarray
    kp: float
    kd: float


@dataclass
class MapFrame:
    scan: np.ndarray  # 493 cells, contract.scan_from_heights
    age: float  # seconds since the newest lidar data in it


class RobotIO(Protocol):
    def read(self) -> Sensors: ...

    def write(self, command: MotorCommand) -> None: ...


class MapSource(Protocol):
    def latest(self) -> MapFrame: ...


class FixedFlatMap:
    """A level floor at walking height, for walking before the lidar pipeline exists."""

    # Mean scan reading in the recorded flat-ground trace.
    FLAT_SCAN_M = -0.013

    def latest(self) -> MapFrame:
        return MapFrame(np.full(SCAN.stop - SCAN.start, self.FLAT_SCAN_M), 0.0)
