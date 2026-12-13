"""Modes and safety around the policy. ``step`` runs once per policy period.

    DAMP -> STAND_UP -> STAND -> WALK -> STAND_UP (stop: slows down, then ramps back to home)
                        STAND -> STAND_DOWN -> DAMP

A fault from any mode goes to DAMP and latches until ``clear_fault``.
"""

from __future__ import annotations

import enum

import numpy as np

from testudog.control_law import HOME_POSES, JOINT_ORDER
from testudog.onboard import contract
from testudog.onboard.attitude import TiltFilter, up_in_body
from testudog.onboard.observation import ObservationBuilder
from testudog.onboard.policy import PolicyBundle
from testudog.onboard.robot_io import MapFrame, MotorCommand, Sensors

DAMP_KD = 1.0
RAMP_S = 2.0
STOP_RAMP_S = 1.0
# Ramping to home straight from 0.8 m/s left 3 of 20 robots not upright; after slowing down, none.
# The command moves at this rate both ways, so the operator cannot step it.
TWIST_RATE = 0.8  # command units per second
STOP_SETTLE_S = 0.5
MAX_TILT_RAD = np.radians(45.0)
MAX_SENSOR_AGE_S = 0.05
MAX_MAP_AGE_S = 0.5
MAX_MOTOR_TEMP_C = 80.0

_crouch = HOME_POSES["crouch"]
CROUCH = np.array([_crouch.hip, -_crouch.leg, _crouch.knee, _crouch.hip, _crouch.leg, _crouch.knee,
                   _crouch.hip, _crouch.leg, _crouch.knee, _crouch.hip, -_crouch.leg, _crouch.knee])  # fmt: skip


class Mode(enum.Enum):
    DAMP = enum.auto()
    STAND_UP = enum.auto()
    STAND = enum.auto()
    WALK = enum.auto()
    STAND_DOWN = enum.auto()


class Request(enum.Enum):
    STAND = enum.auto()
    WALK = enum.auto()
    STOP = enum.auto()
    LIE_DOWN = enum.auto()


class Controller:
    def __init__(self, bundle: PolicyBundle):
        self.bundle = bundle
        self.builder = ObservationBuilder(bundle)
        self.tilt = TiltFilter()
        self.mode = Mode.DAMP
        self.fault: str | None = None
        self.twist = np.zeros(3)
        self._twist_goal = np.zeros(3)
        self._request: Request | None = None
        self._stopping = False
        self._settle_steps = 0
        self._ramp_from = contract.HOME
        self._ramp_to = contract.HOME
        self._ramp_steps = 1
        self._ramp_step = 0

    def request(self, request: Request) -> None:
        self._request = request

    def set_twist(self, vx: float, vy: float, yaw_rate: float) -> None:
        if not self._stopping:
            self._twist_goal = np.clip([vx, vy, yaw_rate], contract.TWIST_MIN, contract.TWIST_MAX)

    def clear_fault(self) -> None:
        """Only from DAMP, and only by the operator."""
        self.fault = None

    def _check_faults(self, sensors: Sensors, frame: MapFrame) -> str | None:
        if not sensors.imu:
            return "no IMU samples"
        readings = (sensors.joint_pos, sensors.joint_vel, *(s.gyro for s in sensors.imu))
        if not all(np.isfinite(r).all() for r in readings):
            return "non-finite sensor reading"
        if sensors.age > MAX_SENSOR_AGE_S:
            return f"motor replies {sensors.age * 1000:.0f} ms old"
        if sensors.motor_error is not None and sensors.motor_error.any():
            joint = int(np.flatnonzero(sensors.motor_error)[0])
            return f"motor {JOINT_ORDER[joint]} reports error {int(sensors.motor_error[joint])}"
        if sensors.motor_temp is not None and sensors.motor_temp.max() > MAX_MOTOR_TEMP_C:
            return f"motor at {sensors.motor_temp.max():.0f} C"
        if self.mode is Mode.DAMP:
            return None
        if self.tilt_angle() > MAX_TILT_RAD:
            return f"tilted {np.degrees(self.tilt_angle()):.0f} deg"
        if self.mode is Mode.WALK:
            if frame.age > MAX_MAP_AGE_S:
                return f"height map {frame.age * 1000:.0f} ms old"
            if not np.isfinite(frame.scan).all():
                return "non-finite height map"
        return None

    def tilt_angle(self) -> float:
        return 0.0 if self.tilt.quat is None else float(np.arccos(np.clip(up_in_body(self.tilt.quat)[2], -1, 1)))

    def _start_ramp(self, mode: Mode, start: np.ndarray, goal: np.ndarray, seconds: float) -> None:
        self.mode = mode
        self._ramp_from, self._ramp_to = start.copy(), goal
        self._ramp_steps = round(seconds * contract.POLICY_HZ)
        self._ramp_step = 0

    def _ramp(self) -> tuple[np.ndarray, bool]:
        self._ramp_step += 1
        alpha = min(self._ramp_step / self._ramp_steps, 1.0)
        return self._ramp_from + alpha * (self._ramp_to - self._ramp_from), alpha >= 1.0

    def _handle_request(self, q: np.ndarray) -> None:
        if self.tilt.quat is None:
            return  # keep the request: nothing moves until the robot knows which way is up
        request, self._request = self._request, None
        if request is Request.STAND and self.mode is Mode.DAMP and self.fault is None:
            self._start_ramp(Mode.STAND_UP, q, contract.HOME, RAMP_S)
        elif request is Request.WALK and self.mode is Mode.STAND:
            self.builder.reset(self.bundle.start_frame)
            self.twist = np.zeros(3)
            self.mode = Mode.WALK
            self._stopping = False
        elif request is Request.STOP and self.mode is Mode.WALK:
            self._stopping = True
            self._twist_goal = np.zeros(3)
            self._settle_steps = round(STOP_SETTLE_S * contract.POLICY_HZ)
        elif request is Request.LIE_DOWN and self.mode is Mode.STAND:
            self._start_ramp(Mode.STAND_DOWN, q, CROUCH, RAMP_S)

    def _move_twist(self) -> None:
        limit = TWIST_RATE * contract.POLICY_DT
        self.twist = self.twist + np.clip(self._twist_goal - self.twist, -limit, limit)

    def _slow_down(self, q: np.ndarray) -> None:
        if self.twist.any():
            return
        self._settle_steps -= 1
        if self._settle_steps <= 0:
            self._stopping = False
            self._start_ramp(Mode.STAND_UP, q, contract.HOME, STOP_RAMP_S)

    def _walk(self, sensors: Sensors, frame: MapFrame) -> np.ndarray:
        self.builder.set_standing(not self.twist.any())
        obs = self.builder.build(
            self.tilt.quat, sensors.imu[-1].gyro, sensors.joint_pos, sensors.joint_vel, self.twist, frame.scan
        )
        action = self.bundle.act(obs)
        self.builder.advance(action)
        # The one change to the policy's output: never ask for a pose the joints cannot reach.
        return np.clip(contract.action_to_target(action), self.bundle.joint_lower, self.bundle.joint_upper)

    def step(self, sensors: Sensors, frame: MapFrame) -> MotorCommand:
        for sample in sensors.imu:
            self.tilt.update(sample.accel, sample.gyro, sample.dt)

        fault = self._check_faults(sensors, frame)
        if fault is not None and self.fault is None:
            self.fault = fault
        if self.fault is not None:
            self.mode = Mode.DAMP
        q = sensors.joint_pos
        self._handle_request(q)
        if self.mode is Mode.WALK:
            self._move_twist()
        if self.mode is Mode.WALK and self._stopping:
            self._slow_down(q)

        if self.mode is Mode.DAMP:
            position = np.nan_to_num(q)
            return MotorCommand(position, 0.0, DAMP_KD)
        if self.mode is Mode.WALK:
            return MotorCommand(self._walk(sensors, frame), contract.KP, contract.KD)
        if self.mode is Mode.STAND:
            return MotorCommand(contract.HOME, contract.KP, contract.KD)
        position, done = self._ramp()
        if done:
            self.mode = Mode.STAND if self.mode is Mode.STAND_UP else Mode.DAMP
        return MotorCommand(position, contract.KP, contract.KD)
