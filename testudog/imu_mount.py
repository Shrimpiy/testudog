"""Correct a rigidly mounted IMU to a fixed body origin, using sensor data only.

Accelerations are specific force (m/s²), including the support against gravity.
Gyros are in rad/s, positions in meters, and timestamps in seconds. This module
has no MuJoCo dependency so the same correction can run on hardware.
"""

from dataclasses import dataclass

import numpy as np


def _vector(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    return result.copy()


@dataclass(frozen=True)
class CorrectedImuMeasurement:
    """Body-origin specific force and rates, all in body axes."""

    timestamp: float
    linear_acceleration_body: np.ndarray
    angular_velocity_body: np.ndarray
    angular_acceleration_body: np.ndarray
    tangential_acceleration_body: np.ndarray
    centripetal_acceleration_body: np.ndarray


class RigidBodyImuCorrector:
    """Rotate raw samples and remove the acceleration of the IMU lever arm.

    ``sensor_to_body_rotation`` maps IMU vectors into body axes.
    ``sensor_position_body`` points from the target body origin to the IMU.
    The angular acceleration filter matches the reference hardware corrector:
    finite differences followed by gain dt / (tau + dt), with tau = 20 ms.

    Use one instance per sensor stream. Reset it after teleporting a simulated
    robot or resetting an episode. A backwards timestamp or a gap longer than
    max_derivative_dt starts a new derivative history automatically. Duplicate
    timestamps leave that history unchanged. The first sample has no angular
    acceleration estimate, but still receives centripetal compensation.
    """

    def __init__(
        self,
        sensor_to_body_rotation,
        sensor_position_body,
        angular_acceleration_time_constant: float = 0.02,
        max_derivative_dt: float = 0.1,
    ):
        rotation = np.asarray(sensor_to_body_rotation, dtype=float)
        if (
            rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)
        ):
            raise ValueError("sensor_to_body_rotation must be a proper rotation")
        self.sensor_to_body_rotation = rotation.copy()
        self.sensor_position_body = _vector(
            sensor_position_body, "sensor_position_body"
        )
        if (
            not np.isfinite(angular_acceleration_time_constant)
            or angular_acceleration_time_constant < 0
        ):
            raise ValueError(
                "angular_acceleration_time_constant must be finite and >= 0"
            )
        if not np.isfinite(max_derivative_dt) or max_derivative_dt <= 0:
            raise ValueError("max_derivative_dt must be finite and > 0")
        self.angular_acceleration_time_constant = angular_acceleration_time_constant
        self.max_derivative_dt = max_derivative_dt
        self.reset()

    def reset(self) -> None:
        self._previous_timestamp = None
        self._previous_angular_velocity = None
        self._angular_acceleration = np.zeros(3)

    def correct(
        self, linear_acceleration_sensor, angular_velocity_sensor, timestamp: float
    ) -> CorrectedImuMeasurement:
        accel = _vector(linear_acceleration_sensor, "linear_acceleration_sensor")
        gyro = _vector(angular_velocity_sensor, "angular_velocity_sensor")
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        omega = self.sensor_to_body_rotation @ gyro
        previous = self._previous_timestamp
        if previous is not None:
            dt = timestamp - previous
            if 0 < dt <= self.max_derivative_dt:
                raw_alpha = (omega - self._previous_angular_velocity) / dt
                gain = dt / (self.angular_acceleration_time_constant + dt)
                self._angular_acceleration += gain * (
                    raw_alpha - self._angular_acceleration
                )
            elif dt < 0 or dt > self.max_derivative_dt:
                self._angular_acceleration[:] = 0
        if previous is None or timestamp != previous:
            # Rebase on backwards time too, so the next sample after reset works.
            self._previous_timestamp = float(timestamp)
            self._previous_angular_velocity = omega.copy()

        tangential = np.cross(self._angular_acceleration, self.sensor_position_body)
        centripetal = np.cross(omega, np.cross(omega, self.sensor_position_body))
        return CorrectedImuMeasurement(
            timestamp=float(timestamp),
            linear_acceleration_body=(
                self.sensor_to_body_rotation @ accel - tangential - centripetal
            ),
            angular_velocity_body=omega,
            angular_acceleration_body=self._angular_acceleration.copy(),
            tangential_acceleration_body=tangential,
            centripetal_acceleration_body=centripetal,
        )
