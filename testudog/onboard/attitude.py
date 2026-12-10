"""Roll and pitch from the IMU. Quaternions are (w, x, y, z), body to world.

The policy's clip comparison cancels yaw, so this filter's yaw may drift freely.
"""

from __future__ import annotations

import numpy as np

GRAVITY = 9.81


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])  # fmt: skip


def quat_inv(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def yaw_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def up_in_body(q: np.ndarray) -> np.ndarray:
    """World +Z in body axes."""
    return quat_to_matrix(q)[2]


class TiltFilter:
    """Mahony filter: integrate the gyro, pull the up direction toward the accelerometer.

    A trot shakes the accelerometer, so the pull fades as its reading departs from 1 g.
    ``ki`` slowly learns the gyro bias a real IMU has.
    """

    def __init__(self, kp: float = 1.0, ki: float = 0.02, accel_window: float = 0.3):
        self.kp, self.ki, self.accel_window = kp, ki, accel_window
        self.reset()

    def reset(self) -> None:
        self.quat: np.ndarray | None = None
        self.gyro_bias = np.zeros(3)

    def _align(self, accel: np.ndarray) -> None:
        """Start level with the measured up direction (yaw zero)."""
        up = accel / np.linalg.norm(accel)
        axis = np.cross(up, [0.0, 0.0, 1.0])
        half = np.arctan2(np.linalg.norm(axis), up[2]) / 2
        norm = np.linalg.norm(axis)
        self.quat = np.array([np.cos(half), *(np.sin(half) * axis / norm if norm > 1e-9 else np.zeros(3))])

    def update(self, accel: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray | None:
        """``accel`` is specific force at the base (+1 g up at rest), ``gyro`` rad/s, both in body axes.

        Returns None until a reading near 1 g has set the starting attitude.
        """
        magnitude = np.linalg.norm(accel)
        trust = max(0.0, 1.0 - abs(magnitude - GRAVITY) / (self.accel_window * GRAVITY))
        if self.quat is None:
            if trust > 0.5:  # In free fall or a jolt the reading says nothing about up.
                self._align(accel)
            return self.quat
        error = np.cross(accel / max(magnitude, 1e-6), up_in_body(self.quat)) * trust
        self.gyro_bias -= self.ki * error * dt
        rate = gyro - self.gyro_bias + self.kp * error
        self.quat = self.quat + 0.5 * dt * quat_mul(self.quat, np.array([0.0, *rate]))
        self.quat /= np.linalg.norm(self.quat)
        return self.quat
