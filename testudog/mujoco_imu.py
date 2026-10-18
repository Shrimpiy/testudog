"""Read the physical LiDAR IMU as a virtual measurement at the robot base.

No extra MuJoCo site or sensor is added. Only mounting geometry is read from
the model; dynamic correction uses the raw accelerometer, gyro and timestamps.
"""

import mujoco
import numpy as np

from testudog.imu_mount import CorrectedImuMeasurement, RigidBodyImuCorrector


def imu_mount_transform(model, base_body: str = "base", imu_site: str = "imu"):
    """Return R_base_imu and the base-origin-to-IMU lever arm in base axes.

    Compose the entire fixed-body chain, including the LiDAR body's pose.
    site_pos/site_quat alone are relative to the immediate parent, not the base.
    """
    base = model.body(base_body).id
    site = model.site(imu_site).id
    if model.body_weldid[model.site_bodyid[site]] != model.body_weldid[base]:
        raise ValueError(
            f"IMU site {imu_site!r} is not rigidly attached to {base_body!r}"
        )
    pose = mujoco.MjData(model)
    mujoco.mj_kinematics(model, pose)
    world_from_base = pose.xmat[base].reshape(3, 3)
    rotation = world_from_base.T @ pose.site_xmat[site].reshape(3, 3)
    position = world_from_base.T @ (pose.site_xpos[site] - pose.xpos[base])
    return rotation, position


class MujocoImuReader:
    """One stateful body-origin IMU reader per MjData/robot instance.

    Call once per sensor sample, not just at policy frequency. After mj_forward,
    read(data) uses data.time. After mj_step with the models' implicitfast/Euler
    integrator, sensors describe the step's starting state: pass the timestamp
    captured BEFORE mj_step via read(data, timestamp=sample_time).

    Repeated reads at the same timestamp return the same sample and do not draw
    more noise. Call reset() on episode resets/teleports, including resets at the
    same timestamp. A clock rewind or a different MjData resets automatically.
    Optional independent Gaussian noise is applied in physical sensor axes
    BEFORE lever-arm correction. Persistent hardware bias can instead be added
    to raw measurements passed directly to RigidBodyImuCorrector.
    """

    def __init__(
        self,
        model,
        *,
        base_body: str = "base",
        imu_site: str = "imu",
        accelerometer: str = "imu_accelerometer",
        gyroscope: str = "imu_gyro",
        angular_acceleration_time_constant: float = 0.02,
        max_derivative_dt: float = 0.1,
        accel_noise_std: float = 0.0,
        gyro_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ):
        rotation, position = imu_mount_transform(model, base_body, imu_site)
        site_id = model.site(imu_site).id
        self._sensor_slices = []
        for name, kind in (
            (accelerometer, mujoco.mjtSensor.mjSENS_ACCELEROMETER),
            (gyroscope, mujoco.mjtSensor.mjSENS_GYRO),
        ):
            sid = model.sensor(name).id
            if (
                model.sensor_type[sid] != kind
                or model.sensor_objid[sid] != site_id
                or model.sensor_dim[sid] != 3
            ):
                raise ValueError(
                    f"{name!r} must be the expected sensor at {imu_site!r}"
                )
            adr = int(model.sensor_adr[sid])
            self._sensor_slices.append(slice(adr, adr + 3))
        for name, std in (
            ("accel_noise_std", accel_noise_std),
            ("gyro_noise_std", gyro_noise_std),
        ):
            if not np.isfinite(std) or std < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        self.accel_noise_std = accel_noise_std
        self.gyro_noise_std = gyro_noise_std
        self.rng = np.random.default_rng() if rng is None else rng
        self.corrector = RigidBodyImuCorrector(
            rotation, position, angular_acceleration_time_constant, max_derivative_dt
        )
        self.reset()

    def reset(self) -> None:
        self.corrector.reset()
        self._data = None
        self._sample = None

    def read(self, data, *, timestamp: float | None = None) -> CorrectedImuMeasurement:
        timestamp = float(data.time if timestamp is None else timestamp)
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if self._data is not data or (
            self._sample is not None and timestamp < self._sample.timestamp
        ):
            self.reset()
        self._data = data
        if self._sample is not None and timestamp == self._sample.timestamp:
            return self._sample

        accel, gyro = (data.sensordata[s].copy() for s in self._sensor_slices)
        if self.accel_noise_std:
            accel += self.rng.normal(0, self.accel_noise_std, 3)
        if self.gyro_noise_std:
            gyro += self.rng.normal(0, self.gyro_noise_std, 3)
        self._sample = self.corrector.correct(accel, gyro, timestamp)
        return self._sample
