"""Plain MuJoCo in place of the robot: real IMU path, fake motors. Development only.

Each motor does what an AK60-6 does in MIT mode: holds the last command and runs its PD law every
physics step, here through the training actuator's torque -> voltage conversion. Physics settings
match training (params/env.yaml), so what differs from mjlab is the engine (MuJoCo instead of
MuJoCo-Warp) and the program in between.
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from testudog.control_law import JOINT_ORDER, command_to_voltage, home_keyframe
from testudog.mujoco_imu import MujocoImuReader
from testudog.onboard.robot_io import ImuSample, MotorCommand, Sensors
from testudog.rl.control import BASE_BODY_NAME, MJLAB_SCENE_XML

PHYSICS_DT = 0.004


class SimRobot:
    """``latency_s`` holds commands back before the motors see them. ``noise`` adds the body-sensor
    noise used in training: encoders +-0.01 rad, velocity +-1.5 rad/s, plus IMU noise."""

    def __init__(self, latency_s: float = 0.0, noise: bool = False, seed: int = 0):
        self.model = mujoco.MjModel.from_xml_path(str(MJLAB_SCENE_XML))
        option = self.model.opt
        option.timestep = PHYSICS_DT
        option.integrator = mujoco.mjtIntegrator.mjINT_EULER
        option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        option.iterations = 10
        option.ls_iterations = 20
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key(home_keyframe("crouch")).id)
        mujoco.mj_forward(self.model, self.data)

        joints = [self.model.joint(name) for name in JOINT_ORDER]
        self._qpos = np.array([int(j.qposadr[0]) for j in joints])
        self._qvel = np.array([int(j.dofadr[0]) for j in joints])
        self._ctrl = np.array([self.model.actuator(name).id for name in JOINT_ORDER])
        self._base = self.model.body(BASE_BODY_NAME).id

        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.imu = MujocoImuReader(
            self.model, accel_noise_std=0.2 if noise else 0.0, gyro_noise_std=0.05 if noise else 0.0, rng=self.rng
        )
        self._samples: list[ImuSample] = []
        self._latency_steps = round(latency_s / PHYSICS_DT)
        self._pending: deque[tuple[int, MotorCommand]] = deque()
        self._step = 0
        self._active = MotorCommand(self.data.qpos[self._qpos].copy(), 0.0, 1.0)
        self.torque_sq = np.zeros(len(JOINT_ORDER))
        self.torque_samples = 0

    def read(self) -> Sensors:
        q, qd = self.joint_state()
        if self.noise:
            q = q + self.rng.uniform(-0.01, 0.01, q.shape)
            qd = qd + self.rng.uniform(-1.5, 1.5, qd.shape)
        samples, self._samples = self._samples, []
        if not samples:  # Before the first step: one sample of the resting robot.
            measured = self.imu.read(self.data)
            samples = [ImuSample(measured.linear_acceleration_body, measured.angular_velocity_body, PHYSICS_DT)]
        return Sensors(q, qd, samples)

    def write(self, command: MotorCommand) -> None:
        self._pending.append((self._step + self._latency_steps, command))

    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[self._qpos].copy(), self.data.qvel[self._qvel].copy()

    def _apply_motors(self) -> None:
        while self._pending and self._pending[0][0] <= self._step:
            self._active = self._pending.popleft()[1]
        cmd = self._active
        q, qd = self.joint_state()
        for i, name in enumerate(JOINT_ORDER):
            self.data.ctrl[self._ctrl[i]] = command_to_voltage(name, q[i], cmd.position[i], qd[i], 0.0, cmd.kp, cmd.kd)
        self.torque_sq += np.clip(cmd.kp * (cmd.position - q) - cmd.kd * qd, -9.0, 9.0) ** 2
        self.torque_samples += 1

    def advance(self, seconds: float) -> None:
        for _ in range(round(seconds / PHYSICS_DT)):
            self._apply_motors()
            sample_time = self.data.time  # sensors from mj_step describe its starting state
            mujoco.mj_step(self.model, self.data)
            measured = self.imu.read(self.data, timestamp=sample_time)
            self._samples.append(ImuSample(measured.linear_acceleration_body, measured.angular_velocity_body, PHYSICS_DT))
            self._step += 1

    # Ground truth, for scoring only. The controller never sees these.
    @property
    def base_position(self) -> np.ndarray:
        return self.data.xpos[self._base].copy()

    @property
    def up_in_body(self) -> np.ndarray:
        return self.data.xmat[self._base].reshape(3, 3)[2].copy()
