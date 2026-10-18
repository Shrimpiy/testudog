"""AK60-6 joint actuator for Isaac Lab: MIT control law -> driver -> DC motor.

The same chain as the MuJoCo/mjlab setup, run inside Isaac Lab every physics step:

1. MIT law (the policy servo): tau_cmd = kp (q* - q) + kd (qd* - qd) + tau_ff.
2. Driver (``testudog.motor_model.driver_voltage``; mjlab's VoltageDcmotorActuator,
   ``control_law.torque_to_voltage`` on the robot): torque and current limits,
   then V = R i + Ke * gear * qd, clamped to the bus voltage.
3. Motor (``testudog.motor_model.motor_torque``): MuJoCo's
   ``<dcmotor input="voltage">`` as written by scripts/update_mjcf_dcmotors.py,
   with back-EMF, winding inductance (exact current update) and the rotor torque
   saturation. tests/test_motor_model.py checks it against MuJoCo step by step.

mjlab's domain randomization scales only the servo gains and the driver
(resistance, torque, current and voltage limits); ``scale_motor_model`` does the same.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions

from testudog.motor_model import MotorParams, driver_voltage, motor_torque


class VoltageDcmotorActuator(IdealPDActuator):
    """MIT-law servo commanding AK60-6 motors through their terminal voltage."""

    cfg: VoltageDcmotorActuatorCfg

    def __init__(self, cfg: VoltageDcmotorActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.motor = MotorParams.for_joints(self._joint_names, device=self._device)
        self.default_stiffness = self.stiffness.clone()
        self.default_damping = self.damping.clone()
        ones = torch.ones((self._num_envs, len(self._joint_names)), device=self._device)
        self.resistance_scale = ones.clone()
        self.torque_scale = ones.clone()
        self.current_scale = ones.clone()
        self.voltage_scale = ones.clone()
        self.current = torch.zeros_like(ones)
        self.voltage = torch.zeros_like(ones)

    @property
    def num_joints(self) -> int:
        return len(self._joint_names)

    def reset(self, env_ids: Sequence[int] | slice | None):
        super().reset(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        self.current[env_ids] = 0.0
        self.voltage[env_ids] = 0.0

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        self.computed_effort = (
            self.stiffness * (control_action.joint_positions - joint_pos)
            + self.damping * (control_action.joint_velocities - joint_vel)
            + control_action.joint_efforts
        )
        # In-place updates keep these buffers normal tensors under torch.inference_mode().
        voltage = driver_voltage(
            self.motor,
            self.computed_effort,
            joint_vel,
            resistance_scale=self.resistance_scale,
            torque_scale=self.torque_scale,
            current_scale=self.current_scale,
            voltage_scale=self.voltage_scale,
        )
        self.voltage.copy_(voltage)
        self.applied_effort, current = motor_torque(self.motor, voltage, joint_vel, self.current, self.cfg.physics_dt)
        self.current.copy_(current)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action

    def scale_motor_model(self, env_ids: torch.Tensor, *, kp, kd, resistance, torque, current, voltage) -> None:
        """Per-env, per-joint scales with the semantics of mjlab's ``randomize_voltage_actuator``."""
        self.stiffness[env_ids] = self.default_stiffness[env_ids] * kp
        self.damping[env_ids] = self.default_damping[env_ids] * kd
        self.resistance_scale[env_ids] = resistance
        self.torque_scale[env_ids] = torque
        self.current_scale[env_ids] = current
        self.voltage_scale[env_ids] = voltage


@configclass
class VoltageDcmotorActuatorCfg(IdealPDActuatorCfg):
    """Configuration of :class:`VoltageDcmotorActuator`."""

    class_type: type = VoltageDcmotorActuator

    physics_dt: float = 0.004
    """Physics step [s]; the env config sets it from ``sim.dt``."""
