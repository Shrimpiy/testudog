from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator import Actuator, ActuatorCfg, ActuatorCmd, CommandField

from testudog.control_law import motor_spec_for_joint

if TYPE_CHECKING:
    from mjlab.entity import Entity


@dataclass(kw_only=True)
class VoltageDcmotorActuatorCfg(ActuatorCfg):
    """Position-target servo that outputs dcmotor voltage controls.

    This keeps the mjlab policy interface high level while preserving the low-level
    contract used by ``visualize_home.py``: MuJoCo receives voltage on XML
    ``<dcmotor input="voltage">`` actuators.
    """

    stiffness: float
    damping: float
    use_home_bias_ff: bool = True
    home_bias_scale: float = 1.0

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> VoltageDcmotorActuator:
        return VoltageDcmotorActuator(self, entity, target_ids, target_names)


class VoltageDcmotorActuator(Actuator[VoltageDcmotorActuatorCfg]):
    @property
    def command_field(self) -> CommandField:
        return "position"

    def __init__(
        self,
        cfg: VoltageDcmotorActuatorCfg,
        entity: Entity,
        target_ids: list[int],
        target_names: list[str],
    ) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self.stiffness: torch.Tensor | None = None
        self.damping: torch.Tensor | None = None
        self.default_stiffness: torch.Tensor | None = None
        self.default_damping: torch.Tensor | None = None
        self.gear: torch.Tensor | None = None
        self.torque_constant: torch.Tensor | None = None
        self.back_emf_constant: torch.Tensor | None = None
        self.resistance: torch.Tensor | None = None
        self.bus_voltage: torch.Tensor | None = None
        self.peak_output_torque: torch.Tensor | None = None
        self.peak_current: torch.Tensor | None = None
        self.resistance_scale: torch.Tensor | None = None
        self.torque_scale: torch.Tensor | None = None
        self.current_scale: torch.Tensor | None = None
        self.voltage_scale: torch.Tensor | None = None
        self.home_bias_torque: torch.Tensor | None = None

    def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
        for target_name in target_names:
            actuator = self._find_existing_dcmotor(spec, target_name)
            if actuator is None:
                raise ValueError(
                    f"Expected XML dcmotor actuator targeting {target_name!r}."
                )
            self._mjs_actuators.append(actuator)

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mjwarp.Model,
        data: mjwarp.Data,
        device: str,
    ) -> None:
        super().initialize(mj_model, model, data, device)

        del model
        specs = [motor_spec_for_joint(name) for name in self._target_names]
        shape = (data.nworld, len(specs))

        self.stiffness = torch.full(shape, self.cfg.stiffness, device=device)
        self.damping = torch.full(shape, self.cfg.damping, device=device)
        self.default_stiffness = self.stiffness.clone()
        self.default_damping = self.damping.clone()

        def repeated(values: list[float]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device=device).repeat(
                data.nworld, 1
            )

        self.gear = repeated([spec.gear for spec in specs])
        self.torque_constant = repeated([spec.kt for spec in specs])
        self.back_emf_constant = repeated([spec.ke for spec in specs])
        self.resistance = repeated([spec.resistance for spec in specs])
        self.bus_voltage = repeated([spec.bus_voltage for spec in specs])
        self.peak_output_torque = repeated([spec.peak_output_torque for spec in specs])
        self.peak_current = repeated([spec.peak_current for spec in specs])
        self.home_bias_torque = self._compute_home_bias_torque(
            mj_model, data.nworld, device
        )

        self.resistance_scale = torch.ones(shape, device=device)
        self.torque_scale = torch.ones(shape, device=device)
        self.current_scale = torch.ones(shape, device=device)
        self.voltage_scale = torch.ones(shape, device=device)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        assert self.stiffness is not None
        assert self.damping is not None
        assert self.gear is not None
        assert self.torque_constant is not None
        assert self.back_emf_constant is not None
        assert self.resistance is not None
        assert self.bus_voltage is not None
        assert self.peak_output_torque is not None
        assert self.peak_current is not None
        assert self.home_bias_torque is not None
        assert self.resistance_scale is not None
        assert self.torque_scale is not None
        assert self.current_scale is not None
        assert self.voltage_scale is not None

        torque = self.stiffness * (cmd.position_target - cmd.pos)
        torque += self.damping * (cmd.velocity_target - cmd.vel)
        torque += cmd.effort_target
        torque += self.home_bias_torque

        torque_limit = self.peak_output_torque * self.torque_scale
        torque = torch.clamp(torque, min=-torque_limit, max=torque_limit)

        motor_current = torque / (self.gear * self.torque_constant)
        current_limit = self.peak_current * self.current_scale
        motor_current = torch.clamp(
            motor_current, min=-current_limit, max=current_limit
        )

        motor_speed = self.gear * cmd.vel
        voltage = self.resistance * self.resistance_scale * motor_current
        voltage += self.back_emf_constant * motor_speed

        voltage_limit = self.bus_voltage * self.voltage_scale
        return torch.clamp(voltage, min=-voltage_limit, max=voltage_limit)

    def set_gains(
        self,
        env_ids: torch.Tensor | slice,
        kp: torch.Tensor | None = None,
        kd: torch.Tensor | None = None,
    ) -> None:
        assert self.stiffness is not None
        assert self.damping is not None
        if kp is not None:
            self.stiffness[env_ids] = kp
        if kd is not None:
            self.damping[env_ids] = kd

    def set_motor_scales(
        self,
        env_ids: torch.Tensor | slice,
        resistance_scale: torch.Tensor | None = None,
        torque_scale: torch.Tensor | None = None,
        current_scale: torch.Tensor | None = None,
        voltage_scale: torch.Tensor | None = None,
    ) -> None:
        for field_name, value in (
            ("resistance_scale", resistance_scale),
            ("torque_scale", torque_scale),
            ("current_scale", current_scale),
            ("voltage_scale", voltage_scale),
        ):
            if value is None:
                continue
            field = getattr(self, field_name)
            assert field is not None
            field[env_ids] = value

    @staticmethod
    def _find_existing_dcmotor(
        spec: mujoco.MjSpec, target_name: str
    ) -> mujoco.MjsActuator | None:
        for actuator in spec.actuators:
            if actuator.target == target_name:
                return actuator
        return None

    def _compute_home_bias_torque(
        self, mj_model: mujoco.MjModel, num_envs: int, device: str
    ) -> torch.Tensor:
        if not self.cfg.use_home_bias_ff or mj_model.nkey == 0:
            return torch.zeros(
                (num_envs, len(self._target_names)), dtype=torch.float32, device=device
            )

        mj_data = mujoco.MjData(mj_model)
        mj_data.qpos[:] = mj_model.key_qpos[0]
        mj_data.qvel[:] = 0.0
        mujoco.mj_forward(mj_model, mj_data)

        values: list[float] = []
        for target_name in self._target_names:
            joint_id = mujoco.mj_name2id(
                mj_model, mujoco.mjtObj.mjOBJ_JOINT, target_name
            )
            if joint_id < 0:
                joint_id = mujoco.mj_name2id(
                    mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{target_name}"
                )
            if joint_id < 0:
                raise ValueError(f"Could not find joint {target_name!r} in MjModel")
            dof_id = int(mj_model.jnt_dofadr[joint_id])
            values.append(float(mj_data.qfrc_bias[dof_id]) * self.cfg.home_bias_scale)

        return torch.tensor(values, dtype=torch.float32, device=device).repeat(
            num_envs, 1
        )
