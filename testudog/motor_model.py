"""AK60-6 driver and DC motor equations shared by the Isaac Lab actuator and its tests.

Pure torch, no simulator. ``driver_voltage`` is the robot's torque -> voltage
conversion (``control_law.torque_to_voltage``, mjlab's VoltageDcmotorActuator).
``motor_torque`` is MuJoCo's ``<dcmotor input="voltage">`` with inductance, as
compiled by MuJoCo (actearly, exact first-order current update): it is checked
step by step against MuJoCo in tests/test_motor_model.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from testudog.control_law import motor_spec_for_joint


@dataclass
class MotorParams:
    """Per-joint constants as tensors broadcastable to (num_envs, num_joints)."""

    gear: torch.Tensor
    kt: torch.Tensor
    ke: torch.Tensor
    k: torch.Tensor  # MuJoCo's effective constant sqrt(kt ke)
    resistance: torch.Tensor
    inductance: torch.Tensor
    bus_voltage: torch.Tensor
    peak_output_torque: torch.Tensor
    peak_current: torch.Tensor

    @classmethod
    def for_joints(cls, joint_names, device="cpu", dtype=torch.float32) -> MotorParams:
        specs = [motor_spec_for_joint(name) for name in joint_names]

        def row(values):
            return torch.tensor(values, dtype=dtype, device=device).unsqueeze(0)

        return cls(
            gear=row([s.gear for s in specs]),
            kt=row([s.kt for s in specs]),
            ke=row([s.ke for s in specs]),
            k=row([math.sqrt(s.kt * s.ke) for s in specs]),
            resistance=row([s.resistance for s in specs]),
            inductance=row([s.inductance for s in specs]),
            bus_voltage=row([s.bus_voltage for s in specs]),
            peak_output_torque=row([s.peak_output_torque for s in specs]),
            peak_current=row([s.peak_current for s in specs]),
        )


def driver_voltage(p: MotorParams, tau_cmd, joint_vel, *, resistance_scale=1.0, torque_scale=1.0,
                   current_scale=1.0, voltage_scale=1.0):
    """Commanded joint torque -> terminal voltage (current-mode driver with back-EMF feedforward)."""
    torque_limit = p.peak_output_torque * torque_scale
    current = torch.clamp(tau_cmd, -torque_limit, torque_limit) / (p.gear * p.kt)
    current_limit = p.peak_current * current_scale
    current = torch.clamp(current, -current_limit, current_limit)
    voltage = p.resistance * resistance_scale * current + p.ke * p.gear * joint_vel
    voltage_limit = p.bus_voltage * voltage_scale
    return torch.clamp(voltage, -voltage_limit, voltage_limit)


def motor_torque(p: MotorParams, voltage, joint_vel, current, dt):
    """One physics step of the motor. Returns (joint torque, new armature current).

    L di/dt = V - R i - K gear qd, integrated exactly over dt; the torque uses the
    updated current (MuJoCo's actearly) and the rotor torque is clamped to the
    saturation limit, peak output torque / gear.
    """
    steady = (voltage - p.k * p.gear * joint_vel) / p.resistance
    decay = torch.exp(-dt * p.resistance / p.inductance)
    current = steady + (current - steady) * decay
    rotor_limit = p.peak_output_torque / p.gear
    rotor = torch.clamp(p.k * current, -rotor_limit, rotor_limit)
    return p.gear * rotor, current
