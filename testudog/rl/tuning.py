"""What is tuned by hand versus learned by the policy.  Documentation as code."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TuningPlan:
    """Hand-set values that should be settled before a long training run."""

    kp: float = 60.0
    kd: float = 0.5
    action_scale: float = 0.25
    control_dt: float = 0.02
    sim_dt: float = 0.004
    swing_height_m: float = 0.08
    command_lin_x: tuple[float, float] = (-0.5, 1.0)
    command_lin_y: tuple[float, float] = (-0.4, 0.4)
    command_ang_z: tuple[float, float] = (-0.8, 0.8)
    friction_range: tuple[float, float] = (0.4, 1.2)
    com_offset_range_m: tuple[float, float] = (-0.025, 0.025)
    encoder_bias_range_rad: tuple[float, float] = (-0.015, 0.015)
    push_interval_s: tuple[float, float] = (5.0, 8.0)


WHAT_THE_POLICY_SHOULD_LEARN = (
    "Map joystick commands and proprioception to joint-position offsets.",
    "Gait timing, foot clearance, stance/swing coordination, push recovery.",
)

WHAT_THE_POLICY_SHOULD_NOT_LEARN = (
    "Motor electrical dynamics, gear ratio, bus voltage, current limits.",
    "Basic joint servo stabilization (the PD servo does that).",
)
