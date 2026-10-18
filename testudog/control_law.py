from __future__ import annotations

import os
from dataclasses import dataclass
from math import pi, sqrt


JOINT_ORDER = (
    "frontlefthip",
    "frontleftleg",
    "frontleftknee",
    "frontrighthip",
    "frontrightleg",
    "frontrightknee",
    "backrighthip",
    "backrightleg",
    "backrightknee",
    "backlefthip",
    "backleftleg",
    "backleftknee",
)

HIP_JOINTS = frozenset(("frontlefthip", "frontrighthip", "backrighthip", "backlefthip"))

# Standing pose used as the policy's "default joint position".
#
# Joint zero is legs hanging straight down with the hips vertical.
# scripts/update_mjcf_dcmotors.py rotates each exported joint to that zero using the
# Onshape mate values (the CAD may be left in any pose), so a joint reading of 0 on
# the robot means the same thing in CAD, in MuJoCo, and in the policy.
#
# Two standing stances, both with hips vertical and each 30 mm foot ball 0.6 mm
# above the floor:
#
# - "tall" (default): thighs swung ~25.2 deg, knees folded ~47.2 deg. 0.55x the
#   bend of the crouch; holds ~2.5 N m on each knee standing
#   (scripts/home_pose_sweep.py).
# - "crouch": thighs ~45.8 deg, knees ~85.8 deg. Holds ~4 N m on each knee
#   standing, over the AK60-6's 3 N m continuous rating.
#
# TESTUDOG_HOME_POSE picks one for the whole process (MuJoCo, Isaac Lab, deploy).
# A policy observes joint angles relative to its home, so it only runs at the home
# it was trained at; testudog.lab.runtime checks this when it loads a checkpoint.
# The MJCF keyframes are "home" (tall) and "home_crouch".
#
# The base is the old torso (scripts/build_hybrid_robot.py): its origin sits 10.9 mm
# above the hip axes.  On the new torso alone, whose origin is 16.6 mm below the
# hip axes, the base is 27.5 mm lower (tall: 0.3264 m).
# Left and right thighs swing in opposite joint directions because the two sides
# are mirrored in CAD; the knees are not mirrored, so all four knees share one sign.


@dataclass(frozen=True)
class HomePose:
    base_z: float  # m
    leg: float  # thigh angle, rad (sign mirrored left/right)
    knee: float  # rad
    hip: float = 0.0

    @property
    def base_qpos(self) -> tuple[float, ...]:
        return (0.0, 0.0, self.base_z, 1.0, 0.0, 0.0, 0.0)

    @property
    def joint_qpos(self) -> tuple[float, ...]:
        hip, leg, knee = self.hip, self.leg, self.knee
        return (
            hip, -leg, knee,  # frontleft
            hip, leg, knee,  # frontright
            hip, leg, knee,  # backright
            hip, -leg, knee,  # backleft
        )


HOME_POSES = {
    "tall": HomePose(base_z=0.3539, leg=0.439416, knee=0.823524),
    "crouch": HomePose(base_z=0.2908, leg=0.798939, knee=1.497317),
}
HOME_POSE_ENV = "TESTUDOG_HOME_POSE"
HOME_POSE = os.environ.get(HOME_POSE_ENV, "tall")
if HOME_POSE not in HOME_POSES:
    raise ValueError(f"{HOME_POSE_ENV}={HOME_POSE!r}: choose one of {sorted(HOME_POSES)}")


def home_keyframe(pose: str) -> str:
    """Name of the MJCF keyframe for a home pose."""
    return "home" if pose == "tall" else f"home_{pose}"


HOME_KEYFRAME = home_keyframe(HOME_POSE)
HOME_BASE_QPOS = HOME_POSES[HOME_POSE].base_qpos
HOME_HIP_QPOS = HOME_POSES[HOME_POSE].hip
HOME_LEG_QPOS = HOME_POSES[HOME_POSE].leg
HOME_KNEE_QPOS = HOME_POSES[HOME_POSE].knee
HOME_JOINT_QPOS = HOME_POSES[HOME_POSE].joint_qpos
HOME_QPOS = HOME_BASE_QPOS + HOME_JOINT_QPOS


@dataclass(frozen=True)
class MotorSpec:
    name: str
    bus_voltage: float
    gear: float
    resistance: float
    inductance: float
    kt: float
    ke: float
    peak_output_torque: float
    continuous_output_torque: float
    peak_current: float
    rated_current: float
    rotor_inertia: float
    backdrive_torque: float
    encoder_bits: int

    @property
    def effective_motor_constant(self) -> float:
        return sqrt(self.kt * self.ke)

    @property
    def peak_motor_torque(self) -> float:
        return self.peak_output_torque / self.gear

    @property
    def reflected_rotor_inertia(self) -> float:
        return self.rotor_inertia * self.gear * self.gear


def rpm_to_rad_per_sec(rpm: float) -> float:
    return rpm * 2.0 * pi / 60.0


def kv_rpm_per_volt_to_ke(kv: float) -> float:
    return 60.0 / (2.0 * pi * kv)


AK60_6_V11_KV80 = MotorSpec(
    name="AK60-6 V1.1 KV80",
    bus_voltage=24.0,
    gear=6.0,
    resistance=0.202,
    inductance=138e-6,
    kt=0.135,
    ke=kv_rpm_per_volt_to_ke(80.0),
    peak_output_torque=9.0,
    continuous_output_torque=3.0,
    peak_current=13.1,
    rated_current=3.8,
    rotor_inertia=243.5e-7,
    backdrive_torque=0.2,
    encoder_bits=14,
)

AK60_6_V30_KV80 = MotorSpec(
    name="AK60-6 V3.0 KV80",
    bus_voltage=24.0,
    gear=6.0,
    resistance=0.595,
    inductance=676e-6,
    kt=0.135,
    ke=kv_rpm_per_volt_to_ke(80.0),
    peak_output_torque=9.0,
    continuous_output_torque=3.0,
    peak_current=10.3,
    rated_current=3.8,
    rotor_inertia=243.5e-7,
    backdrive_torque=0.2,
    encoder_bits=21,
)


def motor_spec_for_joint(joint_name: str) -> MotorSpec:
    if joint_name in HIP_JOINTS:
        return AK60_6_V30_KV80
    return AK60_6_V11_KV80


def clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def pd_feedforward_torque(
    q: float,
    qd: float,
    qdot: float,
    qdotd: float,
    kp: float,
    kd: float,
    tau_ff: float = 0.0,
) -> float:
    return kp * (qd - q) + kd * (qdotd - qdot) + tau_ff


def torque_to_voltage(joint_name: str, tau: float, qdot: float) -> float:
    spec = motor_spec_for_joint(joint_name)
    tau = clamp(tau, -spec.peak_output_torque, spec.peak_output_torque)

    motor_speed = spec.gear * qdot
    motor_current = tau / (spec.gear * spec.kt)
    motor_current = clamp(motor_current, -spec.peak_current, spec.peak_current)

    voltage = spec.resistance * motor_current
    voltage += spec.ke * motor_speed
    return clamp(voltage, -spec.bus_voltage, spec.bus_voltage)


def command_to_voltage(
    joint_name: str,
    q: float,
    qd: float,
    qdot: float,
    qdotd: float,
    kp: float,
    kd: float,
    tau_ff: float = 0.0,
) -> float:
    tau = pd_feedforward_torque(q, qd, qdot, qdotd, kp, kd, tau_ff)
    return torque_to_voltage(joint_name, tau, qdot)
