"""What the walking policy sees and outputs.  Change inputs here, nowhere else.

The actor observation is the standard proprioceptive set used by legged_gym,
Isaac Lab, MuJoCo Playground and MJLab's own quadruped tasks, plus a trot phase
clock.  Every optional input is a flag below so the observation layout is explicit
and easy to audit before deployment.

Actor observation (in this order):

    base_ang_vel        3   gyro, locomotion frame
    projected_gravity   3   gravity direction in the body frame (from the IMU)
    command             3   joystick: forward, lateral, yaw-rate targets
    joint_pos           12  joint angle minus HOME_JOINT_QPOS
    joint_vel           12  joint velocity
    last_action         12  previous policy output
    [base_lin_vel]      3   only if INCLUDE_ACTOR_BASE_LIN_VEL
    [gait_phase]        8   only if INCLUDE_ACTOR_GAIT_PHASE (sin, cos per foot)
    [foot_contact]      4   only if INCLUDE_ACTOR_FOOT_CONTACTS

The critic always receives everything, plus privileged simulation-only terms.
"""

from __future__ import annotations

from testudog.control_law import JOINT_ORDER

# Base linear velocity, part of the textbook 48-dim observation.  The robot has to
# supply an estimate of it (IMU integration or a state estimator); the IMU alone
# only measures acceleration and angular rate.
INCLUDE_ACTOR_BASE_LIN_VEL = True

# Per-foot trot clock: sin/cos of each foot's gait phase, zero when standing still.
# Gives the policy an explicit timing reference and lets the phase-based gait
# rewards in env_cfg.py shape a clean trot.
INCLUDE_ACTOR_GAIT_PHASE = True

# Binary foot-contact flags.  Testudog has no foot sensors, so off.
INCLUDE_ACTOR_FOOT_CONTACTS = False

NUM_JOINTS = len(JOINT_ORDER)
NUM_ACTIONS = NUM_JOINTS
NUM_FEET = 4

# -- Perceptive (rough-terrain) policies ------------------------------------------
# A second actor input group, after the proprioceptive vector above: a robot-centric
# height scan, base_z - terrain_z - HEIGHT_SCAN_OFFSET_M, clipped to +-HEIGHT_SCAN_CLIP_M.
# The grid is fixed to the base in x, y and yaw, level in roll and pitch. On the
# robot it is sampled from the L2 elevation map; in simulation it is ray-cast.
# Blind (flat) policies do not have this group.
HEIGHT_SCAN_RESOLUTION_M = 0.05
HEIGHT_SCAN_X_RANGE_M = (-0.5, 0.9)  # behind the hind feet to two strides ahead
HEIGHT_SCAN_Y_RANGE_M = (-0.4, 0.4)
HEIGHT_SCAN_OFFSET_M = 0.35  # about the tall home base height: flat ground reads ~0
HEIGHT_SCAN_CLIP_M = 1.0


def height_scan_shape() -> tuple[int, int]:
    """(cells along x, cells along y): 29 x 17 at 5 cm."""
    nx = round((HEIGHT_SCAN_X_RANGE_M[1] - HEIGHT_SCAN_X_RANGE_M[0]) / HEIGHT_SCAN_RESOLUTION_M) + 1
    ny = round((HEIGHT_SCAN_Y_RANGE_M[1] - HEIGHT_SCAN_Y_RANGE_M[0]) / HEIGHT_SCAN_RESOLUTION_M) + 1
    return nx, ny


def height_scan_size() -> int:
    nx, ny = height_scan_shape()
    return nx * ny


def actor_observation_size(
    include_base_lin_vel: bool = INCLUDE_ACTOR_BASE_LIN_VEL,
    include_gait_phase: bool = INCLUDE_ACTOR_GAIT_PHASE,
    include_foot_contacts: bool = INCLUDE_ACTOR_FOOT_CONTACTS,
) -> int:
    size = 3 + 3 + 3 + 3 * NUM_JOINTS
    if include_base_lin_vel:
        size += 3
    if include_gait_phase:
        size += 2 * NUM_FEET
    if include_foot_contacts:
        size += NUM_FEET
    return size
