"""The dog policy's interface, as it was trained (docs/onboard_program_plan.md).

Not ``rl/policy_contract`` or ``rl/control``: those describe the 56-value velocity policy, with
a different input, action scale and action clip. Only the height-map grid is shared.
"""

from __future__ import annotations

import numpy as np

from testudog.control_law import HOME_JOINT_QPOS, JOINT_ORDER
from testudog.rl import policy_contract

# mjlab keeps the clip in the MJCF's joint order; actions and joint sensors use JOINT_ORDER.
MODEL_JOINT_ORDER = (
    "frontrighthip", "frontrightleg", "frontrightknee",
    "backlefthip", "backleftleg", "backleftknee",
    "backrighthip", "backrightleg", "backrightknee",
    "frontlefthip", "frontleftleg", "frontleftknee",
)  # fmt: skip

NUM_JOINTS = len(JOINT_ORDER)
CLIP_Q = slice(0, 12)  # absolute angles, model order
CLIP_QD = slice(12, 24)  # model order
ANCHOR = slice(24, 30)
ANG_VEL = slice(30, 33)
JOINT_POS = slice(33, 45)  # minus home, JOINT_ORDER
JOINT_VEL = slice(45, 57)
LAST_ACTION = slice(57, 69)
TWIST = slice(69, 72)
SCAN = slice(72, 72 + policy_contract.height_scan_size())
OBS_SIZE = SCAN.stop

POLICY_HZ = 50.0
POLICY_DT = 1.0 / POLICY_HZ
HOME = np.asarray(HOME_JOINT_QPOS)
ACTION_SCALE = np.tile([0.25, 0.5, 0.8], 4)  # hip, leg, knee
KP = 60.0
KD = 0.5

# The training command ranges; outside them the policy has no experience.
TWIST_MIN = np.array([-0.5, -0.4, -0.8])
TWIST_MAX = np.array([1.0, 0.4, 0.8])


def action_to_target(action: np.ndarray) -> np.ndarray:
    """Joint targets, JOINT_ORDER. Unclipped, as in training."""
    return HOME + action * ACTION_SCALE


def scan_from_heights(base_z: float, terrain_z: np.ndarray) -> np.ndarray:
    """493 map cells from the ground height under each one; NaN (no ground found) reads as the clip.

    ``terrain_z`` runs x fastest from cell (x, y) = (-0.5, -0.4), yaw-aligned to the base.
    """
    clip = policy_contract.HEIGHT_SCAN_CLIP_M
    height = base_z - terrain_z - policy_contract.HEIGHT_SCAN_OFFSET_M
    return np.clip(np.nan_to_num(height, nan=clip), -clip, clip)
