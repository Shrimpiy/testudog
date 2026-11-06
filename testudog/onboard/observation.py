"""Assembles the policy's 565 inputs from robot readings (layout in ``contract``)."""

from __future__ import annotations

import numpy as np

from testudog.onboard import contract
from testudog.onboard.attitude import quat_inv, quat_mul, quat_to_matrix, yaw_quat
from testudog.onboard.policy import PolicyBundle


def anchor_error(robot_quat: np.ndarray, clip_quat: np.ndarray) -> np.ndarray:
    """Roll and pitch error to the clip: tracking_go1.motion_anchor_ori_rel_b for one robot.

    The clip is turned to the robot's heading first, so ``robot_quat``'s yaw cancels.
    """
    heading = yaw_quat(quat_mul(robot_quat, quat_inv(clip_quat)))
    relative = quat_mul(quat_inv(robot_quat), quat_mul(heading, clip_quat))
    return quat_to_matrix(relative)[:, :2].reshape(-1)


class ObservationBuilder:
    """Holds the two things the policy input remembers: the clip frame and the last action."""

    def __init__(self, bundle: PolicyBundle):
        self.bundle = bundle
        self.reset(bundle.start_frame)

    def reset(self, frame: int, last_action: np.ndarray | None = None) -> None:
        self.frame = frame
        self.last_action = np.zeros(contract.NUM_JOINTS) if last_action is None else last_action

    def set_standing(self, standing: bool) -> None:
        """Zero command holds the stand frame; leaving it resumes the clip near home.

        Same rule as tracking_testudog.StandingMotionCommand. Does nothing without a stand frame.
        """
        if self.bundle.stand_frame is None:
            return
        if standing:
            self.frame = self.bundle.stand_frame
        elif self.frame == self.bundle.stand_frame:
            self.frame = self.bundle.start_frame

    def build(
        self,
        robot_quat: np.ndarray,
        gyro: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        twist: np.ndarray,
        scan: np.ndarray,
    ) -> np.ndarray:
        obs = np.empty(contract.OBS_SIZE, dtype=np.float32)
        obs[contract.CLIP_Q] = self.bundle.clip_q[self.frame]
        obs[contract.CLIP_QD] = self.bundle.clip_qd[self.frame]
        obs[contract.ANCHOR] = anchor_error(robot_quat, self.bundle.clip_base_quat[self.frame])
        obs[contract.ANG_VEL] = gyro
        obs[contract.JOINT_POS] = joint_pos - contract.HOME
        obs[contract.JOINT_VEL] = joint_vel
        obs[contract.LAST_ACTION] = self.last_action
        obs[contract.TWIST] = twist
        obs[contract.SCAN] = scan
        return obs

    def advance(self, action: np.ndarray) -> None:
        """After each policy step. The ONNX clamps at the last frame; the loop lives here."""
        self.last_action = action
        if self.frame != self.bundle.stand_frame:
            self.frame = (self.frame + 1) % self.bundle.num_frames
