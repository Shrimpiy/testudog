"""Whole-body inverse kinematics from scaled dog keypoints to a quadruped's joint angles.

Per frame, find the robot configuration q (free base: 3 position + 4 quaternion, then
12 joints) whose feet and trunk match the targets from ``keypoints.scale_to_robot``.
The robot is a ``robots.RobotSpec`` (Go1 or Testudog).

Targets and their weights (a weighted least-squares problem):

    4 foot sites      position, weight 1.0     the thing that matters for a gait
    trunk             position, weight 0.3     soft, so the trunk can give way when a
    trunk             orientation, weight 0.3   foot target is out of reach
    12 joints         towards the standing pose, weight 0.02  (picks a natural solution
                      when several reach the same feet, e.g. hip roll vs trunk roll)

One Gauss-Newton step with damping (damped least squares / Levenberg-Marquardt):

    e   = stacked weighted errors          (target - current)
    J   = stacked weighted Jacobians       de/dq, from mj_jacSite / mj_jacBody
    dq  = (J^T J + lambda I)^-1 J^T e
    q  <- integrate(q, dq), then clip joints to their limits

repeated until dq is tiny, starting from the previous frame's answer (so consecutive
frames stay on the same solution branch and the motion is smooth).

Before the IK the foot targets are cleaned up (``clean_contacts``): a foot the dog had
planted (``keypoints.stance_mask``) is pinned to one spot on the floor for the whole stance
(no foot skating), and no foot target goes below the floor.

A dog's hind legs bend the other way at the stifle from a robot's knees. Only the feet
are targets, so the IK uses the robot's own knee direction: the Go1's joint limits allow
only one; Testudog's knee range allows both, and starting from the home pose plus the
pull towards it keeps the home pose's bend.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from testudog.retarget.keypoints import RobotDims, ScaledTargets
from testudog.retarget.robots import RobotSpec

W_FOOT = 1.0
W_TRUNK_POS = 0.3
W_TRUNK_ROT = 0.3
W_POSTURE = 0.02
DAMPING = 1e-4
MAX_ITERS = 50
TOL = 1e-6


def load_model(robot: RobotSpec) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(robot.xml())


def robot_dims(robot: RobotSpec, model: mujoco.MjModel) -> RobotDims:
    """Hip (thigh-joint) offsets in the trunk frame and hip-to-foot length, at the standing pose."""
    data = mujoco.MjData(model)
    data.qpos[:] = robot.stand_qpos(model)
    mujoco.mj_kinematics(model, data)
    trunk = model.body(robot.trunk).id
    origin, rot = data.xpos[trunk], data.xmat[trunk].reshape(3, 3)
    hips = np.array([rot.T @ (data.xpos[model.body(b).id] - origin) for b in robot.thighs])
    feet = np.array([data.site_xpos[model.site(s).id] for s in robot.feet])
    hips_w = origin + hips @ rot.T
    leg_length = float(np.mean(np.linalg.norm(feet - hips_w, axis=1)))
    return RobotDims(
        hip_offsets=hips, foot_offsets=(feet - origin) @ rot, leg_length=leg_length, stand_height=float(origin[2])
    )


def clean_contacts(targets: ScaledTargets, foot_radius: float, stance: np.ndarray) -> ScaledTargets:
    """Pin feet to one floor spot for each stance run (``keypoints.stance_mask``) and keep swing feet above the floor."""
    toes = targets.toes.copy()
    for leg in range(4):
        for start, stop in _runs(stance[:, leg]):
            toes[start:stop, leg, :2] = toes[start:stop, leg, :2].mean(axis=0)
            toes[start:stop, leg, 2] = foot_radius
    toes[..., 2] = np.maximum(toes[..., 2], foot_radius)

    cleaned = ScaledTargets(
        trunk_pos=targets.trunk_pos,
        trunk_rot=targets.trunk_rot,
        toes=toes,
        s_body=targets.s_body,
        s_leg=targets.s_leg,
        fps=targets.fps,
    )
    return cleaned


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index pairs of the True runs in a 1-D bool array."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


@dataclass
class IkResult:
    qpos: np.ndarray  # (T, nq)
    foot_error: np.ndarray  # (T, 4) metres, distance from each foot to its target
    trunk_error: np.ndarray  # (T,) metres


class WholeBodyIk:
    """Damped least-squares IK on a robot's MuJoCo model."""

    def __init__(self, robot: RobotSpec, model: mujoco.MjModel | None = None):
        self.model = model or load_model(robot)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.trunk = m.body(robot.trunk).id
        self.feet = [m.site(s).id for s in robot.feet]
        self.q_stand = robot.stand_qpos(m)
        # The 12 actuated joints: qpos and dof addresses, limits.
        joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.j_qadr = np.array([m.jnt_qposadr[j] for j in joints])
        self.j_dadr = np.array([m.jnt_dofadr[j] for j in joints])
        self.j_range = m.jnt_range[joints]

    def solve_frame(self, q: np.ndarray, trunk_pos: np.ndarray, trunk_rot: np.ndarray, toes: np.ndarray) -> np.ndarray:
        m, d = self.model, self.data
        nv = m.nv
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, trunk_rot.reshape(-1))
        q = q.copy()

        for _ in range(MAX_ITERS):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, errs = [], []

            for leg, site in enumerate(self.feet):
                mujoco.mj_jacSite(m, d, jacp, None, site)
                rows.append(W_FOOT * jacp.copy())
                errs.append(W_FOOT * (toes[leg] - d.site_xpos[site]))

            mujoco.mj_jacBody(m, d, jacp, jacr, self.trunk)
            rows.append(W_TRUNK_POS * jacp.copy())
            errs.append(W_TRUNK_POS * (trunk_pos - d.xpos[self.trunk]))
            # Orientation error as a rotation vector in the current trunk frame
            # (mju_subQuat), so the world-frame rotational Jacobian is rotated into it.
            rot_err = np.zeros(3)
            mujoco.mju_subQuat(rot_err, target_quat, d.xquat[self.trunk])
            rows.append(W_TRUNK_ROT * (d.xmat[self.trunk].reshape(3, 3).T @ jacr))
            errs.append(W_TRUNK_ROT * rot_err)

            posture = np.zeros((len(self.j_dadr), nv))
            posture[np.arange(len(self.j_dadr)), self.j_dadr] = 1.0
            rows.append(W_POSTURE * posture)
            errs.append(W_POSTURE * (self.q_stand[self.j_qadr] - q[self.j_qadr]))

            J = np.vstack(rows)
            e = np.concatenate(errs)
            dq = np.linalg.solve(J.T @ J + DAMPING * np.eye(nv), J.T @ e)
            mujoco.mj_integratePos(m, q, dq, 1.0)
            q[self.j_qadr] = np.clip(q[self.j_qadr], self.j_range[:, 0], self.j_range[:, 1])
            if dq @ dq < TOL**2:
                break
        return q

    def solve(self, targets: ScaledTargets) -> IkResult:
        T = targets.toes.shape[0]
        qpos = np.zeros((T, self.model.nq))
        foot_err = np.zeros((T, 4))
        trunk_err = np.zeros(T)
        q = self.q_stand.copy()
        q[:3] = targets.trunk_pos[0]
        for t in range(T):
            q = self.solve_frame(q, targets.trunk_pos[t], targets.trunk_rot[t], targets.toes[t])
            qpos[t] = q
            self.data.qpos[:] = q
            mujoco.mj_kinematics(self.model, self.data)
            foot_err[t] = [np.linalg.norm(self.data.site_xpos[s] - targets.toes[t, i]) for i, s in enumerate(self.feet)]
            trunk_err[t] = np.linalg.norm(self.data.xpos[self.trunk] - targets.trunk_pos[t])
        return IkResult(qpos=qpos, foot_error=foot_err, trunk_error=trunk_err)
