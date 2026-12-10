"""Turn IK joint trajectories into the motion .npz that mjlab's tracking task reads.

mjlab's MotionCommand plays one motion frame per policy step, so the clip is resampled
to 1 / step_dt (50 fps for both tracking tasks: Go1 5 ms x 4, Testudog 4 ms x 5).

The file holds, per frame: joint_pos, joint_vel (12), and body_pos_w, body_quat_w,
body_lin_vel_w, body_ang_vel_w for every robot body. The body values are read back from an
mjlab scene after writing each frame's state into it (as mjlab's own csv_to_npz does),
so body order, quaternion convention and velocity frames are exactly what the tracking
task expects.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from testudog.retarget.robots import RobotSpec

MOTION_FPS = 50.0


def resample(qpos: np.ndarray, fps_in: float, fps_out: float = MOTION_FPS) -> np.ndarray:
    """Resample (T, 19) qpos: linear for position and joints, slerp for the base quaternion."""
    t_in = np.arange(qpos.shape[0]) / fps_in
    t_out = np.arange(0.0, t_in[-1] + 1e-9, 1.0 / fps_out)
    out = np.empty((t_out.size, qpos.shape[1]))
    for k in (*range(3), *range(7, qpos.shape[1])):
        out[:, k] = np.interp(t_out, t_in, qpos[:, k])
    rots = Rotation.from_quat(qpos[:, 3:7], scalar_first=True)
    out[:, 3:7] = Slerp(t_in, rots)(t_out).as_quat(scalar_first=True)
    return out


def velocities(model: mujoco.MjModel, qpos: np.ndarray, fps: float) -> np.ndarray:
    """(T, nv) generalized velocities by central differences on the configuration manifold."""
    T = qpos.shape[0]
    qvel = np.zeros((T, model.nv))
    for t in range(T):
        a, b = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(model, qvel[t], (b - a) / fps, qpos[a], qpos[b])
    return qvel


def write_motion_npz(
    robot: RobotSpec, model: mujoco.MjModel, qpos: np.ndarray, fps: float, out: str, device: str = "cpu"
) -> None:
    """Write the mjlab tracking .npz for a (T, 19) qpos trajectory sampled at ``fps``."""
    import torch

    from mjlab.scene import Scene, SceneCfg
    from mjlab.sim.sim import Simulation, SimulationCfg

    qvel = velocities(model, qpos, fps)
    rot = Rotation.from_quat(qpos[:, 3:7], scalar_first=True)
    ang_vel_w = rot.apply(qvel[:, 3:6])  # MuJoCo free-joint angular velocity is in the body frame

    scene = Scene(SceneCfg(num_envs=1, entities={"robot": robot.entity_cfg()}), device=device)
    sim_cfg = SimulationCfg()
    sim_cfg.mujoco.timestep = 1.0 / fps
    sim = Simulation(num_envs=1, cfg=sim_cfg, model=scene.compile(), device=device)
    scene.initialize(sim.mj_model, sim.model, sim.data)
    entity = scene["robot"]

    # Our joint columns (XML order) to the entity's joint order, by name.
    names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    xml_cols = [model.joint(n).qposadr[0] for n in names]
    xml_dofs = [model.joint(n).dofadr[0] for n in names]
    entity_idx = entity.find_joints(names, preserve_order=True)[0]

    def tensor(x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=device)[None]

    log: dict[str, list] = {k: [] for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")}
    for t in range(qpos.shape[0]):
        root = entity.data.default_root_state.clone()
        root[:, 0:3] = tensor(qpos[t, :3])
        root[:, 3:7] = tensor(qpos[t, 3:7])
        root[:, 7:10] = tensor(qvel[t, :3])
        root[:, 10:13] = tensor(ang_vel_w[t])
        entity.write_root_state_to_sim(root)

        joint_pos = entity.data.default_joint_pos.clone()
        joint_vel = entity.data.default_joint_vel.clone()
        joint_pos[:, entity_idx] = tensor(qpos[t, xml_cols])
        joint_vel[:, entity_idx] = tensor(qvel[t, xml_dofs])
        entity.write_joint_state_to_sim(joint_pos, joint_vel)

        sim.forward()
        scene.update(sim.mj_model.opt.timestep)
        log["joint_pos"].append(entity.data.joint_pos[0].cpu().numpy().copy())
        log["joint_vel"].append(entity.data.joint_vel[0].cpu().numpy().copy())
        log["body_pos_w"].append(entity.data.body_link_pos_w[0].cpu().numpy().copy())
        log["body_quat_w"].append(entity.data.body_link_quat_w[0].cpu().numpy().copy())
        log["body_lin_vel_w"].append(entity.data.body_link_lin_vel_w[0].cpu().numpy().copy())
        log["body_ang_vel_w"].append(entity.data.body_link_ang_vel_w[0].cpu().numpy().copy())

    arrays = {k: np.stack(v) for k, v in log.items()}
    np.savez(out, fps=np.array([fps]), body_names=np.array(entity.body_names), **arrays)
