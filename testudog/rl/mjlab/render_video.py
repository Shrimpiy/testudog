"""Record a trained rough-terrain policy walking, beside the height map it sees.

    python -m testudog.rl.mjlab.render_video runs/.../model_700.pt \
        --clips stairs_up:2 obstacles:3 random_rough:5 --out walk.mp4

Each clip puts one robot at the centre of a terrain tile (``type:row``, rows
0-9 from easy to hard) and commands it straight ahead at ``--speed`` for
``--seconds``. Runs on the CPU; no noise, pushes or curriculum.

``--task dog`` records a ``Testudog-DogWarmStart-Rough`` checkpoint, with the same
fall rule as evaluate.py (its clip-tracking end conditions dropped).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402

from testudog.control_law import HOME_BASE_QPOS  # noqa: E402
from testudog.rl import policy_contract as contract  # noqa: E402
from testudog.rl.mjlab.env_cfg import COMMAND  # noqa: E402
from testudog.rl.mjlab.env_cfg_rough import (  # noqa: E402
    testudog_rough_teacher_env_cfg,
    testudog_rough_teacher_ft3_env_cfg,
    testudog_rough_teacher_ft5_env_cfg,
    testudog_rough_teacher_ft_env_cfg,
)
from testudog.rl.mjlab.env_cfg_student import testudog_student_env_cfg  # noqa: E402
from testudog.rl.mjlab.evaluate import DOG_TRACKING_TERMINATIONS, FELL_OVER, scan_slice  # noqa: E402
from testudog.rl.mjlab.rl_cfg import testudog_velocity_ppo_cfg  # noqa: E402
from testudog.rl.mjlab.tracking_go1 import go1_dog_ppo_cfg  # noqa: E402
from testudog.rl.mjlab.tracking_testudog import testudog_dog_warm_start_rough_env_cfg  # noqa: E402

# The task a checkpoint was trained with: its action scale and terrain set must match.
# "teacher": runs 1-2 (0.25 rad), "ft": fine-tune 1 (0.25 rad, boxes), "ft3": fine-tunes
# 2-3 (hip 0.25, thigh 0.5, knee 0.8 rad, full range).
TASKS = {
    "teacher": testudog_rough_teacher_env_cfg,
    "ft": testudog_rough_teacher_ft_env_cfg,
    "ft3": testudog_rough_teacher_ft3_env_cfg,
    "student": testudog_student_env_cfg,  # Stage 2: GRU student, L2-style noisy map
    "dog": testudog_dog_warm_start_rough_env_cfg,  # warm-started from the dog-motion tracking policy
    "ft5": testudog_rough_teacher_ft5_env_cfg,  # ft3's action scale plus hills (fine-tune 4/5, hills probe)
}

FPS = 25  # every second 50 Hz control step
WIDTH, HEIGHT = 720, 540


def build_env(speed: float, seconds: float, task: str = "teacher") -> ManagerBasedRlEnv:
    cfg = TASKS[task](play=False)
    cfg.scene.num_envs = 1
    cfg.episode_length_s = seconds + 5.0
    for name, group in cfg.observations.items():
        group.enable_corruption = name == "student"  # the student as on the robot
    cfg.events.pop("push_robot", None)
    if task == "dog":
        cfg.commands["motion"].pose_range = {}
        cfg.commands["motion"].debug_vis = False
        for name in DOG_TRACKING_TERMINATIONS:
            cfg.terminations.pop(name)
        cfg.terminations["fell_over"] = FELL_OVER
    else:
        cfg.events["reset_base"].params["pose_range"] = {}
    cfg.curriculum.clear()
    cfg.terminations.pop("out_of_terrain_bounds", None)
    twist = cfg.commands[COMMAND]
    twist.rel_standing_envs = 0.0
    # Straight ahead: no heading target (the rough tasks turn robots toward a random one).
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_forward_envs = 0.0
    twist.resampling_time_range = (1.0e6, 1.0e6)
    twist.ranges.lin_vel_x = (speed, speed)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


def place_on_tile(env: ManagerBasedRlEnv, terrain_type: str, row: int) -> None:
    """Move env 0 to the centre of a terrain tile, facing +x, standing at home height."""
    terrain = env.scene.terrain
    col = list(env.cfg.scene.terrain.terrain_generator.sub_terrains).index(terrain_type)
    terrain.terrain_levels[0] = row
    terrain.terrain_types[0] = col
    terrain.env_origins[0] = terrain.terrain_origins[row, col]
    env.reset()
    pose = torch.zeros(1, 7)
    # Hill tiles are not level at their origin: start above the highest ground nearby.
    lift = 0.01
    if terrain_type == "hills":
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        data.qpos[:] = model.qpos0
        data.qpos[2] = 100.0  # robot out of the rays' way (its free joint comes first)
        mujoco.mj_forward(model, data)
        xy = terrain.env_origins[0, :2].numpy()
        tops = []
        for dx in (-0.3, 0.0, 0.3):
            for dy in (-0.2, 0.0, 0.2):
                geom = np.zeros(1, dtype=np.int32)
                d = mujoco.mj_ray(model, data, np.array([xy[0] + dx, xy[1] + dy, 5.0]), np.array([0.0, 0.0, -1.0]),
                                  None, 1, -1, geom)
                if d >= 0:
                    tops.append(5.0 - d)
        lift = max(tops) - float(terrain.env_origins[0, 2]) + 0.03
    pose[0, :3] = terrain.env_origins[0] + torch.tensor([0.0, 0.0, HOME_BASE_QPOS[2] + lift])
    pose[0, 3] = 1.0
    env.scene["robot"].write_root_link_pose_to_sim(pose, env_ids=torch.tensor([0]))
    env.scene["robot"].write_root_link_velocity_to_sim(torch.zeros(1, 6), env_ids=torch.tensor([0]))  # start at rest


class Frames:
    """3D view (free camera following the base) beside the live height map."""

    def __init__(self, env: ManagerBasedRlEnv, group: str):
        self.env = env
        self.scan = scan_slice(env, group)
        self.model = env.sim.mj_model
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, WIDTH)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, HEIGHT)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.8, 215.0, -22.0
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 1, 1, 1, 0, 0]  # the primitive robot is group 3
        self.option.sitegroup[:] = 0
        nx, ny = contract.height_scan_shape()
        self.nx, self.ny = nx, ny
        self.fig, self.ax = plt.subplots(figsize=(WIDTH / 100 * 0.75, HEIGHT / 100), dpi=100)
        x0, x1 = contract.HEIGHT_SCAN_X_RANGE_M
        y0, y1 = contract.HEIGHT_SCAN_Y_RANGE_M
        half = contract.HEIGHT_SCAN_RESOLUTION_M / 2
        self.image = self.ax.imshow(
            np.zeros((ny, nx)), origin="lower", cmap="terrain", vmin=-15, vmax=20,
            extent=[x0 - half, x1 + half, y0 - half, y1 + half],
        )
        self.ax.add_patch(plt.Rectangle((-0.32, -0.10), 0.66, 0.20, fill=False, lw=1.5, ec="k"))
        self.ax.plot(0.315, -0.005, "s", color="tab:blue", ms=6)
        self.ax.set_xlabel("x, forward (m)")
        self.ax.set_ylabel("y, left (m)")
        self.fig.colorbar(self.image, ax=self.ax, fraction=0.03, pad=0.02, label="terrain height (cm)")
        self.title = self.ax.set_title("")
        self.fig.tight_layout()

    def __call__(self, actor_obs: torch.Tensor, caption: str) -> np.ndarray:
        sim = self.env.sim
        self.data.qpos[:] = sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(self.model, self.data)
        base = self.env.scene["robot"].data.root_link_pos_w[0].numpy()
        self.camera.lookat[:] = base + np.array([0.3, 0.0, -0.1])
        self.renderer.update_scene(self.data, self.camera, self.option)
        view = self.renderer.render()

        scan = actor_obs[self.scan].reshape(self.ny, self.nx).numpy()
        self.image.set_data(-scan * 100.0)  # base_z - terrain_z - offset -> terrain height
        self.title.set_text(caption)
        self.fig.canvas.draw()
        panel = np.asarray(self.fig.canvas.buffer_rgba())[..., :3]
        return np.concatenate((view, panel), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--clips", nargs="+", default=["stairs_up:2", "obstacles:3", "random_rough:5"])
    parser.add_argument("--speed", type=float, default=0.4, help="forward command, m/s")
    parser.add_argument("--seconds", type=float, default=7.0, help="length of each clip")
    parser.add_argument("--out", default="walk.mp4")
    parser.add_argument("--task", choices=sorted(TASKS), default="teacher", help="task the checkpoint was trained with")
    args = parser.parse_args()

    env = build_env(args.speed, args.seconds, args.task)
    if args.task == "dog":
        agent_cfg = go1_dog_ppo_cfg(experiment_name="testudog_dog_warm_start_rough", max_iterations=1)
    else:
        agent_cfg = testudog_velocity_ppo_cfg(experiment_name="testudog_rough_teacher")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if args.task == "student":
        from testudog.rl.mjlab.evaluate import StudentPolicy

        env.observation_manager.get_term_cfg("student", "height_scan").func.strength = 1.0
        policy = StudentPolicy(args.checkpoint, wrapped.get_observations(), "cpu")
        group = "student"  # the panel shows the noisy, delayed map the student sees
    else:
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cpu")
        runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
        policy = runner.get_inference_policy(device="cpu")
        group = "actor"
    frames = Frames(env, group)
    step_name = args.checkpoint.rsplit("/", 1)[-1].removesuffix(".pt")

    with imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8) as video:
        for clip in args.clips:
            terrain_type, row = clip.split(":")
            place_on_tile(env, terrain_type, int(row))
            obs = wrapped.get_observations()
            if hasattr(policy, "reset"):
                policy.reset()
            steps = int(args.seconds / env.step_dt)
            for i in range(steps):
                with torch.no_grad():
                    obs, _, dones, _ = wrapped.step(policy(obs))
                if bool(dones[0]):
                    print(f"{clip}: episode ended at {i * env.step_dt:.1f} s")
                    break
                if i % round(1.0 / (env.step_dt * FPS)) == 0:
                    caption = f"{terrain_type.replace('_', ' ')}, row {row} | {step_name} | {args.speed} m/s"
                    video.append_data(frames(obs[group][0], caption))
            print(f"{clip}: done")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
