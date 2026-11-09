"""Video: the navigation planner (testudog.nav) steering the Stage 2b student around a wall.

    python -m testudog.rl.mjlab.render_nav_video runs/testudog_student_ppo/model_2999.pt \
        --out docs/media/nav_wall.mp4

One flat tile with a wall too tall to climb (50 cm; the base is 35 cm up) across
the way to the goal, open at one end. Clip 1: the planner drives. Clip 2, for
comparison: straight at the goal, no planner. Left, a camera following the
robot; right, what the planner knows: ground it has seen (within 2.5 m of where
the robot has been, as in nav_course), blocked cells in red, the planned path and
the goal. The student walks with its full L2 map noise. Runs on the CPU.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput  # noqa: E402
from mjlab.terrains.utils import make_plane  # noqa: E402

from testudog.control_law import HOME_BASE_QPOS  # noqa: E402
from testudog.nav.controller import NavController  # noqa: E402
from testudog.nav.costmap import traversability  # noqa: E402
from testudog.nav.follower import FollowParams, follow  # noqa: E402
from testudog.rl.mjlab import evaluate as ev  # noqa: E402
from testudog.rl.mjlab.env_cfg import COMMAND  # noqa: E402
from testudog.rl.mjlab.env_cfg_rough import TILE_SIZE_M  # noqa: E402
from testudog.rl.mjlab.env_cfg_student import testudog_student_env_cfg  # noqa: E402
from testudog.rl.mjlab.nav_course import COMMAND_PERIOD_S, RES, terrain_heights  # noqa: E402

FPS = 25  # every second 50 Hz control step
VIEW_W, VIEW_H = 720, 540
START = (-1.9, 0.0)  # tile-local, m
GOAL = (1.9, 0.0)
SENSE_RADIUS_M = 2.5


@dataclass(kw_only=True)
class WallTerrainCfg(SubTerrainCfg):
    """Flat floor and one wall across x = wall_x, from y = wall_y[0] to wall_y[1] (tile-local)."""

    wall_x: float = 0.6  # off the tile centre, where mjlab resets the robot
    wall_y: tuple[float, float] = (-2.5, 1.1)
    wall_height: float = 0.5
    wall_thickness: float = 0.15

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        del difficulty, rng
        body = spec.body("terrain")
        floor = make_plane(body, self.size, 0.0, center_zero=False)[0]
        y0, y1 = self.wall_y
        wall = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.wall_thickness / 2, (y1 - y0) / 2, self.wall_height / 2),
            pos=(self.size[0] / 2 + self.wall_x, self.size[1] / 2 + (y0 + y1) / 2, self.wall_height / 2),
        )
        return TerrainOutput(
            origin=np.array((self.size[0] / 2, self.size[1] / 2, 0.0)),
            geometries=[TerrainGeometry(geom=floor, color=(0.55, 0.55, 0.55, 1.0)),
                        TerrainGeometry(geom=wall, color=(0.78, 0.36, 0.26, 1.0))],
        )


def wall_env_cfg(play: bool = False):
    cfg = testudog_student_env_cfg(play=False)
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains = {"wall": WallTerrainCfg(proportion=1.0)}
    gen.num_rows, gen.num_cols = 1, 1
    gen.curriculum = True
    gen.border_width = 5.0
    return cfg


class Frames:
    """Camera view beside the planner's map."""

    def __init__(self, env, origin, n):
        self.env = env
        self.model = env.sim.mj_model
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, VIEW_W)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, VIEW_H)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, VIEW_H, VIEW_W)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 3.2, 200.0, -40.0
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 1, 1, 1, 0, 0]
        self.option.sitegroup[:] = 0
        self.origin = np.asarray(origin)
        half = TILE_SIZE_M / 2
        ext = [-half - RES / 2, half + RES / 2, -half - RES / 2, half + RES / 2]
        self.fig, self.ax = plt.subplots(figsize=(VIEW_H / 100, VIEW_H / 100), dpi=100)
        self.image = self.ax.imshow(np.zeros((n, n, 3)), origin="lower", extent=ext)
        (self.path_line,) = self.ax.plot([], [], "-", color="tab:blue", lw=2, label="planned path")
        (self.trail,) = self.ax.plot([], [], ":", color="k", lw=1.2, label="walked")
        self.robot = self.ax.quiver([0], [0], [1], [0], color="tab:blue", scale=12, width=0.012)
        self.ax.plot(*GOAL, "*", color="gold", ms=18, mec="k", label="goal")
        w = WallTerrainCfg(proportion=1.0)
        self.ax.add_patch(plt.Rectangle((w.wall_x - w.wall_thickness / 2, w.wall_y[0]), w.wall_thickness,
                                        w.wall_y[1] - w.wall_y[0], fill=False, ec="k", lw=1.5, label="wall"))
        self.ax.add_patch(plt.Rectangle((0, 0), 0, 0, color=(0.85, 0.25, 0.2), label="blocked (wall + clearance)"))
        self.ax.set_xlabel("x (m)")
        self.ax.set_ylabel("y (m)")
        self.ax.legend(loc="lower left", fontsize=8)
        self.title = self.ax.set_title("")
        self.fig.tight_layout()
        self.xs, self.ys = [], []

    def reset_trail(self):
        self.xs, self.ys = [], []

    def __call__(self, cost_known, path_xy, xy, yaw, caption):
        self.data.qpos[:] = self.env.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(self.model, self.data)
        base = self.env.scene["robot"].data.root_link_pos_w[0].cpu().numpy()
        self.camera.lookat[:] = base + np.array([0.6, 0.0, -0.15])
        self.renderer.update_scene(self.data, self.camera, self.option)
        view = self.renderer.render()

        rgb = np.full(cost_known.shape + (3,), 0.82)  # unknown: grey
        known = ~np.isnan(cost_known)
        free = known & np.isfinite(cost_known)
        shade = np.clip((np.nan_to_num(cost_known, nan=1.0, posinf=1.0) - 1.0) / 6.0, 0.0, 1.0)
        rgb[free] = (1.0 - 0.45 * shade[free])[:, None] * np.array([1.0, 1.0, 1.0])
        rgb[known & np.isinf(cost_known)] = (0.85, 0.25, 0.2)
        self.image.set_data(np.transpose(rgb, (1, 0, 2)))  # [i=x, j=y] -> rows y, columns x
        local = xy - self.origin - TILE_SIZE_M / 2
        self.xs.append(local[0])
        self.ys.append(local[1])
        self.trail.set_data(self.xs, self.ys)
        if path_xy is not None:
            p = path_xy - self.origin - TILE_SIZE_M / 2
            self.path_line.set_data(np.r_[local[0], p[:, 0]], np.r_[local[1], p[:, 1]])
        else:
            self.path_line.set_data([], [])
        self.robot.set_offsets([local])
        self.robot.set_UVC([math.cos(yaw)], [math.sin(yaw)])
        self.title.set_text(caption)
        self.fig.canvas.draw()
        panel = np.asarray(self.fig.canvas.buffer_rgba())[..., :3]
        return np.concatenate((view, panel), axis=1)


def run_clip(env, wrapped, policy, frames, video, h, origin, mode, seconds, rng):
    robot = env.scene["robot"]
    half = TILE_SIZE_M / 2
    n = h.shape[0]
    start = origin + half + np.array(START)
    goal = origin + half + np.array(GOAL)
    ev.place_on_tiles(env, [(0, 0)], 1, 0)
    pose = torch.zeros(1, 7)
    pose[0, :3] = torch.tensor([start[0], start[1], HOME_BASE_QPOS[2] + 0.02])
    pose[0, 3] = 1.0  # facing +x, at the wall
    robot.write_root_link_pose_to_sim(pose, env_ids=torch.tensor([0]))
    robot.write_root_link_velocity_to_sim(torch.zeros(1, 6), env_ids=torch.tensor([0]))
    policy.reset()
    # One standing step, so the robot's state reads the new pose (until a step it
    # still reports the tile centre, where the reset put it).
    env.command_manager.get_term(COMMAND).vel_command_b[0] = 0.0
    with torch.no_grad():
        obs, _, _, _ = wrapped.step(policy(wrapped.get_observations()))
    frames.reset_trail()

    noisy = h + rng.normal(0.0, 0.01, h.shape)
    seen = np.zeros(h.shape, dtype=bool)
    gi, gj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ctrl = NavController(RES, tuple(origin), tuple(goal))
    command = env.command_manager.get_term(COMMAND)
    every = round(COMMAND_PERIOD_S / env.step_dt)
    cmd = (0.0, 0.0)
    cost_known = np.full(h.shape, np.nan)
    label = "planner" if mode == "plan" else "straight at the goal (no planner)"
    for k in range(int(seconds / env.step_dt)):
        xy = robot.data.root_link_pos_w[0, :2].cpu().numpy()
        yaw = float(robot.data.heading_w[0])
        if k % every == 0:
            ci, cj = (xy - origin) / RES
            seen |= (gi - ci) ** 2 + (gj - cj) ** 2 <= (SENSE_RADIUS_M / RES) ** 2
            known = np.where(seen, noisy, np.nan)
            cost_known = np.where(seen, traversability(known, RES), np.nan)
            if mode == "plan":
                cmd = ctrl.step(known, xy, yaw, COMMAND_PERIOD_S)
                done = ctrl.status == "reached"
            else:
                v, w, done = follow(np.array([goal]), xy, yaw, FollowParams())
                cmd = (v, w)
            if done:
                cmd = (0.0, 0.0)
        command.vel_command_b[0, 0] = cmd[0]
        command.vel_command_b[0, 1] = 0.0
        command.vel_command_b[0, 2] = cmd[1]
        with torch.no_grad():
            obs, _, dones, _ = wrapped.step(policy(obs))
        if k % 2 == 0:
            dist = np.linalg.norm(goal - xy)
            path = ctrl.path_xy if mode == "plan" else np.array([goal])
            caption = f"{label}   t = {k * env.step_dt:4.1f} s   {dist:.2f} m to goal   cmd {cmd[0]:.2f} m/s, {cmd[1]:+.2f} rad/s"
            video.append_data(frames(cost_known, path, xy, yaw, caption))
        if bool(dones[0]):
            print(f"{mode}: episode ended (fell) at {k * env.step_dt:.1f} s")
            for _ in range(FPS):
                video.append_data(frames(cost_known, None, xy, yaw, f"{label}: fell at {k * env.step_dt:.1f} s"))
            return
        if np.linalg.norm(goal - xy) < FollowParams().goal_tolerance_m:
            print(f"{mode}: reached the goal at {k * env.step_dt:.1f} s")
            for _ in range(FPS):
                video.append_data(frames(cost_known, None, xy, yaw, f"{label}: reached the goal at {k * env.step_dt:.1f} s"))
            return
    print(f"{mode}: did not reach the goal in {seconds:.0f} s, {np.linalg.norm(goal - xy):.2f} m short")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--modes", nargs="+", default=["plan", "straight"], choices=["plan", "straight"])
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--out", default="docs/media/nav_wall.mp4")
    args = parser.parse_args()

    ev.TASKS["navwall"] = wall_env_cfg
    env = ev.build_env("navwall", [(0, 0)], 1, 0.0, args.seconds, "cpu")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    env.observation_manager.get_term_cfg("student", "height_scan").func.strength = 1.0
    policy = ev.StudentPolicy(args.checkpoint, wrapped.get_observations(), "cpu")
    centre = env.scene.terrain.terrain_origins[0, 0].cpu().numpy()
    origin = centre[:2] - TILE_SIZE_M / 2
    n = round(TILE_SIZE_M / RES) + 1
    h = terrain_heights(env, origin, n)
    frames = Frames(env, origin, n)
    rng = np.random.default_rng(0)
    with imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8) as video:
        for mode in args.modes:
            run_clip(env, wrapped, policy, frames, video, h, origin, mode, args.seconds, rng)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
