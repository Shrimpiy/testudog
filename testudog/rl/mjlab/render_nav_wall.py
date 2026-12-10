"""Record the navigator walking to a goal behind a wall.

    python -m testudog.rl.mjlab.render_nav_wall runs/testudog_navigator_2026-11-08/model_999.pt \
        --walker runs/testudog_dog_hills_2026-11-08/model_14996.pt --out docs/media/testudog_nav_wall.mp4

The robot starts facing +x with the goal (green post) 3.2 m ahead and a 0.6 m wall in between,
too tall to step over. Each
scene ends at the goal, at a crash (body or upper leg against the wall, or a fall), or after
--seconds. Left: overview. Right: a camera following the robot, with the navigator's height map.
Runs on the CPU.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.terrains.primitive_terrains import make_plane
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from testudog.rl.mjlab import navigate as nav
from testudog.rl.mjlab.render_video import place_on_tile

FPS = 25
WIDTH, HEIGHT = 640, 480
TILE_M = 10.0  # room around the wall; the training tiles are 5 m
GOAL_AHEAD_M = 3.2
WALL_X_M = (1.1, 1.4)  # ahead of the start, 0.3 m thick
WALL_HEIGHT_M = 0.6
# (caption, wall extent across the path in metres, left to right is +y to -y)
SCENES = (
    ("Short wall, 1.6 m wide", (-0.8, 0.8)),
    ("Wall off to the left, gap on the right", (-0.3, 2.0)),
    ("Wide wall, 3 m", (-1.5, 1.5)),
    ("Very wide wall, 4.4 m", (-2.2, 2.2)),
)


@dataclass(kw_only=True)
class WallTerrainCfg(SubTerrainCfg):
    """Flat ground with one box-shaped wall. (A height-field wall crashes MuJoCo-Warp on the CPU.)"""

    wall_y: tuple[float, float]

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        ground = make_plane(body, self.size, 0.0, center_zero=False)[0]
        cx, cy = self.size[0] / 2, self.size[1] / 2
        wall = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[(WALL_X_M[1] - WALL_X_M[0]) / 2, (self.wall_y[1] - self.wall_y[0]) / 2, WALL_HEIGHT_M / 2],
            pos=[cx + sum(WALL_X_M) / 2, cy + sum(self.wall_y) / 2, WALL_HEIGHT_M / 2],
        )
        return TerrainOutput(
            origin=np.array([cx, cy, 0.0]),
            geometries=[TerrainGeometry(geom=ground, color=(0.5, 0.5, 0.5, 1.0)),
                        TerrainGeometry(geom=wall, color=(0.75, 0.35, 0.25, 1.0))],
        )


class Views:
    def __init__(self, env: ManagerBasedRlEnv):
        self.model = env.sim.mj_model
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, WIDTH)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, HEIGHT)
        self.model.vis.map.znear = 0.05 / self.model.stat.extent
        self.env = env
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 1, 1, 1, 0, 0]
        self.option.sitegroup[:] = 0
        self.font = ImageFont.load_default(size=17)
        self.trail: list[np.ndarray] = []

    def _camera(self, lookat, distance, azimuth, elevation):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        return camera

    def _marker(self, kind, size, pos, rgba):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.asarray(size, float), np.asarray(pos, float),
                            np.eye(3).flatten(), np.asarray(rgba, np.float32))
        scene.ngeom += 1

    def _render(self, camera, goal):
        self.renderer.update_scene(self.data, camera, self.option)
        self._marker(mujoco.mjtGeom.mjGEOM_CYLINDER, (0.06, 0.4, 0), (*goal, 0.4), (0.1, 0.9, 0.2, 1.0))
        self._marker(mujoco.mjtGeom.mjGEOM_CYLINDER, (nav.GOAL_RADIUS_M, 0.004, 0), (*goal, 0.004), (0.1, 0.9, 0.2, 0.35))
        for point in self.trail[::3]:
            self._marker(mujoco.mjtGeom.mjGEOM_SPHERE, (0.025, 0, 0), point, (1.0, 0.6, 0.0, 0.9))
        return Image.fromarray(self.renderer.render())

    def frame(self, centre, goal, scan, title, status):
        self.data.qpos[:] = self.env.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(self.model, self.data)
        base = self.data.qpos[:3].copy()
        self.trail.append(np.array([base[0], base[1], 0.03]))
        overview = self._camera(centre + np.array([1.4, 0.0, 0.0]), 6.5, 325.0, -50.0)
        follow = self._camera(base + np.array([0.0, 0.0, -0.1]), 2.8, 335.0, -30.0)
        left, right = self._render(overview, goal), self._render(follow, goal)
        # The navigator's 21 x 21 height map, ahead at the top: pale is low, dark is tall.
        side = 147
        tall = (-scan).clip(-0.2, 0.5)  # metres above the ground the walker expects
        image = (215 - tall * 400).clip(0, 255).astype(np.uint8)
        n = int(round(len(scan) ** 0.5))
        image = np.flipud(np.fliplr(image.reshape(n, n).T))  # rows: far ahead first; columns: left first
        tile = Image.fromarray(image).resize((side, side), Image.NEAREST).convert("RGB")
        right.paste(tile, (WIDTH - side - 8, 36))
        draw = ImageDraw.Draw(right)
        draw.rectangle((WIDTH - side - 8, 36 + side, WIDTH - 8, 36 + side + 16), fill=(0, 0, 0))
        draw.text((WIDTH - side - 8, 36 + side + 2), "navigator height map, ahead up", fill="white", font=ImageFont.load_default(size=12))
        for panel, text in ((left, f"Overview | {title}"), (right, "Following the robot")):
            d = ImageDraw.Draw(panel)
            d.rectangle((0, 0, WIDTH, 28), fill=(0, 0, 0))
            d.text((10, 5), text, fill="white", font=self.font)
        d = ImageDraw.Draw(left)
        d.rectangle((0, HEIGHT - 28, WIDTH, HEIGHT), fill=(0, 0, 0))
        d.text((10, HEIGHT - 23), status, fill="white", font=self.font)
        return np.concatenate((np.asarray(left), np.asarray(right)), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("navigator")
    parser.add_argument("--walker", required=True)
    parser.add_argument("--walker-task", default="dog_hills")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    variant = nav.checkpoint_variant(args.navigator)
    print("navigator", variant, flush=True)
    cfg = nav.navigator_env_cfg(args.walker_task, scan_size_m=variant["scan_size_m"])
    names = [f"wall_{i}" for i in range(len(SCENES))]
    walls = {name: WallTerrainCfg(proportion=1.0 / len(SCENES), wall_y=extent) for name, (_, extent) in zip(names, SCENES)}
    cfg.scene.terrain.terrain_generator = replace(
        cfg.scene.terrain.terrain_generator, sub_terrains=walls, curriculum=True,
        num_rows=1, num_cols=len(SCENES), size=(TILE_M, TILE_M), border_width=2.0,
    )
    cfg.scene.num_envs = 1
    cfg.episode_length_s = args.seconds + 10.0
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    nav_env = nav.NavigatorEnv(env, args.walker, "cpu")
    runner = MjlabOnPolicyRunner(nav_env, asdict(nav.navigator_ppo_cfg(1, memory=variant["memory"])), device="cpu")
    runner.load(args.navigator, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")

    fixed_goal = torch.zeros(1, 2)

    def keep_goal(ids: torch.Tensor) -> None:  # no new goals: one goal per scene
        nav_env.set_goals(ids, fixed_goal.expand(len(ids), 2).to(nav_env.device))

    nav_env._new_goals = keep_goal
    views = Views(env)
    state = {"frames": [], "frozen": False, "title": "", "centre": None, "t": 0}
    walker_step = env.step

    def step_and_capture(action):  # every second walker step is a 25 fps frame
        out = walker_step(action)
        state["t"] += 1
        terminated = bool(out[2][0])
        if state["frozen"] or terminated or bool(nav_env._crashed()[0]):
            state["frozen"] = True  # what comes next is the robot reset elsewhere
            return out
        if state["t"] % 2 == 0:
            _, distance = nav_env._goal_in_body()
            t = nav_env.twist[0]
            status = (f"t {state['t'] * env.step_dt:4.1f} s | command fwd {t[0]:+.2f} m/s, side {t[1]:+.2f}, "
                      f"turn {t[2]:+.2f} rad/s | goal {float(distance[0]):.1f} m")
            state["frames"].append(views.frame(state["centre"], fixed_goal[0].numpy(), nav_env._scan()[0].numpy(),
                                               state["title"], status))
        return out

    env.step = step_and_capture
    outcomes = {}
    with imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8) as video:
        for name, (title, _) in zip(names, SCENES):
            place_on_tile(env, name, 0)
            centre = env.scene.terrain.env_origins[0].numpy().astype(float)
            fixed_goal[:] = torch.tensor([centre[0] + GOAL_AHEAD_M, centre[1]])
            nav_env.twist.zero_()
            nav_env.last_action.zero_()
            nav_env.walker_obs = TensorDict(env.observation_manager.compute(), batch_size=[1])
            keep_goal(torch.tensor([0]))
            views.trail = []
            policy.reset()  # each scene starts with an empty memory
            state.update(frames=[], frozen=False, title=title, centre=centre, t=0)
            observations = nav_env.get_observations()
            outcome = "time up"
            for step in range(round(args.seconds / (env.step_dt * nav.WALKER_STEPS))):
                with torch.no_grad():
                    action = policy(observations)
                observations, reward, _, _ = nav_env.step(action)
                for frame in state["frames"]:
                    video.append_data(frame)
                state["frames"] = []
                seconds = (step + 1) * env.step_dt * nav.WALKER_STEPS
                if reward[0] > nav.GOAL_BONUS / 2:
                    outcome = f"reached the goal at {seconds:.1f} s"
                elif reward[0] < nav.CRASH_PENALTY / 2:
                    outcome = f"crashed into the wall or fell at {seconds:.1f} s"
                if outcome != "time up":
                    break
            if outcome.startswith("crashed"):
                last = frame  # the last frame before the reset
            else:
                last = views.frame(centre, fixed_goal[0].numpy(), nav_env._scan()[0].numpy(), title, "")
            banner = Image.fromarray(last)
            d = ImageDraw.Draw(banner)
            d.rectangle((0, HEIGHT - 28, WIDTH, HEIGHT), fill=(0, 0, 0))
            d.text((10, HEIGHT - 23), outcome.upper(), fill=(255, 220, 0), font=views.font)
            for _ in range(FPS * 2):
                video.append_data(np.asarray(banner))
            outcomes[title] = outcome
            print(f"{title}: {outcome}", flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
