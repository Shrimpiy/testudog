"""Record what a Testudog-DogReady policy is asked to do beside what it does.

    python -m testudog.rl.mjlab.render_target_vs_actual runs/testudog_dog_ready_2026-11-04/model_11997.pt \
        --out docs/media/testudog_target_vs_actual.mp4

Left: the clip frame the policy is following at that moment, played on flat ground. Right: the
simulated robot, with the same frame as a ghost at the robot's position, so the difference left
is in the legs. Motor delay and map noise are on, and the command moves at the onboard rate.
Runs on the CPU.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from testudog.control_law import HOME_JOINT_QPOS, JOINT_ORDER
from testudog.onboard.attitude import quat_inv, quat_mul, yaw_quat
from testudog.onboard.controller import TWIST_RATE
from testudog.rl.mjlab import evaluate
from testudog.rl.mjlab.render_video import place_on_tile
from testudog.rl.mjlab.tracking_go1 import go1_dog_ppo_cfg

FPS = 25  # every second 50 Hz control step
WIDTH, HEIGHT = 640, 480
GHOST_RGBA = (1.0, 0.2, 0.7, 0.45)
# (caption, terrain, row, ((seconds, forward command), ...))
SEGMENTS = (
    ("Flat ground", "flat", 0, ((2.0, 0.0), (6.0, 0.4), (2.5, 0.0), (5.0, 0.8), (2.5, 0.0))),
    ("Rough ground", "random_rough", 5, ((1.0, 0.0), (7.0, 0.4))),
    ("Stairs up", "stairs_up", 5, ((1.0, 0.0), (8.0, 0.4))),
)


class Views:
    def __init__(self, env):
        self.model = env.sim.mj_model
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, WIDTH)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, HEIGHT)
        self.model.vis.map.znear = 0.05 / self.model.stat.extent  # else the terrain's size cuts off the near leg
        self.env = env
        self.robot_data, self.target_data, self.ghost_data = (mujoco.MjData(self.model) for _ in range(3))
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.7, 215.0, -20.0
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 1, 1, 1, 0, 0]
        self.option.sitegroup[:] = 0
        self.font = ImageFont.load_default(size=17)
        self.base_body = self.model.body("robot/base").id

    def _render(self, data, lookat, ghost=False):
        self.camera.lookat[:] = lookat + np.array([0.0, 0.0, -0.08])
        self.renderer.update_scene(data, self.camera, self.option)
        if ghost:
            scene = self.renderer.scene
            first = scene.ngeom
            mujoco.mjv_addGeoms(self.model, self.ghost_data, self.option, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for i in range(first, scene.ngeom):
                scene.geoms[i].rgba[:] = GHOST_RGBA
                if self.model.geom_bodyid[scene.geoms[i].objid] == self.base_body:
                    scene.geoms[i].rgba[3] = 0.0  # it sits on the robot's base and only flickers
        return Image.fromarray(self.renderer.render())

    def frame(self, target_qpos, ghost_qpos, title, status):
        for data, qpos in ((self.target_data, target_qpos), (self.ghost_data, ghost_qpos)):
            data.qpos[:] = qpos
            mujoco.mj_forward(self.model, data)
        self.robot_data.qpos[:] = self.env.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(self.model, self.robot_data)
        left = self._render(self.target_data, target_qpos[:3])
        right = self._render(self.robot_data, self.robot_data.qpos[:3].copy(), ghost=True)
        for panel, text in ((left, f"TARGET: retargeted dog clip | {title}"), (right, "ACTUAL: simulated Testudog (pink ghost = target)")):
            draw = ImageDraw.Draw(panel)
            draw.rectangle((0, 0, WIDTH, 28), fill=(0, 0, 0))
            draw.text((10, 5), text, fill="white", font=self.font)
        draw = ImageDraw.Draw(right)
        draw.rectangle((0, HEIGHT - 28, WIDTH, HEIGHT), fill=(0, 0, 0))
        draw.text((10, HEIGHT - 23), status, fill="white", font=self.font)
        return np.concatenate((np.asarray(left), np.asarray(right)), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit-s", type=float, help="stop each segment early, for a quick look")
    args = parser.parse_args()

    types = list(evaluate.TASKS["dog_ready"](play=False).scene.terrain.terrain_generator.sub_terrains)
    env = evaluate.build_env("dog_ready", [(0, types.index("flat"))], 1, 0.4, 40.0, "cpu")
    agent = go1_dog_ppo_cfg(experiment_name="render", max_iterations=1)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device="cpu")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")

    robot = env.scene["robot"]
    motion, twist = env.command_manager.get_term("motion"), env.command_manager.get_term("twist")
    clip = motion.motion
    clip_q = clip.joint_pos.numpy()
    clip_pos, clip_quat = clip.body_pos_w[:, 0].numpy(), clip.body_quat_w[:, 0].numpy().astype(np.float64)
    names = list(robot.joint_names)
    home = torch.tensor([HOME_JOINT_QPOS[JOINT_ORDER.index(name)] for name in names])
    # The target walks along the flat column whichever way the clip was heading.
    heading = quat_inv(yaw_quat(clip_quat[motion.resume_frame]))
    w, z = heading[0], heading[3]
    turn = np.array([[1 - 2 * z * z, -2 * w * z], [2 * w * z, 1 - 2 * z * z]])
    flat_origin = env.scene.terrain.terrain_origins[0, types.index("flat")].numpy()
    views = Views(env)
    every = round(1.0 / (env.step_dt * FPS))
    errors = {}

    with imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8) as video:
        for title, terrain, row, phases in SEGMENTS:
            place_on_tile(env, terrain, row)
            robot.write_joint_state_to_sim(home[None], torch.zeros(1, 12), env_ids=torch.tensor([0]))
            obs = wrapped.get_observations()
            now, previous = 0.0, None
            target_xy = flat_origin[:2].copy()
            segment_errors = []
            for seconds, speed in phases:
                steps = int(min(seconds, args.limit_s or seconds) / env.step_dt)
                for step in range(steps):
                    now += min(max(speed - now, -TWIST_RATE * env.step_dt), TWIST_RATE * env.step_dt)
                    twist.vel_command_b[:] = torch.tensor([now, 0.0, 0.0])
                    twist.is_standing_env[:] = now == 0.0
                    with torch.no_grad():
                        obs, _, dones, extras = wrapped.step(policy(obs))
                    if bool(dones[0]) and not bool(extras.get("time_outs", dones * 0)[0]):
                        print(f"{title}: fell at {step * env.step_dt:.1f} s of a {speed} phase")
                    frame = int(motion.time_steps[0])
                    if previous is not None and frame == previous + 1:
                        target_xy = target_xy + turn @ (clip_pos[frame, :2] - clip_pos[previous, :2])
                    previous = frame
                    error = float(torch.sqrt(torch.mean((robot.data.joint_pos[0] - motion.motion.joint_pos[frame]) ** 2)))
                    segment_errors.append(error)
                    if step % every:
                        continue
                    tilt = quat_mul(quat_inv(yaw_quat(clip_quat[frame])), clip_quat[frame])
                    target = np.concatenate((target_xy, clip_pos[frame, 2:3] + flat_origin[2], tilt, clip_q[frame]))
                    base = robot.data.root_link_pos_w[0].numpy()
                    yaw = yaw_quat(robot.data.root_link_quat_w[0].numpy().astype(np.float64))
                    ghost = np.concatenate((base, quat_mul(yaw, tilt), clip_q[frame]))
                    state = "standing" if now == 0.0 else f"command {now:.2f} m/s"
                    speed_now = float(robot.data.root_link_lin_vel_b[0, 0])
                    status = f"{state} | measured {speed_now:+.2f} m/s | joint error {np.degrees(error):.1f} deg RMS"
                    video.append_data(views.frame(target, ghost, title, status))
            errors[title] = round(float(np.degrees(np.mean(segment_errors))), 1)
            print(title, "done")
    print("mean joint error (deg RMS)", errors)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
