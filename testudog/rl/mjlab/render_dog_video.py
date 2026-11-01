"""Record the Go1 dog-motion velocity policy (stage 2) following a fixed command sequence.

    python -m testudog.rl.mjlab.render_dog_video runs/go1_dog_warm_start_velocity_2026-10-30/model_4999.pt \
        --motion data/motions/go1_dog_trot.npz --out docs/media/go1_dog_velocity.mp4

Each segment holds one velocity command (vx, vy, yaw rate) for a few seconds; the
caption shows the command and the measured base velocity, and the mean measured
velocity of each segment (after a 1 s settle) is printed. Runs on the CPU; no
noise or pushes.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from testudog.rl.mjlab.tracking_go1 import go1_dog_ppo_cfg, go1_dog_warm_start_velocity_env_cfg

FPS = 30
WIDTH, HEIGHT = 720, 480
SETTLE_S = 1.0
# (name, vx m/s, vy m/s, yaw rate rad/s, seconds)
SEGMENTS = (
    ("slow forward", 0.3, 0.0, 0.0, 4.0),
    ("fast forward", 0.9, 0.0, 0.0, 4.0),
    ("forward + left turn", 0.5, 0.0, 0.5, 5.0),
    ("sideways left", 0.0, 0.3, 0.0, 4.0),
    ("backward", -0.3, 0.0, 0.0, 4.0),
)


def build_env(motion: str) -> ManagerBasedRlEnv:
    cfg = go1_dog_warm_start_velocity_env_cfg(motion, play=True)
    cfg.scene.num_envs = 1
    twist = cfg.commands["twist"]
    twist.resampling_time_range = (1.0e6, 1.0e6)
    twist.debug_vis = False
    cfg.commands["motion"].debug_vis = False
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--motion", required=True, help="the clip the policy was trained with")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env = build_env(args.motion)
    wrapped = RslRlVecEnvWrapper(env)
    agent_cfg = go1_dog_ppo_cfg("render", 1)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cpu")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")

    robot = env.scene["robot"]
    twist = env.command_manager.get_term("twist")
    model = env.sim.mj_model
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.6, 150.0, -15.0
    every = round(1.0 / (env.step_dt * FPS))

    obs = wrapped.get_observations()
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer, imageio.get_writer(
        args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8
    ) as video:
        for name, vx, vy, wz, seconds in SEGMENTS:
            command = torch.tensor([[vx, vy, wz]])
            measured = []
            for i in range(int(seconds / env.step_dt)):
                twist.vel_command_b[:] = command
                with torch.no_grad():
                    obs, _, dones, _ = wrapped.step(policy(obs))
                if bool(dones[0]):
                    print(f"{name}: episode ended (fell) at {i * env.step_dt:.1f} s")
                lin = robot.data.root_link_lin_vel_b[0].numpy()
                ang = robot.data.root_link_ang_vel_b[0].numpy()
                if i * env.step_dt >= SETTLE_S:
                    measured.append((lin[0], lin[1], ang[2]))
                if i % every == 0:
                    data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = robot.data.root_link_pos_w[0].numpy() + np.array([0.0, 0.0, -0.1])
                    renderer.update_scene(data, camera)
                    frame = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(frame)
                    draw.text((12, 10), f"{name}: command vx {vx:+.1f}  vy {vy:+.1f}  yaw {wz:+.1f}", fill="white")
                    draw.text((12, 28), f"measured   vx {lin[0]:+.2f}  vy {lin[1]:+.2f}  yaw {ang[2]:+.2f}", fill="white")
                    video.append_data(np.asarray(frame))
            m = np.mean(measured, axis=0)
            print(
                f"{name:20s} command ({vx:+.1f}, {vy:+.1f}, {wz:+.1f})  "
                f"measured ({m[0]:+.2f}, {m[1]:+.2f}, {m[2]:+.2f})"
            )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
