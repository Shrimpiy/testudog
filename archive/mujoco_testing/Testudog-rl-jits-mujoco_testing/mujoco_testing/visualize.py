"""Visualization script for the trained quadruped policy.

Loads a trained model checkpoint, runs a rollout with the specified
velocity commands, and renders an MP4 video of the robot walking.

Usage:
    python visualize.py
    python visualize.py --x_vel 1.0 --y_vel 0.0 --ang_vel 0.0 --video_length 10.0
    python visualize.py --model_path /tmp/mjx_brax_quadruped_policy --output video.mp4
"""

import argparse

import jax
from jax import numpy as jp
import mediapy as media
import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

from brax import envs
from brax.io import model

from barkour_env import ENV_NAME, register_environment

load_dotenv()

np.set_printoptions(precision=3, suppress=True, linewidth=100)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a video of the trained quadruped policy."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="output/model",
        help="Path to the saved model parameters.",
    )
    parser.add_argument(
        "--x_vel",
        type=float,
        default=0.5,
        help="Commanded x velocity in m/s (default: 0.5).",
    )
    parser.add_argument(
        "--y_vel",
        type=float,
        default=0.5,
        help="Commanded y velocity in m/s (default: 0.5).",
    )
    parser.add_argument(
        "--ang_vel",
        type=float,
        default=0.3,
        help="Commanded angular (yaw) velocity in rad/s (default: 0.3).",
    )
    parser.add_argument(
        "--video_length",
        type=float,
        default=10.0,
        help="Video duration in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--render_every",
        type=int,
        default=2,
        help="Render every Nth simulation step (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="quadruped_rollout.mp4",
        help="Output video file path (default: quadruped_rollout.mp4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=320,
        help="Video frame width in pixels (default: 320, max 480 unless model XML is modified).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=240,
        help="Video frame height in pixels (default: 240, max 480 unless model XML is modified).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Register and get the environment
    register_environment()
    eval_env = envs.get_environment(ENV_NAME)

    # Compute the number of simulation steps from video duration
    # The environment runs at dt seconds per step; we want video_length seconds
    n_steps = int(args.video_length / eval_env.dt)

    print(f"Loading model from: {args.model_path}")
    params = model.load_params(args.model_path)

    # Build inference function
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.acme import running_statistics
    from barkour_env import make_networks_factory

    network_factory = make_networks_factory()
    env_for_network = envs.get_environment(ENV_NAME)
    ppo_network = network_factory(
        env_for_network.observation_size,
        env_for_network.action_size,
        preprocess_observations_fn=running_statistics.normalize,
    )
    make_inference_fn = ppo_networks.make_inference_fn(ppo_network)
    inference_fn = make_inference_fn(params)
    jit_inference_fn = jax.jit(inference_fn)

    jit_reset = jax.jit(eval_env.reset)
    jit_step = jax.jit(eval_env.step)

    # Build command vector
    the_command = jp.array([args.x_vel, args.y_vel, args.ang_vel])

    print(f"Command: x_vel={args.x_vel}, y_vel={args.y_vel}, ang_vel={args.ang_vel}")
    print(
        f"Video length: {args.video_length}s ({n_steps} simulation steps @ dt={eval_env.dt:.4f}s)"
    )
    print(
        f"Rendering every {args.render_every} steps -> ~{n_steps // args.render_every} frames"
    )
    print()

    # Initialize state
    rng = jax.random.PRNGKey(args.seed)
    state = jit_reset(rng)
    state.info["command"] = the_command
    rollout = [state.pipeline_state]

    # Run the rollout with progress bar, stopping early if episode terminates
    print("Running simulation...")
    steps_taken = 0
    for i in tqdm(range(n_steps), desc="Rollout", unit="step"):
        act_rng, rng = jax.random.split(rng)
        ctrl, _ = jit_inference_fn(state.obs, act_rng)
        state = jit_step(state, ctrl)
        steps_taken += 1
        rollout.append(state.pipeline_state)

        # Stop if the episode terminated (robot fell over, joint limits, etc.)
        # Transfer the JAX scalar to host to use in Python control flow.
        if state.done.item() > 0.5:
            print(
                f"\nEpisode terminated at step {steps_taken}/{n_steps} "
                f"({steps_taken * eval_env.dt:.2f}s / {args.video_length:.1f}s)"
            )
            break

    actual_duration = steps_taken * eval_env.dt

    # Render frames
    print("Rendering frames...")
    frames = eval_env.render(
        rollout[:: args.render_every],
        camera="track",
        width=args.width,
        height=args.height,
    )

    # Calculate fps to match real-time playback
    fps = 1.0 / eval_env.dt / args.render_every

    # Save video
    print(f"Saving video to: {args.output}")
    media.write_video(args.output, frames, fps=fps)

    print(f"\nDone! Video saved: {args.output}")
    print(f"  Resolution: {args.width}x{args.height}")
    print(f"  FPS: {fps:.1f}")
    print(
        f"  Duration: {actual_duration:.2f}s"
        + (
            f" (terminated early, requested {args.video_length:.1f}s)"
            if steps_taken < n_steps
            else ""
        )
    )
    print(f"  Frames: {len(frames)}")


if __name__ == "__main__":
    main()
