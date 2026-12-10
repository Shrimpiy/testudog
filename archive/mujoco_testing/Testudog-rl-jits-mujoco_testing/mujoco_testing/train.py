"""Training script for the Barkour quadruped locomotion policy.

Trains a PPO policy using Brax with MJX backend and domain randomization.
Saves checkpoints during training and the final model to disk. Displays
a live-updating reward plot and a tqdm progress bar.

Usage:
    python train.py
    python train.py --num_timesteps 50_000_000 --num_evals 5
"""

import argparse
import functools
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
from etils import epath
from flax.training import orbax_utils
from orbax import checkpoint as ocp
from tqdm import tqdm

from brax import envs
from brax.training.agents.ppo import train as ppo
from brax.io import model

from barkour_env import (
    ENV_NAME,
    domain_randomize,
    make_networks_factory,
    register_environment,
)

load_dotenv()

np.set_printoptions(precision=3, suppress=True, linewidth=100)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a quadruped locomotion policy with PPO."
    )
    parser.add_argument(
        "--num_timesteps",
        type=int,
        default=100_000_000,
        help="Total number of environment timesteps (default: 100M).",
    )
    parser.add_argument(
        "--num_evals",
        type=int,
        default=10,
        help="Number of evaluation rounds during training (default: 10).",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=8192,
        help="Number of parallel environments (default: 8192).",
    )
    parser.add_argument(
        "--episode_length",
        type=int,
        default=1000,
        help="Maximum episode length (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="output/model",
        help="Path to save the final trained model.",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="output/ckpts",
        help="Directory for intermediate checkpoints.",
    )
    parser.add_argument(
        "--plot_path",
        type=str,
        default="output/training_reward.png",
        help="Path to save the training reward plot.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Register environment
    register_environment()

    # Ensure output directories exist
    Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.plot_path).parent.mkdir(parents=True, exist_ok=True)

    # Checkpoint directory (orbax requires absolute paths)
    ckpt_path = epath.Path(os.path.abspath(args.ckpt_dir))
    ckpt_path.mkdir(parents=True, exist_ok=True)

    def policy_params_fn(current_step, make_policy, params):
        """Save checkpoint at each evaluation."""
        orbax_checkpointer = ocp.PyTreeCheckpointer()
        save_args = orbax_utils.save_args_from_target(params)
        path = ckpt_path / f"{current_step}"
        orbax_checkpointer.save(path, params, force=True, save_args=save_args)

    train_fn = functools.partial(
        ppo.train,
        num_timesteps=args.num_timesteps,
        num_evals=args.num_evals,
        reward_scaling=1,
        episode_length=args.episode_length,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3.0e-4,
        entropy_cost=1e-2,
        num_envs=args.num_envs,
        batch_size=256,
        network_factory=make_networks_factory(),
        randomization_fn=domain_randomize,
        policy_params_fn=policy_params_fn,
        seed=args.seed,
    )

    # Progress tracking state
    x_data = []
    y_data = []
    ydataerr = []
    times = [datetime.now()]
    last_step = [0]  # mutable container so the closure can track previous step

    # Set up the matplotlib figure once
    fig, ax = plt.subplots(figsize=(10, 6))

    # Create fresh environments for training
    env = envs.get_environment(ENV_NAME)
    eval_env = envs.get_environment(ENV_NAME)

    print(
        f"Starting training: {args.num_timesteps:,} timesteps, "
        f"{args.num_evals} evals, {args.num_envs} parallel envs"
    )
    print(f"Checkpoints: {os.path.abspath(args.ckpt_dir)}")
    print(f"Model path:  {os.path.abspath(args.model_path)}")
    print(f"Reward plot: {os.path.abspath(args.plot_path)}")
    print()

    # Create the tqdm progress bar after the info prints so it appears cleanly
    pbar = tqdm(
        total=args.num_timesteps,
        desc="Training",
        unit="steps",
        unit_scale=True,
    )

    def progress(num_steps, metrics):
        """Callback invoked by Brax PPO at each evaluation."""
        times.append(datetime.now())
        x_data.append(num_steps)
        y_data.append(metrics["eval/episode_reward"])
        ydataerr.append(metrics["eval/episode_reward_std"])

        # Advance the progress bar by the delta since last callback
        delta = num_steps - last_step[0]
        last_step[0] = num_steps
        if delta > 0:
            pbar.update(delta)

        # Update the plot -- clear and redraw to avoid stacking
        ax.clear()
        ax.set_xlim(0, args.num_timesteps * 1.25)
        ax.set_xlabel("# environment steps")
        ax.set_ylabel("reward per episode")
        ax.set_title(
            f"Step {num_steps:,} | Reward: {y_data[-1]:.3f} +/- {ydataerr[-1]:.3f}"
        )
        ax.errorbar(x_data, y_data, yerr=ydataerr, fmt="-o", capsize=3, markersize=4)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot_path, dpi=150)

        # Print eval summary below the progress bar
        elapsed = times[-1] - times[0]
        tqdm.write(
            f"  Eval @ step {num_steps:>12,} | "
            f"reward = {y_data[-1]:8.3f} +/- {ydataerr[-1]:.3f} | "
            f"elapsed = {elapsed} | "
            f"plot -> {args.plot_path}"
        )

    make_inference_fn, params, _ = train_fn(
        environment=env, progress_fn=progress, eval_env=eval_env
    )

    # Ensure bar reaches 100% and close it
    pbar.update(args.num_timesteps - last_step[0])
    pbar.close()
    plt.close(fig)

    # Print timing summary
    print()
    print(f"Time to JIT:   {times[1] - times[0]}")
    print(f"Time to train: {times[-1] - times[1]}")
    print(f"Total time:    {times[-1] - times[0]}")

    # Save final model
    model.save_params(args.model_path, params)
    print(f"\nModel saved to: {os.path.abspath(args.model_path)}")
    print(f"Reward plot saved to: {os.path.abspath(args.plot_path)}")


if __name__ == "__main__":
    main()
