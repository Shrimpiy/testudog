"""Load a trained Testudog policy into an Isaac Lab env and drive its command.

Shared by scripts/isaaclab/evaluate_policy.py and teleop_dualsense.py. Mirrors
``isaaclab play`` for RSL-RL: the inference policy is the actor's mean action
(no exploration noise) with the training observation normalizer.
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from testudog.control_law import HOME_POSE, HOME_POSE_ENV, HOME_POSES, JOINT_ORDER
from testudog.lab.env_cfg import COMMAND


class _ParamsLoader(yaml.SafeLoader):
    """Reads Isaac Lab's params/env.yaml; python-specific tags load as None."""


_ParamsLoader.add_multi_constructor("", lambda loader, suffix, node: None)


def trained_home_pose(checkpoint: str) -> str | None:
    """Home pose a checkpoint was trained at, from the run's params/env.yaml.

    None when there is no params/env.yaml next to the checkpoint. Raises if the
    trained default joint positions match no entry of control_law.HOME_POSES.
    """
    params = Path(checkpoint).resolve().parent / "params" / "env.yaml"
    if not params.is_file():
        return None
    with params.open() as f:
        joint_pos = yaml.load(f, Loader=_ParamsLoader)["scene"]["robot"]["init_state"]["joint_pos"]
    trained = [joint_pos[name] for name in JOINT_ORDER]
    for name, pose in HOME_POSES.items():
        if all(abs(a - b) < 1e-5 for a, b in zip(trained, pose.joint_qpos)):
            return name
    raise ValueError(f"{params}: home joint positions {trained} match no pose in control_law.HOME_POSES")


def check_home_pose(checkpoint: str) -> None:
    """A policy acts around the home it was trained at: refuse to run it at another."""
    trained = trained_home_pose(checkpoint)
    if trained is not None and trained != HOME_POSE:
        raise RuntimeError(
            f"{checkpoint} was trained at the {trained!r} home pose, but this process uses {HOME_POSE!r}. "
            f"Set {HOME_POSE_ENV}={trained} (fish: `set -x {HOME_POSE_ENV} {trained}`; "
            f"bash: `export {HOME_POSE_ENV}={trained}`)."
        )


class Policy:
    """A checkpoint bound to a wrapped env; ``reload`` swaps checkpoints in place."""

    def __init__(self, env, agent_cfg, checkpoint: str):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = env.unwrapped.device  # policy next to the simulation
        self.env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        self.runner = create_rsl_rl_runner(self.env, agent_cfg)
        self.reload(checkpoint)

    def reload(self, checkpoint: str) -> None:
        check_home_pose(checkpoint)
        self.runner.load(checkpoint)
        self.act = self.runner.get_inference_policy(device=self.env.unwrapped.device)
        self.checkpoint = checkpoint


def hold_commands(env_cfg) -> None:
    """Commands stay what ``set_command`` writes: no resampling, no standing envs."""
    term = getattr(env_cfg.commands, COMMAND)
    term.resampling_time_range = (1.0e9, 1.0e9)
    term.rel_standing_envs = 0.0
    term.heading_command = False


def set_command(env, command: torch.Tensor) -> None:
    """Write (vx [m/s], vy [m/s, +left], wz [rad/s, +counter-clockwise]) in the base frame.

    ``command`` is (3,) for every env or (num_envs, 3).
    """
    term = env.unwrapped.command_manager.get_term(COMMAND)
    term.vel_command_b[:] = command.to(term.vel_command_b.device)
