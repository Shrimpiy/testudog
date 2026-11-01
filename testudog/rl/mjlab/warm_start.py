"""Turn a stage-1 dog tracking checkpoint into the starting point for a task policy.

    python -m testudog.rl.mjlab.warm_start model_9999.pt runs/go1_dog_warm_start_velocity/warmstart/model_0.pt

The task env (``tracking_go1.go1_dog_warm_start_velocity_env_cfg``) gives the actor and
critic the stage-1 inputs in the same order plus the task's own inputs at the end (the
3-value velocity command). This widens the first layer of both networks to take them:

- first-layer weight columns for the new inputs: zero, so they have no effect yet;
- observation normalizer for the new inputs: mean 0, std 1 (rsl_rl keeps updating it);
- Adam moments for the widened weights: zero for the new columns, kept for the rest;
- iteration counter reset to 0.

So at iteration 0 the task policy produces exactly the tracking policy's actions, and
PPO learns from there how to use the command. Then train with

    python -m testudog.rl.mjlab.train Testudog-Go1-DogWarmStart-Velocity \
        --agent.resume True --agent.load-run warmstart --agent.load-checkpoint model_0.pt \
        --env.commands.motion.motion-file data/motions/go1_dog_trot.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

TASK_INPUTS = 3  # velocity command: vx, vy, yaw rate


def widen(checkpoint: dict, extra: int, critic_extra: int | None = None) -> dict:
    """Append zero-weight inputs to the actor (``extra``) and critic (``critic_extra``,
    default ``extra``) of a rsl_rl checkpoint, in place."""
    old_shapes = {}
    extras = {"actor_state_dict": extra, "critic_state_dict": extra if critic_extra is None else critic_extra}
    for part, extra in extras.items():
        sd = checkpoint[part]
        w = sd["mlp.0.weight"]
        old_shapes[part] = tuple(w.shape)
        sd["mlp.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], extra)], dim=1)
        for key, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
            sd[key] = torch.cat([sd[key], sd[key].new_full((1, extra), fill)], dim=1)

    # Adam moments live under the optimizer's flat parameter indices; match by shape.
    # Actor and critic first layers have the same shape, so with different widths the
    # moments cannot be told apart: drop them (Adam rebuilds them in a few steps).
    widths = {shape: extras[part] for part, shape in old_shapes.items()}
    if len(set(extras.values())) > 1 and len(widths) < len(old_shapes):
        checkpoint["optimizer_state_dict"]["state"] = {}
    for state in checkpoint["optimizer_state_dict"]["state"].values():
        for key in ("exp_avg", "exp_avg_sq"):
            m = state.get(key)
            if m is not None and m.dim() == 2 and tuple(m.shape) in widths:
                state[key] = torch.cat([m, m.new_zeros(m.shape[0], widths[tuple(m.shape)])], dim=1)

    checkpoint["iter"] = 0
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="stage-1 tracking checkpoint")
    parser.add_argument("out", help="where to write the widened checkpoint")
    parser.add_argument("--extra", type=int, default=TASK_INPUTS, help="number of task inputs appended")
    parser.add_argument("--critic-extra", type=int, help="inputs appended to the critic (default: --extra)")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    before = checkpoint["actor_state_dict"]["mlp.0.weight"].shape[1]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(widen(checkpoint, args.extra, args.critic_extra), args.out)
    after = checkpoint["actor_state_dict"]["mlp.0.weight"].shape[1]
    critic = checkpoint["critic_state_dict"]["mlp.0.weight"].shape[1]
    print(f"wrote {args.out}; actor inputs {before} -> {after}, critic inputs -> {critic}")


if __name__ == "__main__":
    main()
