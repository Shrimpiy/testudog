"""Goals reached and crashes per terrain type for a navigator, or for a scripted goal-seeker that
turns toward the goal and walks once facing it (the baseline a trained navigator has to beat).

    python -m testudog.rl.mjlab.evaluate_navigator <navigator model_N.pt | scripted> \
        --walker runs/testudog_dog_ready_2026-11-04/model_11997.pt --out nav_eval.json

Robots stand at tile centres (``--rows`` difficulty, ``--episodes`` robots per tile) and get
goals 1.5-4.5 m away for ``--seconds``; a crashed robot restarts on its tile.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner
from tensordict import TensorDict

from testudog.rl.mjlab import navigate as nav
from testudog.rl.mjlab.evaluate import place_on_tiles


def scripted(obs: torch.Tensor) -> torch.Tensor:
    angle = torch.atan2(obs[:, 1], obs[:, 0])
    yaw = (1.5 * angle / nav.YAW_MAX).clamp(-1, 1)
    speed = torch.where(angle.abs() < 0.5, torch.full_like(angle, 0.6), torch.full_like(angle, 0.05))
    low, high = nav.VX_RANGE
    return torch.stack(((speed - (low + high) / 2) / ((high - low) / 2), torch.zeros_like(angle), yaw), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("navigator", help="navigator checkpoint, or 'scripted'")
    parser.add_argument("--walker", required=True)
    parser.add_argument("--walker-task", default="dog_hills")
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 5, 9])
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out")
    args = parser.parse_args()

    # Map size and memory come from the checkpoint; every navigator is tested on the terrain with walls.
    variant = {"scan_size_m": nav.NAV_SCAN_SIZE_M, "memory": False}
    if args.navigator != "scripted":
        variant = nav.checkpoint_variant(args.navigator)
    print("navigator", variant, flush=True)
    cfg = nav.navigator_env_cfg(args.walker_task, by_type=True, scan_size_m=variant["scan_size_m"])
    types = list(cfg.scene.terrain.terrain_generator.sub_terrains)
    cells = [(row, col) for col in range(len(types)) for row in args.rows]
    cfg.scene.num_envs = len(cells) * args.episodes
    cfg.episode_length_s = args.seconds + 5.0
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    nav_env = nav.NavigatorEnv(env, args.walker, args.device)
    if args.navigator == "scripted":
        policy = lambda observations: scripted(observations["actor"])  # noqa: E731
    else:
        runner = MjlabOnPolicyRunner(nav_env, asdict(nav.navigator_ppo_cfg(1, memory=variant["memory"])), device=args.device)
        runner.load(args.navigator, load_cfg={"actor": True}, strict=True, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)

    place_on_tiles(env, cells, args.episodes, seed=0)
    nav_env.walker_obs = TensorDict(env.observation_manager.compute(), batch_size=[env.num_envs])
    nav_env.twist.zero_()
    nav_env.last_action.zero_()
    nav_env._new_goals(torch.arange(env.num_envs, device=nav_env.device))
    goals = torch.zeros(env.num_envs, device=nav_env.device)
    crashes = torch.zeros_like(goals)
    observations = nav_env.get_observations()
    for _ in range(round(args.seconds / (env.step_dt * nav.WALKER_STEPS))):
        with torch.no_grad():
            action = policy(observations)
        observations, reward, dones, _ = nav_env.step(action)
        if args.navigator != "scripted":
            policy.reset(dones.bool())  # a restarted robot starts with an empty memory
        goals += reward > nav.GOAL_BONUS / 2
        crashes += reward < nav.CRASH_PENALTY / 2

    minutes = args.seconds / 60
    results = {"navigator": args.navigator, **variant, "walker": args.walker, "rows": args.rows, "robots_per_tile": args.episodes,
               "seconds": args.seconds, "by_terrain": {}}
    print(f"{'terrain':12s} {'row':>4s} {'goals/min':>10s} {'crashes/min':>12s} {'goals per crash':>16s}")
    for col, name in enumerate(types):
        for row in args.rows:
            i = cells.index((row, col))
            sl = slice(i * args.episodes, (i + 1) * args.episodes)
            g, c = float(goals[sl].sum()), float(crashes[sl].sum())
            n = args.episodes * minutes
            results["by_terrain"][f"{name}:{row}"] = {"goals_per_min": round(g / n, 2), "crashes_per_min": round(c / n, 2)}
            print(f"{name:12s} {row:4d} {g / n:10.2f} {c / n:12.2f} {g / max(c, 1):16.1f}")
    g, c = float(goals.sum()), float(crashes.sum())
    n = env.num_envs * minutes
    results["all"] = {"goals_per_min": round(g / n, 2), "crashes_per_min": round(c / n, 2)}
    print(f"{'all':12s} {'':4s} {g / n:10.2f} {c / n:12.2f} {g / max(c, 1):16.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
