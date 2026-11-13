"""Success rate of a navigator on the wall scenes of render_nav_wall, over many robots.

    python -m testudog.rl.mjlab.nav_wall_trials runs/testudog_navigator_mem_2026-11-10/model_1499.pt \
        --walker runs/testudog_dog_hills_2026-11-08/model_14996.pt --robots 16 --out docs/nav_wall_trials.json

One video run per scene says what can happen, not how often. Here --robots robots per scene start
at the tile centre, 0-0.3 m off the line to the goal and turned up to 15 degrees, so each sees the
wall a little differently; each counts its first outcome: goal, crash, or time up after --seconds.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, replace

import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner

from testudog.rl.mjlab import navigate as nav
from testudog.rl.mjlab.evaluate import place_on_tiles
from testudog.rl.mjlab.render_nav_wall import GOAL_AHEAD_M, SCENES, TILE_M, WallTerrainCfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("navigator")
    parser.add_argument("--walker", required=True)
    parser.add_argument("--walker-task", default="dog_hills")
    parser.add_argument("--robots", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out")
    args = parser.parse_args()

    variant = nav.checkpoint_variant(args.navigator)
    cfg = nav.navigator_env_cfg(args.walker_task, scan_size_m=variant["scan_size_m"])
    names = [f"wall_{i}" for i in range(len(SCENES))]
    cfg.scene.terrain.terrain_generator = replace(
        cfg.scene.terrain.terrain_generator, curriculum=True, num_rows=1, num_cols=len(SCENES),
        size=(TILE_M, TILE_M), border_width=2.0,
        sub_terrains={name: WallTerrainCfg(proportion=1.0 / len(SCENES), wall_y=extent)
                      for name, (_, extent) in zip(names, SCENES)},
    )
    n = len(SCENES) * args.robots
    cfg.scene.num_envs = n
    cfg.episode_length_s = args.seconds + 10.0
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    nav_env = nav.NavigatorEnv(env, args.walker, args.device)
    runner = MjlabOnPolicyRunner(nav_env, asdict(nav.navigator_ppo_cfg(1, memory=variant["memory"])), device=args.device)
    runner.load(args.navigator, load_cfg={"actor": True}, strict=True, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    dev = nav_env.device
    place_on_tiles(env, [(0, col) for col in range(len(SCENES))], args.robots, seed=0)
    rng = torch.Generator().manual_seed(1)
    offset = (torch.rand(n, generator=rng) * 0.6 - 0.3).to(dev)
    yaw = (torch.rand(n, generator=rng) * 2 - 1).to(dev) * math.radians(15)
    robot = env.scene["robot"]
    pose = torch.cat((robot.data.root_link_pos_w.clone(), torch.zeros(n, 4, device=dev)), dim=1)
    pose[:, 1] += offset
    pose[:, 3], pose[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
    ids = torch.arange(n, device=dev)
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
    origins = env.scene.terrain.env_origins[:, :2].clone()
    goals = origins + torch.tensor([GOAL_AHEAD_M, 0.0], device=dev)

    def keep_goal(new: torch.Tensor) -> None:
        nav_env.set_goals(new, goals[new])

    nav_env._new_goals = keep_goal
    nav_env.twist.zero_()
    nav_env.last_action.zero_()
    nav_env.walker_obs = TensorDict(env.observation_manager.compute(), batch_size=[n])
    keep_goal(ids)
    policy.reset()

    outcome = torch.zeros(n, dtype=torch.long, device=dev)  # 0 running / time up, 1 goal, 2 crash
    when = torch.zeros(n, device=dev)
    observations = nav_env.get_observations()
    dt = env.step_dt * nav.WALKER_STEPS
    for step in range(round(args.seconds / dt)):
        with torch.no_grad():
            action = policy(observations)
        observations, reward, dones, _ = nav_env.step(action)
        policy.reset(dones.bool())
        fresh = outcome == 0
        goal = fresh & (reward > nav.GOAL_BONUS / 2)
        crash = fresh & (reward < nav.CRASH_PENALTY / 2)
        outcome[goal], outcome[crash] = 1, 2
        when[goal | crash] = (step + 1) * dt

    results = {"navigator": args.navigator, **variant, "walker": args.walker, "robots": args.robots,
               "seconds": args.seconds, "scenes": {}}
    print(f"navigator {variant}")
    print(f"{'scene':55s} {'goal':>5s} {'crash':>6s} {'time up':>8s} {'mean s to goal':>15s}")
    for i, (title, _) in enumerate(SCENES):
        sl = slice(i * args.robots, (i + 1) * args.robots)
        o, t = outcome[sl], when[sl]
        g, c, u = int((o == 1).sum()), int((o == 2).sum()), int((o == 0).sum())
        mean = float(t[o == 1].mean()) if g else float("nan")
        results["scenes"][title] = {"goal": g, "crash": c, "time_up": u, "mean_s_to_goal": round(mean, 1)}
        print(f"{title:55s} {g:5d} {c:6d} {u:8d} {mean:15.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
