"""Navigation test: the planner (testudog.nav) steers the frozen Stage 2b student
across courses it must partly go around.

    python -m testudog.rl.mjlab.nav_course runs/testudog_student_ppo/model_2999.pt \
        --episodes 6 --out runs/eval/nav_model_2999.json

Course tiles (5 x 5 m), one column each, rows 0-3 from easy to hard:

    pillars_sparse  10 blocks, 30 cm tall (the base is 35 cm up: too tall to climb); ~37 % of
                    the ground is closer to one than the robot's clearance
    pillars_dense   18 blocks, 30 cm tall (~55 %; 25 blocks walled tiles off)
    blocks_mixed    14 blocks, 6 / 14 / 22 / 30 cm tall by row: row 0 cross, rows 1-3 go around
    hills           rolling waves, 20 / 40 / 60 / 80 cm from trough to crest by row
                    (typical slope 7 / 15 / 22 / 28 deg; on row 3 most ground is too steep)

Each robot starts on one side of a tile (x = -1.9 m from its centre) facing a random
direction, and gets a goal on the far side (x >= 1 m) that the true map says it can
reach (if there is none, e.g. steep hills under the slope limit, the goal stays
on the far side and the episode counts as "no way across": the planner should stop
without falling). The planner sees the true terrain
height plus 1 cm noise (a fused elevation map), but only within ``--sense-radius`` of
where the robot has been: farther cells are unknown and planned through
optimistically, as the robot's own map will be. ``--mode straight`` drives straight
at the goal instead, for comparison.

Success: within 0.3 m of the goal within ``--seconds``, without falling.
"""

from __future__ import annotations

import argparse
import json
import math

import mujoco
import numpy as np
from scipy import ndimage
import torch

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.terrains import config as terrains

from testudog.control_law import HOME_BASE_QPOS
from testudog.nav.controller import NavController
from testudog.nav.follower import FollowParams, follow
from testudog.nav.planner import astar, shortcut
from testudog.rl.mjlab import evaluate as ev
from testudog.rl.mjlab.env_cfg import COMMAND
from testudog.rl.mjlab.env_cfg_rough import LEG_GROUND_CONTACT, TILE_SIZE_M
from testudog.rl.mjlab.env_cfg_student import testudog_student_env_cfg
from testudog.rl.mjlab.rl_cfg import testudog_velocity_ppo_cfg

COURSE_ROWS = 4
RES = 0.05  # map cell, = the height scan's
START_X = -1.9  # tile-local, m
SIDE_Y = 1.5
COMMAND_PERIOD_S = 0.2  # 5 Hz, as the design's navigation layer
MAP_NOISE_M = 0.01
SPAWN_CLEAR_RADIUS_M = 0.3  # covers the feet
GOAL_TRIES = 50
MIN_GOAL_X = 1.0  # tile-local; with START_X -1.9 the goal is at least 2.9 m ahead
HILL_NCONMAX = 256
HILL_NJMAX = 4000


def course_sub_terrains() -> dict:
    tall = dict(obstacle_height_mode="fixed", obstacle_width_range=(0.3, 0.8),
                obstacle_height_range=(0.30, 0.30), platform_width=0.5, horizontal_scale=RES, border_width=0.25)
    return {
        "pillars_sparse": terrains.discrete_obstacles(proportion=0.25, num_obstacles=10, **tall),
        "pillars_dense": terrains.discrete_obstacles(proportion=0.25, num_obstacles=18, **tall),
        "blocks_mixed": terrains.discrete_obstacles(
            proportion=0.25, num_obstacles=14, **{**tall, "obstacle_height_range": (0.06, 0.30)}),
        # Smooth sinusoidal hills; mjlab's Perlin terrain is terraced (35-70 degree spots at any height).
        "hills": terrains.wave_terrain(proportion=0.25, amplitude_range=(0.10, 0.40), num_waves=2,
                                       horizontal_scale=0.1, border_width=0.25),
    }


def nav_env_cfg(play: bool = False):
    """The student task on the course tiles (curriculum layout: one column per type)."""
    cfg = testudog_student_env_cfg(play=False)
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains = course_sub_terrains()
    gen.num_rows = COURSE_ROWS
    gen.num_cols = len(gen.sub_terrains)
    gen.curriculum = True
    gen.border_width = 5.0
    # Tall hills give many heightfield contacts per robot: at the teacher's 96 the
    # contact buffer overflowed and MuJoCo Warp crashed (segfault) on the CPU.
    cfg.sim.nconmax = HILL_NCONMAX
    cfg.sim.njmax = HILL_NJMAX
    return cfg


def terrain_heights(env, origin_xy: np.ndarray, n: int) -> np.ndarray:
    """True ground height on an n x n grid at RES from origin_xy, by casting rays down
    on the CPU model with the robot lifted out of the way."""
    m = env.sim.mj_model
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    d.qpos[2] = 100.0  # the template robot's free joint comes first
    mujoco.mj_forward(m, d)
    out = np.zeros((n, n))
    geomid = np.zeros(1, dtype=np.int32)
    down = np.array([0.0, 0.0, -1.0])
    top = 5.0
    for i in range(n):
        for j in range(n):
            p = np.array([origin_xy[0] + i * RES, origin_xy[1] + j * RES, top])
            dist = mujoco.mj_ray(m, d, p, down, None, 1, -1, geomid)
            out[i, j] = top - dist if dist >= 0 else np.nan
    return out


def free_cell_near(cost: np.ndarray, ij: tuple[int, int]) -> tuple[int, int]:
    """Closest finite-cost cell to ij."""
    free = np.argwhere(np.isfinite(cost))
    k = np.argmin(((free - np.asarray(ij)) ** 2).sum(1))
    return tuple(free[k])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--mode", choices=["plan", "straight"], default="plan")
    parser.add_argument("--episodes", type=int, default=6, help="robots per course tile")
    parser.add_argument("--rows", type=int, nargs="+", default=list(range(COURSE_ROWS)))
    parser.add_argument("--terrains", nargs="+", help="default: all")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--sense-radius", type=float, default=2.5, help="m; how far the robot's map reaches")
    parser.add_argument("--map-noise", type=float, default=1.0, help="the student's own L2 map noise")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out")
    args = parser.parse_args()

    ev.TASKS["nav"] = nav_env_cfg
    type_names = list(course_sub_terrains())
    terrain_list = args.terrains or type_names
    cells = [(row, type_names.index(t)) for t in terrain_list for row in args.rows]
    env = ev.build_env("nav", cells, args.episodes, 0.0, args.seconds, args.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=testudog_velocity_ppo_cfg(experiment_name="x").clip_actions)
    env.observation_manager.get_term_cfg("student", "height_scan").func.strength = args.map_noise
    policy = ev.StudentPolicy(args.checkpoint, wrapped.get_observations(), args.device)

    ev.place_on_tiles(env, cells, args.episodes, args.seed)  # sets env origins per robot
    terrain = env.scene.terrain
    robot = env.scene["robot"]
    N = env.num_envs
    rng = np.random.default_rng(args.seed)
    n = round(TILE_SIZE_M / RES) + 1
    half = TILE_SIZE_M / 2

    # Per tile: true heights, true cost (only to pick free start and goal cells).
    from testudog.nav.costmap import traversability
    tile_maps, tile_slopes = {}, {}
    for row, col in cells:
        centre = terrain.terrain_origins[row, col].cpu().numpy()
        origin = centre[:2] - half
        h = terrain_heights(env, origin, n)
        tile_maps[(row, col)] = (origin, h, traversability(h, RES))
        gx, gy = np.gradient(h, RES)
        tile_slopes[(row, col)] = float(np.degrees(np.arctan(np.nanpercentile(np.hypot(gx, gy), 95))))

    controllers, maps, seen, goals, shortest, blocked = [], [], [], [], [], []
    pose = torch.zeros(N, 7, device=env.device)
    for i in range(N):
        row, col = cells[i // args.episodes]
        origin, h, cost = tile_maps[(row, col)]
        # Start on free ground; goal on ground reachable from it, as far across the
        # tile as the obstacles allow (dense tiles can wall off the far side).
        for _ in range(GOAL_TRIES):
            s = free_cell_near(cost, (round((START_X + half) / RES), round((rng.uniform(-SIDE_Y, SIDE_Y) + half) / RES)))
            labels, _ = ndimage.label(np.isfinite(cost), structure=np.ones((3, 3)))
            reach = np.argwhere(labels == labels[s])
            far = reach[reach[:, 0] * RES - half >= MIN_GOAL_X]
            if len(far):
                g = tuple(far[rng.integers(len(far))])
                break
        else:
            # No way across in the true map (steep hills under the slope limit): keep a
            # far-side goal anyway. The right outcome is to stop without falling.
            far = np.argwhere(np.isfinite(cost) & (np.arange(n)[:, None] * RES - half >= MIN_GOAL_X))
            g = tuple(far[rng.integers(len(far))]) if len(far) else (n - 1, n // 2)
        best = astar(cost, s, g)
        blocked.append(best is None)
        shortest.append(float(np.linalg.norm(np.diff(np.array(shortcut(cost, best)) * RES, axis=0), axis=1).sum())
                        if best is not None else math.nan)
        start_xy = origin + np.array(s) * RES
        goal_xy = origin + np.array(g) * RES
        yaw = rng.uniform(-math.pi, math.pi)
        # Above the highest ground under the body, so no foot starts inside a slope.
        r = round(SPAWN_CLEAR_RADIUS_M / RES)
        under = h[max(s[0] - r, 0):s[0] + r + 1, max(s[1] - r, 0):s[1] + r + 1]
        pose[i, :3] = torch.tensor([start_xy[0], start_xy[1], np.nanmax(under) + HOME_BASE_QPOS[2] + 0.02])
        pose[i, 3], pose[i, 6] = math.cos(yaw / 2), math.sin(yaw / 2)
        noisy = h + rng.normal(0.0, MAP_NOISE_M, h.shape)
        maps.append(noisy)
        seen.append(np.zeros(h.shape, dtype=bool))
        goals.append(goal_xy)
        controllers.append(NavController(RES, tuple(origin), tuple(goal_xy)))
    ids = torch.arange(N, device=env.device)
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(N, 6, device=env.device), env_ids=ids)
    obs = wrapped.get_observations()
    policy.reset()

    command = env.command_manager.get_term(COMMAND)
    gi, gj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    alive = np.ones(N, dtype=bool)
    fell = np.zeros(N, dtype=bool)
    reached_t = np.full(N, np.nan)
    travelled = np.zeros(N)
    bumped = np.zeros(N)
    no_path_steps = np.zeros(N)
    last_xy = robot.data.root_link_pos_w[:, :2].cpu().numpy()
    cmd = np.zeros((N, 2))
    every = round(COMMAND_PERIOD_S / env.step_dt)
    steps = int(args.seconds / env.step_dt)
    straight = FollowParams()
    for k in range(steps):
        if k % every == 0:
            xy = robot.data.root_link_pos_w[:, :2].cpu().numpy()
            yaw = robot.data.heading_w.cpu().numpy()
            # Sampled at the command rate, so the trot's side-to-side sway is not counted.
            travelled += np.where(alive & np.isnan(reached_t), np.linalg.norm(xy - last_xy, axis=1), 0.0)
            last_xy = xy
            for i in range(N):
                if not alive[i] or not np.isnan(reached_t[i]):
                    cmd[i] = 0.0
                    continue
                c = controllers[i]
                ci, cj = (xy[i] - np.asarray(c.origin)) / RES
                seen[i] |= (gi - ci) ** 2 + (gj - cj) ** 2 <= (args.sense_radius / RES) ** 2
                if args.mode == "plan":
                    known = np.where(seen[i], maps[i], np.nan)
                    cmd[i] = c.step(known, xy[i], float(yaw[i]), COMMAND_PERIOD_S)
                    no_path_steps[i] += c.status == "no_path"
                    done = c.status == "reached"
                else:
                    v, w, done = follow(np.array([goals[i]]), xy[i], float(yaw[i]), straight)
                    cmd[i] = (v, w)
                if done:
                    reached_t[i] = k * env.step_dt
                    cmd[i] = 0.0
        command.vel_command_b[:, 0] = torch.as_tensor(cmd[:, 0], dtype=torch.float32, device=env.device)
        command.vel_command_b[:, 1] = 0.0
        command.vel_command_b[:, 2] = torch.as_tensor(cmd[:, 1], dtype=torch.float32, device=env.device)
        with torch.no_grad():
            obs, _, dones, extras = wrapped.step(policy(obs))
        policy.reset(dones.bool())
        d = dones.bool().cpu().numpy()
        to = extras.get("time_outs", torch.zeros_like(dones)).bool().cpu().numpy()
        fell |= d & ~to & alive
        alive &= ~d
        touch = env.scene.sensors[LEG_GROUND_CONTACT].data.found.reshape(N, -1).cpu().numpy() > 0
        bumped += alive & touch.any(1)

    reached = ~np.isnan(reached_t) & ~fell
    blocked = np.array(blocked)
    final = robot.data.root_link_pos_w[:, :2].cpu().numpy()
    straight_dist = np.array([np.linalg.norm(goals[i] - pose[i, :2].cpu().numpy()) for i in range(N)])
    report = {"checkpoint": args.checkpoint, "mode": args.mode, "seconds": args.seconds,
              "sense_radius_m": args.sense_radius, "episodes_per_tile": args.episodes, "tiles": []}
    print(f"\n{args.mode}: reached % (fell %, time s, walked / straight, shortest / straight, no-path %, legs touching %)")
    for t_i, (row, col) in enumerate(cells):
        part = slice(t_i * args.episodes, (t_i + 1) * args.episodes)
        r = reached[part]
        entry = {
            "terrain": type_names[col], "row": row,
            "reached": float(r.mean()), "fell": float(fell[part].mean()),
            "time_s": float(np.nanmean(np.where(r, reached_t[part], np.nan))) if r.any() else None,
            "path_ratio": float(np.mean((travelled[part] / straight_dist[part])[r])) if r.any() else None,
            "shortest_ratio": float(np.nanmean(np.array(shortest[part]) / straight_dist[part]))
                              if not blocked[part].all() else None,
            # No way across: the planner should stop; "stopped safely" = did not fall.
            "blocked": float(blocked[part].mean()),
            "blocked_stopped_safely": float((~fell[part])[blocked[part]].mean()) if blocked[part].any() else None,
            "max_slope_deg": tile_slopes[(row, col)],
            "no_path_share": float((no_path_steps[part] * COMMAND_PERIOD_S / args.seconds).mean()),
            "legs_touching_share": float((bumped[part] / steps).mean()),
            "final_goal_dist_m": float(np.mean([np.linalg.norm(final[i] - goals[i]) for i in range(part.start, part.stop)])),
        }
        report["tiles"].append(entry)
        ts = f"{entry['time_s']:5.1f}" if entry["time_s"] else "  -  "
        pr = f"{entry['path_ratio']:4.2f}" if entry["path_ratio"] else " -  "
        sr = f"{entry['shortest_ratio']:4.2f}" if entry["shortest_ratio"] else " -  "
        bl = (f", no way across {100 * entry['blocked']:.0f} % (stopped safely {100 * entry['blocked_stopped_safely']:.0f} %)"
              if entry["blocked"] else "")
        print(f"  {entry['terrain']:15}{row}  {100 * entry['reached']:4.0f} ({100 * entry['fell']:3.0f}, {ts}, {pr}, {sr}, "
              f"{100 * entry['no_path_share']:3.0f}, {100 * entry['legs_touching_share']:3.0f})  "
              f"ends {entry['final_goal_dist_m']:.2f} m from goal, 95th pct slope {entry['max_slope_deg']:.0f} deg{bl}")
    print(f"  all {100 * reached.mean():.0f} % reached, {100 * fell.mean():.0f} % fell"
          + (f"; {100 * reached[~blocked].mean():.0f} % reached where a way exists" if blocked.any() and (~blocked).any() else ""))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
