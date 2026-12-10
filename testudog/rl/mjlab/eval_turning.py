"""How well a rough-terrain checkpoint turns, per terrain type and difficulty row.

    python -m testudog.rl.mjlab.eval_turning runs/testudog_student_ppo/model_2999.pt \
        --rows 3 6 9 --episodes 8 --out runs/eval/turning_model_2999.json

evaluate.py only walks straight. Here every robot starts as in evaluate.py (tile
centre, random yaw, at rest) and gets one of three turn tests, all within the
training command ranges (ang_vel_z +-0.8 rad/s):

    spin    turn in place at 0.8 rad/s
    arc     0.5 m/s forward while turning at 0.5 rad/s (a 1 m radius circle)
    corner  0.5 m/s forward; from 2 s on, a 90 degree left turn at 0.8 rad/s, then straight

A test succeeds when the robot is still up at the end, has turned 75-125 % of the
commanded angle, and (arc, corner) kept at least 60 % of the commanded forward speed.
Reuses evaluate.py's environment, policies and tile placement; the student runs
with full L2 map noise unless ``--map-noise`` says otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict

import torch

from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import wrap_to_pi

from testudog.rl.mjlab import evaluate as ev
from testudog.rl.mjlab.env_cfg import COMMAND
from testudog.rl.mjlab.rl_cfg import testudog_velocity_ppo_cfg

SPIN_RATE = 0.8
ARC_SPEED, ARC_RATE = 0.5, 0.5
CORNER_SPEED, CORNER_RATE, CORNER_START_S = 0.5, 0.8, 2.0
CORNER_END_S = CORNER_START_S + (math.pi / 2) / CORNER_RATE
TURN_TOLERANCE = 0.25  # turned angle within +-25 % of the commanded one
MIN_SPEED_SHARE = 0.6


def command_at(test: str, t: float) -> tuple[float, float]:
    """(forward m/s, yaw rad/s) for a test at time t."""
    if test == "spin":
        return 0.0, SPIN_RATE
    if test == "arc":
        return ARC_SPEED, ARC_RATE
    return CORNER_SPEED, CORNER_RATE if CORNER_START_S <= t < CORNER_END_S else 0.0


def run_test(env, wrapped, policy, cells, episodes, seconds, test, seed) -> dict[str, torch.Tensor]:
    ev.place_on_tiles(env, cells, episodes, seed)
    robot = env.scene["robot"]
    command = env.command_manager.get_term(COMMAND)
    device = robot.data.root_link_pos_w.device
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=device)
    fell = torch.zeros_like(alive)
    turned = torch.zeros(env.num_envs, device=device)
    heading = robot.data.heading_w.clone()
    start = robot.data.root_link_pos_w[:, :2].clone()
    want_turn = want_dist = 0.0
    obs = wrapped.get_observations()
    if hasattr(policy, "reset"):
        policy.reset()
    steps = int(seconds / env.step_dt)
    for k in range(steps):
        speed, rate = command_at(test, k * env.step_dt)
        command.vel_command_b[:, 0] = speed
        command.vel_command_b[:, 1] = 0.0
        command.vel_command_b[:, 2] = rate
        want_turn += rate * env.step_dt
        want_dist += speed * env.step_dt
        with torch.no_grad():
            obs, _, dones, extras = wrapped.step(policy(obs))
        if hasattr(policy, "reset"):
            policy.reset(dones.bool())
        ended = dones.bool() & alive
        time_outs = extras.get("time_outs", torch.zeros_like(dones)).bool()
        fell |= ended & ~time_outs
        alive &= ~ended
        now = robot.data.heading_w
        turned = torch.where(alive, turned + wrap_to_pi(now - heading), turned)
        heading = now.clone()
    # Path length is not logged; for spin, drift from the start; for the others, the
    # straight-line distance is compared with what a perfect path would cover.
    moved = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - start, dim=1)
    ratio = turned / want_turn
    ok_turn = (ratio - 1.0).abs() <= TURN_TOLERANCE
    if test == "spin":
        ok_speed = torch.ones_like(alive)
    else:
        ok_speed = moved >= MIN_SPEED_SHARE * ideal_displacement(test, seconds)
    return {"fell": fell, "turn_ratio": ratio, "moved": moved, "success": alive & ok_turn & ok_speed}


def ideal_displacement(test: str, seconds: float) -> float:
    """Straight-line distance from the start after a perfect run of the test."""
    if test == "arc":
        radius = ARC_SPEED / ARC_RATE
        return 2 * radius * abs(math.sin(ARC_RATE * seconds / 2))
    # corner: straight, a quarter circle, straight again
    radius = CORNER_SPEED / CORNER_RATE
    a = CORNER_SPEED * CORNER_START_S
    b = CORNER_SPEED * (seconds - CORNER_END_S)
    x = a + radius
    y = radius + b
    return math.hypot(x, y)


def summarize(result, cells, episodes, type_names) -> list[dict]:
    rows = []
    for i, (row, col) in enumerate(cells):
        part = slice(i * episodes, (i + 1) * episodes)
        rows.append({
            "terrain": type_names[col], "row": row,
            "success": result["success"][part].float().mean().item(),
            "fell": result["fell"][part].float().mean().item(),
            "turn_ratio": result["turn_ratio"][part].mean().item(),
            "moved_m": result["moved"][part].mean().item(),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--task", choices=sorted(ev.TASKS), help="default: from the checkpoint path")
    parser.add_argument("--tests", nargs="+", default=["spin", "arc", "corner"], choices=["spin", "arc", "corner"])
    parser.add_argument("--rows", type=int, nargs="+", default=[3, 6, 9])
    parser.add_argument("--terrains", nargs="+", help="default: all")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--map-noise", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out")
    args = parser.parse_args()

    task = args.task or ev.guess_task(args.checkpoint)
    type_names = list(ev.TASKS[task](play=False).scene.terrain.terrain_generator.sub_terrains)
    terrains = args.terrains or type_names
    cells = [(row, type_names.index(t)) for t in terrains for row in args.rows]
    env = ev.build_env(task, cells, args.episodes, 0.0, args.seconds, args.device)
    agent_cfg = testudog_velocity_ppo_cfg(experiment_name="testudog_rough_teacher")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    map_group = "student" if task == "student" else "actor"
    scan = env.observation_manager.get_term_cfg(map_group, "height_scan").func
    if hasattr(scan, "strength"):
        scan.strength = args.map_noise
    if task == "student":
        policy = ev.StudentPolicy(args.checkpoint, wrapped.get_observations(), args.device)
    else:
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device=args.device)
        runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)

    report = {"checkpoint": args.checkpoint, "task": task, "seconds": args.seconds,
              "episodes_per_tile": args.episodes, "map_noise": args.map_noise}
    for test in args.tests:
        result = run_test(env, wrapped, policy, cells, args.episodes, args.seconds, test, args.seed)
        report[test] = summarize(result, cells, args.episodes, type_names)
        print(f"\n{test}: success % (fell %, turned / commanded)")
        print(f"{'terrain':<14}" + "".join(f"{f'row {r}':>18}" for r in args.rows))
        for t in terrains:
            parts = [c for c in report[test] if c["terrain"] == t]
            print(f"{t:<14}" + "".join(f"{100 * c['success']:>6.0f} ({100 * c['fell']:>3.0f}, {c['turn_ratio']:4.2f})" for c in parts))
        print(f"{'all':<14}{100 * sum(c['success'] for c in report[test]) / len(report[test]):>6.0f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
