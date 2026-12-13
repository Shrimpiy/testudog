"""Success rate of a rough-terrain checkpoint per terrain type and difficulty row,
with the height map and with it blanked.

    python -m testudog.rl.mjlab.evaluate runs/rough_teacher_ft2/model_17998.pt \
        --rows 0 3 6 9 --episodes 10 --out docs/eval_model_17998.json

Every robot starts at the centre of one terrain tile (``type:row``) facing a
random direction, at rest, and is commanded straight ahead at ``--speed`` for ``--seconds``.
An episode succeeds when the robot is still up at the end and its base has moved
at least half a tile (2.5 m), the distance at which training's terrain curriculum
promotes a robot to the next row. Falling means the episode ended early: tipped
past 70 degrees or the base / L2 housing touched the ground.

The ``blind`` condition runs the same policy with every height-map cell set to
that robot's own mean scan value: a level floor at the right height, with no
terrain shape. (Not 0: walking on flat ground the scan reads ~+2.8 cm, and a
zeroed map changed model_17998's flat-ground gait.) It shows how much the policy
relies on seeing the terrain; it is not a separately trained blind policy.

No observation noise, pushes or curriculum; domain randomization (friction,
motor strength, CoM, encoder bias) is kept. Uses the GPU when there is one.

A Stage 2 student checkpoint (``--task student``, or a path containing
"student") runs as on the robot: its body readings keep their training noise and
its height map has the L2 error model at ``--map-noise`` (1.0 = full, as trained),
including the 100-300 ms delay. Its GRU memory is reset whenever a robot resets.

A dog-motion warm-start checkpoint (``--task dog``, or a path containing
"dog_warm_start_rough") runs in ``Testudog-DogWarmStart-Rough`` with the same fall
rule as the rough teacher: its clip-tracking end conditions (base or shin off the
reference, base tilted off the clip's) are dropped, so only tipping past 70 degrees
or base contact count as falls. Its noisy-map fine-tune (``--task dog_noisy``, or a
path containing "dog_noisy_map") does the same, with the L2 map error at
``--map-noise`` and the 100-300 ms map delay. Its hardware-ready fine-tune (``--task dog_ready``,
or a path containing "dog_ready") also keeps its 0-40 ms motor-command delay. Its hills
fine-tune (``--task dog_hills``, or a path containing "dog_hills") adds the two hill columns, and
its tall-stairs fine-tune (``--task dog_tall_stairs``) a 10-15 cm stairs-up column.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as env_mdp
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from rsl_rl.models import RNNModel

from testudog.control_law import HOME_BASE_QPOS
from testudog.rl import policy_contract as contract
from testudog.rl.mjlab.env_cfg import COMMAND
from testudog.rl.mjlab.env_cfg_rough import (
    TILE_SIZE_M,
    testudog_rough_teacher_env_cfg,
    testudog_rough_teacher_ft3_env_cfg,
    testudog_rough_teacher_ft_env_cfg,
    testudog_rough_teacher_ft5_env_cfg,
    PROBE_TORQUE_SCALE,
    testudog_rough_teacher_probe_env_cfg,
)
from testudog.rl.mjlab.distill import distillation_cfg
from testudog.rl.mjlab.env_cfg_student import testudog_student_env_cfg
from testudog.rl.mjlab.rl_cfg import testudog_velocity_ppo_cfg
from testudog.rl.mjlab.tracking_go1 import go1_dog_ppo_cfg
from testudog.rl.mjlab.tracking_testudog import (
    testudog_dog_hills_env_cfg,
    testudog_dog_tall_stairs_env_cfg,
    testudog_dog_noisy_map_env_cfg,
    testudog_dog_ready_env_cfg,
    testudog_dog_warm_start_rough_env_cfg,
)

def _with_spec(cfg, donor):
    """``cfg`` with ``donor``'s robot model (the stronger motors)."""
    cfg.scene.entities["robot"] = donor.scene.entities["robot"]
    return cfg


# Which task a checkpoint was trained in decides its action scale and terrain mix.
# FT2 and FT3 share the per-joint scale; FT3's config has no clip ramp.
TASKS = {
    "v2": testudog_rough_teacher_env_cfg,
    "ft": testudog_rough_teacher_ft_env_cfg,
    "ft2": testudog_rough_teacher_ft3_env_cfg,
    "student": testudog_student_env_cfg,
    # ft2 with the 1.5x-torque probe's motors (standard terrain and step heights).
    "ft2_strong": lambda play=False: _with_spec(
        testudog_rough_teacher_ft3_env_cfg(play=play),
        testudog_rough_teacher_probe_env_cfg(play=play, torque_scale=PROBE_TORQUE_SCALE)),
    "dog": testudog_dog_warm_start_rough_env_cfg,
    "dog_noisy": testudog_dog_noisy_map_env_cfg,
    "dog_ready": testudog_dog_ready_env_cfg,
    "dog_hills": testudog_dog_hills_env_cfg,
    # DogReady plus a 10-15 cm stairs-up column (stairs_up_tall), half the torque penalty.
    "dog_tall_stairs": testudog_dog_tall_stairs_env_cfg,
    # FT2 action scale; adds hills and 6-15 cm stairs up. FT4 checkpoints also run in it.
    "ft5": testudog_rough_teacher_ft5_env_cfg,
}


# The teacher's fall rule (env_cfg "fell_over"), given to the dog task in place of
# its clip-tracking end conditions.
FELL_OVER = TerminationTermCfg(func=env_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})
DOG_TRACKING_TERMINATIONS = ("anchor_pos", "anchor_ori", "ee_body_pos")
SUCCESS_DISTANCE_M = TILE_SIZE_M / 2


def guess_task(checkpoint: str) -> str:
    """runs/rough_teacher_ft2/..., *_ft2.pt and ft3 runs -> ft2; rough_teacher_ft/ -> ft;
    testudog_student/ -> student; dog_warm_start_rough -> dog; dog_noisy_map -> dog_noisy."""
    if "dog_hills" in checkpoint:
        return "dog_hills"
    if "dog_tall_stairs" in checkpoint:
        return "dog_tall_stairs"
    if "dog_ready" in checkpoint:
        return "dog_ready"
    if "dog_noisy_map" in checkpoint:
        return "dog_noisy"
    if "dog_warm_start_rough" in checkpoint:
        return "dog"
    if "student" in checkpoint:
        return "student"
    if "ft5" in checkpoint:
        return "ft5"
    if "probe_strong" in checkpoint:
        return "ft2_strong"
    if "ft2" in checkpoint or "ft3" in checkpoint or "ft4" in checkpoint or "probe" in checkpoint:
        return "ft2"
    if "teacher_ft" in checkpoint:
        return "ft"
    return "v2"


def build_env(task: str, cells: list[tuple[int, int]], episodes: int, speed: float, seconds: float,
              device: str) -> ManagerBasedRlEnv:
    cfg = TASKS[task](play=False)
    cfg.scene.num_envs = len(cells) * episodes
    cfg.episode_length_s = seconds + 5.0
    for name, group in cfg.observations.items():
        # The student keeps its sensor noise: that is what it will get on the robot.
        group.enable_corruption = name == "student"
    cfg.events.pop("push_robot", None)
    if task.startswith("dog"):
        cfg.commands["motion"].pose_range = {}
        for name in DOG_TRACKING_TERMINATIONS:
            cfg.terminations.pop(name)
        cfg.terminations["fell_over"] = FELL_OVER
    else:
        cfg.events["reset_base"].params["pose_range"] = {}
    cfg.curriculum.clear()
    cfg.terminations.pop("out_of_terrain_bounds", None)
    twist = cfg.commands[COMMAND]
    twist.rel_standing_envs = 0.0
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_heading_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.resampling_time_range = (1.0e6, 1.0e6)
    twist.ranges.lin_vel_x = (speed, speed)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    return ManagerBasedRlEnv(cfg=cfg, device=device)


class StudentPolicy:
    """The GRU student (distilled, or PPO fine-tuned), called like an inference policy; ``reset`` clears
    the memory of robots that were reset."""

    def __init__(self, checkpoint: str, obs, device: str):
        cfg = dict(distillation_cfg(1)["student"])
        cfg.pop("class_name")
        self.model = RNNModel(obs, {"student": ["student"]}, "student", contract.NUM_ACTIONS, **cfg).to(device)
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        # distill.py saves the student; Testudog-Velocity-Rough-Student-PPO saves it as the actor.
        state = saved["student_state_dict"] if "student_state_dict" in saved else saved["actor_state_dict"]
        self.model.load_state_dict(state)
        self.model.eval()

    def __call__(self, obs):
        return self.model(obs)

    def reset(self, dones=None) -> None:
        self.model.reset(dones)


def place_on_tiles(env: ManagerBasedRlEnv, cells: list[tuple[int, int]], episodes: int, seed: int) -> None:
    """Put ``episodes`` robots at the centre of each (row, col) tile, random yaw."""
    terrain = env.scene.terrain
    device = terrain.env_origins.device
    rows = torch.tensor([r for r, _ in cells], device=device).repeat_interleave(episodes)
    cols = torch.tensor([c for _, c in cells], device=device).repeat_interleave(episodes)
    terrain.terrain_levels[:] = rows
    terrain.terrain_types[:] = cols
    terrain.env_origins[:] = terrain.terrain_origins[rows, cols]
    env.reset()
    yaw = torch.rand(env.num_envs, generator=torch.Generator().manual_seed(seed)).to(device) * 2 * math.pi
    pose = torch.zeros(env.num_envs, 7, device=device)
    pose[:, :3] = terrain.env_origins + torch.tensor([0.0, 0.0, HOME_BASE_QPOS[2] + 0.01], device=device)
    pose[:, 3] = torch.cos(yaw / 2)
    pose[:, 6] = torch.sin(yaw / 2)
    ids = torch.arange(env.num_envs, device=device)
    env.scene["robot"].write_root_link_pose_to_sim(pose, env_ids=ids)
    # The dog task's reset gives the base the clip's velocity (~1 m/s along the clip's
    # heading); turned to a random yaw, that slid 1 in 10 robots sideways into a fall.
    env.scene["robot"].write_root_link_velocity_to_sim(torch.zeros(env.num_envs, 6, device=device), env_ids=ids)


def scan_slice(env: ManagerBasedRlEnv, group: str) -> slice:
    """Where the height map sits in an observation group (56 for the teacher, 72 for the dog task)."""
    start = 0
    manager = env.observation_manager
    for name, dims in zip(manager.active_terms[group], manager.group_obs_term_dim[group], strict=True):
        if name == "height_scan":
            return slice(start, start + math.prod(dims))
        start += math.prod(dims)
    raise KeyError(f"no height_scan in {group}")


def run(env, wrapped, policy, cells, episodes, seconds, blind, seed) -> dict[str, torch.Tensor]:
    """One episode per robot; returns per-robot fell / distance / success."""
    place_on_tiles(env, cells, episodes, seed)
    robot = env.scene["robot"]
    start = robot.data.root_link_pos_w[:, :2].clone()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=start.device)
    fell = torch.zeros_like(alive)
    distance = torch.zeros(env.num_envs, device=start.device)
    # Highest the base got above its start: on stairs, rise / step height = steps climbed.
    start_z = robot.data.root_link_pos_w[:, 2].clone()
    rise = torch.zeros_like(distance)
    obs = wrapped.get_observations()
    group = "student" if "student" in obs.keys() else "actor"
    scan_cells = scan_slice(env, group)
    if hasattr(policy, "reset"):
        policy.reset()
    for _ in range(int(seconds / env.step_dt)):
        if blind:
            scan = obs[group][:, scan_cells]
            obs[group][:, scan_cells] = scan.mean(dim=1, keepdim=True).expand_as(scan)
        with torch.no_grad():
            obs, _, dones, extras = wrapped.step(policy(obs))
        if hasattr(policy, "reset"):
            policy.reset(dones.bool())
        # Robots that ended are reset in place by mjlab; count only their first episode.
        ended = dones.bool() & alive
        time_outs = extras.get("time_outs", torch.zeros_like(dones)).bool()
        fell |= ended & ~time_outs
        alive &= ~ended
        moved = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - start, dim=1)
        distance = torch.where(alive, moved, distance)
        rise = torch.where(alive, torch.maximum(rise, robot.data.root_link_pos_w[:, 2] - start_z), rise)
    success = alive & (distance >= SUCCESS_DISTANCE_M)
    return {"fell": fell, "distance": distance, "success": success, "rise": rise}


def summarize(result, cells, episodes, type_names) -> list[dict]:
    rows = []
    for i, (row, col) in enumerate(cells):
        part = slice(i * episodes, (i + 1) * episodes)
        rows.append({
            "terrain": type_names[col],
            "row": row,
            "success": result["success"][part].float().mean().item(),
            "fell": result["fell"][part].float().mean().item(),
            "distance_m": result["distance"][part].mean().item(),
            "rise_m": result["rise"][part].mean().item(),
        })
    return rows


def print_table(name: str, cells: list[dict], type_names: list[str], rows: list[int]) -> None:
    print(f"\n{name}: success rate (%) by terrain and row")
    print(f"{'terrain':<14}" + "".join(f"{f'row {r}':>8}" for r in rows) + f"{'mean':>8}")
    for terrain in type_names:
        rates = [c["success"] for c in cells if c["terrain"] == terrain]
        print(f"{terrain:<14}" + "".join(f"{100 * s:>8.0f}" for s in rates) + f"{100 * sum(rates) / len(rates):>8.0f}")
    overall = sum(c["success"] for c in cells) / len(cells)
    print(f"{'all':<14}" + " " * 8 * len(rows) + f"{100 * overall:>8.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--task", choices=sorted(TASKS), help="task the checkpoint was trained in (default: from its path)")
    parser.add_argument("--rows", type=int, nargs="+", default=list(range(10)), help="difficulty rows, 0-9")
    parser.add_argument("--terrains", nargs="+", help="terrain types (default: all)")
    parser.add_argument("--episodes", type=int, default=10, help="robots per terrain tile")
    parser.add_argument("--speed", type=float, default=0.4, help="forward command, m/s")
    parser.add_argument("--seconds", type=float, default=10.0, help="episode length")
    parser.add_argument("--no-blind", action="store_true", help="skip the blanked-height-map run")
    parser.add_argument("--map-noise", type=float, default=1.0, help="student and dog_noisy: L2 map-error strength, 0-1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", help="write the per-tile results here as JSON")
    args = parser.parse_args()

    task = args.task or guess_task(args.checkpoint)
    type_names = list(TASKS[task](play=False).scene.terrain.terrain_generator.sub_terrains)
    terrains = args.terrains or type_names
    unknown = set(terrains) - set(type_names)
    if unknown:
        parser.error(f"task {task} has no terrain {sorted(unknown)}; it has {type_names}")
    cells = [(row, type_names.index(t)) for t in terrains for row in args.rows]
    print(f"task {task}, {len(cells)} tiles x {args.episodes} robots on {args.device}")

    env = build_env(task, cells, args.episodes, args.speed, args.seconds, args.device)
    if task.startswith("dog"):
        agent_cfg = go1_dog_ppo_cfg(experiment_name="testudog_dog_warm_start_rough", max_iterations=1)
    else:
        agent_cfg = testudog_velocity_ppo_cfg(experiment_name="testudog_rough_teacher")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    map_group = "student" if task == "student" else "actor"
    noisy_map = hasattr(env.observation_manager.get_term_cfg(map_group, "height_scan").func, "strength")
    if noisy_map:
        env.observation_manager.get_term_cfg(map_group, "height_scan").func.strength = args.map_noise
    if task == "student":
        policy = StudentPolicy(args.checkpoint, wrapped.get_observations(), args.device)
    else:
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device=args.device)
        runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)

    report = {"checkpoint": args.checkpoint, "task": task, "speed": args.speed, "seconds": args.seconds,
              "episodes_per_tile": args.episodes, "success_distance_m": SUCCESS_DISTANCE_M}
    if noisy_map:
        report["map_noise"] = args.map_noise
    for name, blind in (("height_map", False), ("blind", True)):
        if blind and args.no_blind:
            continue
        result = run(env, wrapped, policy, cells, args.episodes, args.seconds, blind, args.seed)
        report[name] = summarize(result, cells, args.episodes, type_names)
        print_table(name, report[name], terrains, args.rows)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
