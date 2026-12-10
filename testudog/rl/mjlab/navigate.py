"""Navigator: a small policy that picks the walking command so the robot reaches a goal point
and goes around what it cannot step over. The walker (a frozen DogReady checkpoint) stays as is.

    goal + 6 x 6 m height map + own motion -> [navigator with memory (GRU), 10 Hz] -> twist -> [walker, 50 Hz] -> joints

``NavigatorEnv`` wraps the walker's own task: each navigator step sets the command and runs the
walker for 5 simulator steps. The command moves at the onboard controller's TWIST_RATE, so the
navigator learns with the same lag the robot has. A goal 1.5-4.5 m away in any direction; reaching
it (within GOAL_RADIUS_M) gives a new one. A fall, or the body or upper legs touching terrain,
ends the episode. The terrain has long walls as well as pillars, and the navigator has memory, so
it can pick one end of a wall and keep going there after the end leaves its height map.
Progress is paid along the shortest walkable path (pathfield.py), so going round a wall pays.

    python -m testudog.rl.mjlab.navigate runs/testudog_dog_ready_2026-11-04/model_11997.pt \
        --num-envs 2048 --iterations 1000 --log-root runs
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict, replace
from datetime import datetime

import mujoco
import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.config import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.terrains.heightfield_terrains import (
    HfDiscreteObstaclesTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)
from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg, BoxInvertedPyramidStairsTerrainCfg

from testudog.onboard.controller import TWIST_RATE
from testudog.rl.control import BASE_BODY_NAME
from testudog.rl.mjlab.env_cfg import COMMAND
from testudog.rl.mjlab.env_cfg_rough import (
    BASE_GROUND_CONTACT,
    LEG_GROUND_CONTACT,
    PLATFORM_WIDTH_M,
    _rough_spec,
)
from testudog.rl.mjlab.evaluate import DOG_TRACKING_TERMINATIONS, FELL_OVER, TASKS
from testudog.rl.mjlab.hills import HfHillsTerrainCfg
from testudog.rl.mjlab.pathfield import PathField, cost_grid, terrain_heights
from testudog.rl.mjlab.tracking_go1 import go1_dog_ppo_cfg
from testudog.rl.mjlab.tracking_testudog import HILLS_SLOPE_RANGE
from testudog.rl.mjlab.walls import BoxWallsTerrainCfg

WALKER_STEPS = 5  # 50 Hz walker steps per navigator step: the navigator runs at 10 Hz
TWIST_SLICE = slice(69, 72)  # the command inside the walker's 565 inputs
# Navigator action in [-1, 1]^3 -> twist, inside the walker's training ranges.
VX_RANGE = (-0.5, 1.0)
VY_MAX = 0.3
YAW_MAX = 0.8

NAV_SCAN = "nav_scan"
NAV_SCAN_SITE = "nav_scan_origin"
NAV_SCAN_SIZE_M = 6.0  # 31 x 31 rays: 2 m behind to 4 m ahead and 3 m to each side (the first navigator: 4 m)
NAV_SCAN_RESOLUTION_M = 0.2
NAV_SCAN_CENTRE_M = (1.0, 0.0, 1.0)  # ahead of the base, and high enough to see the top of a pillar
NAV_SCAN_OFFSET_M = 0.35  # as the walker's scan: base - ground - 0.35, so flat ground reads about 0

NAV_OWN_INPUTS = 15  # goal (3), velocity (3), gravity (3), twist (3), last action (3); the rest is the map
GOAL_DISTANCE_M = (1.5, 4.5)
GOAL_RADIUS_M = 0.4
GOAL_FLATNESS_M = 0.35  # resample a goal whose surroundings vary more than this (pillar, pit)
EPISODE_S = 30.0

PROGRESS_WEIGHT = 2.0  # per metre closer to the goal, along the walkable path (pathfield.py)
GOAL_BONUS = 10.0
CRASH_PENALTY = -10.0  # fall, or body or upper leg against terrain
ACTION_RATE_WEIGHT = -0.02
TIME_PENALTY = -0.005
REVERSE_WEIGHT = -0.12  # per m/s of backward command, per navigator step: backing up at full speed
# keeps about a third of its progress reward. The height map sees 4 m ahead and 2 m behind, and the
# first path-reward navigator learned to back round walls and hit them.


# -- Task ----------------------------------------------------------------------------------
def nav_terrain(walls: bool = True) -> dict:
    """Pillars and long walls it must go around, mixed bumps and pits it must judge, and the
    walker's ground. ``walls=False`` is the first navigator's mix."""
    obstacle = dict(platform_width=PLATFORM_WIDTH_M, horizontal_scale=0.1, border_width=0.25)
    share = (lambda old, new: new) if walls else (lambda old, new: old)
    terrain = {
        "flat": BoxFlatTerrainCfg(proportion=share(0.1, 0.05)),
        "pillars": HfDiscreteObstaclesTerrainCfg(
            proportion=share(0.3, 0.2), obstacle_height_mode="fixed", obstacle_height_range=(0.4, 0.6),
            obstacle_width_range=(0.3, 1.0), num_obstacles=14, **obstacle,
        ),
        "mixed": HfDiscreteObstaclesTerrainCfg(
            proportion=share(0.2, 0.15), obstacle_height_mode="choice", obstacle_height_range=(0.05, 0.5),
            obstacle_width_range=(0.3, 1.0), num_obstacles=20, **obstacle,
        ),
        "hills": HfHillsTerrainCfg(proportion=0.15, slope_range=HILLS_SLOPE_RANGE, num_hills=1),
        "rough": HfRandomUniformTerrainCfg(
            proportion=share(0.1, 0.08), noise_range=(0.0, 0.04), noise_step=0.005, border_width=0.25
        ),
        "slope_up": HfPyramidSlopedTerrainCfg(
            proportion=share(0.1, 0.07), slope_range=(0.0, 0.466), platform_width=PLATFORM_WIDTH_M, border_width=0.25
        ),
        "stairs_up": BoxInvertedPyramidStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.03, 0.12), step_width=0.28,
            platform_width=PLATFORM_WIDTH_M, border_width=1.0,
        ),
    }
    if walls:
        terrain["walls"] = BoxWallsTerrainCfg(proportion=0.25)
    return terrain


def _nav_spec() -> mujoco.MjSpec:
    spec = _rough_spec()
    spec.body(BASE_BODY_NAME).add_site(name=NAV_SCAN_SITE, pos=list(NAV_SCAN_CENTRE_M), group=5)
    return spec


def navigator_env_cfg(
    walker_task: str = "dog_hills", play: bool = False, by_type: bool = False,
    scan_size_m: float = NAV_SCAN_SIZE_M, walls: bool = True,
) -> ManagerBasedRlEnvCfg:
    """The walker's task, with the evaluation's fall rule, a random goal-friendly terrain, no
    command resampling of its own, and the navigator's wider height map. ``by_type`` lays the
    terrain out one type per column and difficulty by row, for evaluation."""
    cfg = TASKS[walker_task](play=play)
    cfg.episode_length_s = EPISODE_S
    cfg.events.pop("push_robot", None)
    for name in DOG_TRACKING_TERMINATIONS:
        cfg.terminations.pop(name, None)
    cfg.terminations["fell_over"] = FELL_OVER
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum.clear()

    terrain = cfg.scene.terrain
    terrain.terrain_generator = replace(
        terrain.terrain_generator, sub_terrains=nav_terrain(walls), curriculum=by_type, num_cols=10
    )
    terrain.max_init_terrain_level = None
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = replace(robot, spec_fn=_nav_spec)
    nav_scan = RayCastSensorCfg(
        name=NAV_SCAN,
        frame=ObjRef(type="site", name=NAV_SCAN_SITE, entity="robot"),
        ray_alignment="yaw",
        pattern=GridPatternCfg(size=(scan_size_m, scan_size_m), resolution=NAV_SCAN_RESOLUTION_M),
        max_distance=3.0,
        include_geom_groups=(0,),
    )
    cfg.scene.sensors = (*cfg.scene.sensors, nav_scan)

    twist = cfg.commands[COMMAND]
    twist.heading_command = False  # else the command term overwrites the yaw rate
    twist.ranges.heading = None
    twist.rel_heading_envs = 0.0
    twist.rel_standing_envs = 0.0
    twist.resampling_time_range = (1.0e6, 1.0e6)
    return cfg


# -- Environment ---------------------------------------------------------------------------
def _yaw(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class NavigatorEnv(VecEnv):
    """rsl_rl environment whose action is the walking command and whose step is 5 walker steps."""

    def __init__(self, env: ManagerBasedRlEnv, walker_checkpoint: str, device: str, path_progress: bool = True):
        """``path_progress=False``: progress in a straight line to the goal, as navigators up to
        model_1499 of 2026-11-10 were trained."""
        self.env = env
        self.device = torch.device(device)
        self.num_envs = env.num_envs
        self.num_actions = 3
        self.max_episode_length = math.ceil(env.max_episode_length / WALKER_STEPS)
        self.cfg = env.cfg

        walker_env = RslRlVecEnvWrapper(env)
        agent = go1_dog_ppo_cfg(experiment_name="walker", max_iterations=1)
        walker = MjlabOnPolicyRunner(walker_env, asdict(agent), device=device)
        walker.load(walker_checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
        self.walker = walker.get_inference_policy(device=device)
        self.walker_obs = walker_env.get_observations()

        self.robot = env.scene["robot"]
        self.twist_term = env.command_manager.get_term(COMMAND)
        self.nav_scan = env.scene[NAV_SCAN]
        self.base_contact = env.scene[BASE_GROUND_CONTACT]
        self.leg_contact = env.scene[LEG_GROUND_CONTACT]

        n, dev = self.num_envs, self.device
        self.twist = torch.zeros(n, 3, device=dev)
        self.twist_goal = torch.zeros(n, 3, device=dev)
        self.last_action = torch.zeros(n, 3, device=dev)
        self.goal = torch.zeros(n, 2, device=dev)
        self.previous_distance = torch.zeros(n, device=dev)
        self.goals_reached = torch.zeros(n, device=dev)

        # Terrain heights for goal checks come from a CPU copy with the robot moved out of the way.
        self.cpu_model = env.sim.mj_model
        self.cpu_data = mujoco.MjData(self.cpu_model)
        self.cpu_data.qpos[:3] = (1.0e4, 1.0e4, 1.0e4)
        mujoco.mj_forward(self.cpu_model, self.cpu_data)
        self.path_field = None
        if path_progress:
            heights, corner = terrain_heights(self.cpu_model, self.cpu_data, env.cfg.scene.terrain.terrain_generator)
            self.path_field = PathField(cost_grid(heights), corner, n, dev)
        self.generator = torch.Generator(device="cpu").manual_seed(0)
        self._new_goals(torch.arange(n, device=dev))

    # rsl_rl reads and randomises this at the start of training.
    @property
    def episode_length_buf(self) -> torch.Tensor:
        return torch.div(self.env.episode_length_buf, WALKER_STEPS, rounding_mode="floor")

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.env.episode_length_buf = value * WALKER_STEPS

    @property
    def unwrapped(self) -> ManagerBasedRlEnv:
        return self.env

    def _ground(self, x: float, y: float) -> float:
        geom_id = np.full(1, -1, dtype=np.int32)
        distance = mujoco.mj_ray(
            self.cpu_model, self.cpu_data, np.array([x, y, 10.0]), np.array([0.0, 0.0, -1.0]), None, True, -1, geom_id
        )
        return 10.0 - distance if geom_id[0] >= 0 else float("nan")

    def _new_goals(self, ids: torch.Tensor) -> None:
        if len(ids) == 0:
            return
        base = self.robot.data.root_link_pos_w[ids, :2].cpu()
        goals = torch.empty(len(ids), 2)
        ring = [(0.6 * math.cos(a), 0.6 * math.sin(a)) for a in [k * math.pi / 4 for k in range(8)]]
        for i in range(len(ids)):
            for _ in range(10):
                angle = float(torch.rand(1, generator=self.generator)) * 2 * math.pi
                low, high = GOAL_DISTANCE_M
                distance = low + float(torch.rand(1, generator=self.generator)) * (high - low)
                x = float(base[i, 0]) + distance * math.cos(angle)
                y = float(base[i, 1]) + distance * math.sin(angle)
                heights = [self._ground(x + dx, y + dy) for dx, dy in [(0.0, 0.0), *ring]]
                if all(h == h for h in heights) and max(heights) - min(heights) < GOAL_FLATNESS_M:
                    break
            goals[i] = torch.tensor([x, y])
        self.set_goals(ids, goals.to(self.device))

    def set_goals(self, ids: torch.Tensor, goals: torch.Tensor) -> None:
        """Give robots ``ids`` these goals; scripts that fix the goal call this."""
        self.goal[ids] = goals
        if self.path_field is not None:
            self.path_field.set_goals(ids, goals)
        self.previous_distance[ids] = self._progress_distance()[ids]

    def _progress_distance(self) -> torch.Tensor:
        """Distance to the goal that progress is measured in: along the path, or straight."""
        xy = self.robot.data.root_link_pos_w[:, :2]
        if self.path_field is None:
            return torch.linalg.norm(self.goal - xy, dim=1)
        return self.path_field.distance(xy)

    def _goal_in_body(self) -> tuple[torch.Tensor, torch.Tensor]:
        offset = self.goal - self.robot.data.root_link_pos_w[:, :2]
        yaw = _yaw(self.robot.data.root_link_quat_w)
        c, s = torch.cos(yaw), torch.sin(yaw)
        local = torch.stack((c * offset[:, 0] + s * offset[:, 1], -s * offset[:, 0] + c * offset[:, 1]), dim=1)
        return local, torch.linalg.norm(offset, dim=1)

    def _scan(self) -> torch.Tensor:
        data = self.nav_scan.data
        base_z = self.robot.data.root_link_pos_w[:, 2:3]
        heights = (base_z - data.hit_pos_w[..., 2] - NAV_SCAN_OFFSET_M).clamp(-1.0, 1.0)
        return torch.where(data.distances < 0, torch.ones_like(heights), heights)  # no hit: a deep hole

    def get_observations(self) -> TensorDict:
        local, distance = self._goal_in_body()
        data = self.robot.data
        nav = torch.cat(
            (
                (local / 4.0).clamp(-2.0, 2.0),
                (distance / 4.0).clamp(max=2.0)[:, None],
                data.root_link_lin_vel_b[:, :2],
                data.root_link_ang_vel_b[:, 2:3],
                data.projected_gravity_b,
                self.twist,
                self.last_action,
                self._scan(),
            ),
            dim=1,
        )
        return TensorDict({"actor": nav, "critic": nav}, batch_size=[self.num_envs])

    def _crashed(self) -> torch.Tensor:
        base = (self.base_contact.data.found.reshape(self.num_envs, -1) > 0).any(dim=1)
        legs = (self.leg_contact.data.found.reshape(self.num_envs, -1) > 0).any(dim=1)
        return base | legs

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        action = actions.clamp(-1.0, 1.0)
        low, high = VX_RANGE
        self.twist_goal = torch.stack(
            ((low + high) / 2 + (high - low) / 2 * action[:, 0], VY_MAX * action[:, 1], YAW_MAX * action[:, 2]), dim=1
        )
        reward = ACTION_RATE_WEIGHT * (action - self.last_action).square().sum(dim=1) + TIME_PENALTY
        reward += REVERSE_WEIGHT * (-self.twist_goal[:, 0]).clamp(min=0.0)
        self.last_action = action
        done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_out = torch.zeros_like(done)
        crashed_any = torch.zeros_like(done)
        reached = torch.zeros_like(done)
        limit = TWIST_RATE * self.env.step_dt
        for _ in range(WALKER_STEPS):
            self.twist = self.twist + (self.twist_goal - self.twist).clamp(-limit, limit)
            self.twist_term.vel_command_b[:] = self.twist
            self.twist_term.is_standing_env[:] = False
            self.walker_obs["actor"][:, TWIST_SLICE] = self.twist
            with torch.no_grad():
                joint_action = self.walker(self.walker_obs)
            obs, _, terminated, truncated, _ = self.env.step(joint_action)
            self.walker_obs = TensorDict(obs, batch_size=[self.num_envs])
            ended = (terminated | truncated) & ~done
            crashed = self._crashed() & ~done & ~ended
            # A collision ends the episode here; the walker's task only ends it for the base.
            if crashed.any():
                ids = crashed.nonzero().flatten()
                self.env.reset(env_ids=ids)
                self.walker_obs = TensorDict(self.env.observation_manager.compute(), batch_size=[self.num_envs])
            local, distance = self._goal_in_body()
            progress_distance = self._progress_distance()
            live = ~done & ~ended & ~crashed
            reward += torch.where(live, PROGRESS_WEIGHT * (self.previous_distance - progress_distance), torch.zeros_like(reward))
            self.previous_distance = torch.where(live, progress_distance, self.previous_distance)
            hit = live & (distance < GOAL_RADIUS_M)
            reward += GOAL_BONUS * hit
            self.goals_reached += hit
            reached |= hit
            self._new_goals(hit.nonzero().flatten())
            fell = ended & terminated
            reward += CRASH_PENALTY * (fell | crashed)
            crashed_any |= fell | crashed
            time_out |= ended & truncated & ~terminated
            new = (ended | crashed).nonzero().flatten()
            if len(new):
                self.twist[new] = 0.0
                self.last_action[new] = 0.0
                self._new_goals(new)
            done |= ended | crashed
        finished = done.nonzero().flatten()
        log = {"Nav/crash_rate": crashed_any.float().mean(), "Nav/goal_rate": reached.float().mean()}
        if len(finished):
            log["Nav/goals_per_episode"] = self.goals_reached[finished].mean()
        extras = {"time_outs": time_out, "log": log}
        self.goals_reached[finished] = 0.0
        return self.get_observations(), reward, done.long(), extras

    def close(self) -> None:
        self.env.close()


# -- Training ------------------------------------------------------------------------------
def navigator_ppo_cfg(max_iterations: int, memory: bool = True) -> RslRlOnPolicyRunnerCfg:
    """``memory``: a GRU before the MLP, so the navigator can remember which way it already tried
    (which end of a wall it is heading for) after the wall's end leaves its height map."""
    if memory:
        model = dict(class_name="RNNModel", rnn_type="gru", rnn_hidden_dim=256, hidden_dims=(256, 128))
        steps = 48  # 4.8 s per update: the window the GRU learns from
    else:
        model = dict(hidden_dims=(256, 128, 64))
        steps = 24  # 2.4 s of navigation (120 walker steps) per robot and update
    return RslRlOnPolicyRunnerCfg(
        experiment_name="testudog_navigator",
        max_iterations=max_iterations,
        num_steps_per_env=steps,
        save_interval=100,
        logger="tensorboard",
        obs_groups={"actor": ("actor",), "critic": ("critic",)},
        actor=RslRlModelCfg(
            obs_normalization=True, **model,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
        ),
        critic=RslRlModelCfg(obs_normalization=True, **model),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.005, gamma=0.99, lam=0.95, learning_rate=5.0e-4),
    )


def checkpoint_variant(path: str) -> dict:
    """Map size and memory of a saved navigator, read from its weights: the first navigator
    (model_999 of 2026-11-08) has a 4 m map and no memory."""
    actor = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    inputs = actor["obs_normalizer._mean"].shape[-1]
    side = math.isqrt(inputs - NAV_OWN_INPUTS)
    assert side * side == inputs - NAV_OWN_INPUTS, f"unexpected navigator input size {inputs}"
    return {"scan_size_m": round((side - 1) * NAV_SCAN_RESOLUTION_M, 3),
            "memory": any(key.startswith("rnn.") for key in actor)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("walker_checkpoint")
    parser.add_argument("--walker-task", default="dog_hills", choices=sorted(TASKS))
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--log-root", default="runs")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", help="navigator checkpoint to continue from (its map size and memory are used)")
    parser.add_argument("--map-size", type=float, default=NAV_SCAN_SIZE_M, help="height map side in metres")
    parser.add_argument("--no-memory", action="store_true", help="plain MLP, as the first navigator")
    parser.add_argument("--no-walls", action="store_true", help="the first navigator's terrain mix")
    parser.add_argument("--straight-progress", action="store_true",
                        help="reward progress in a straight line, not along the walkable path")
    args = parser.parse_args()

    variant = {"scan_size_m": args.map_size, "memory": not args.no_memory}
    if args.resume:
        variant = checkpoint_variant(args.resume)
    cfg = navigator_env_cfg(args.walker_task, scan_size_m=variant["scan_size_m"], walls=not args.no_walls)
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    nav_env = NavigatorEnv(env, args.walker_checkpoint, args.device, path_progress=not args.straight_progress)
    agent = navigator_ppo_cfg(args.iterations, memory=variant["memory"])
    log_dir = os.path.join(args.log_root, agent.experiment_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    runner = MjlabOnPolicyRunner(nav_env, asdict(agent), log_dir=log_dir, device=args.device)
    if args.resume:
        runner.load(args.resume, map_location=args.device)
    print("navigator inputs", nav_env.get_observations()["actor"].shape[1], variant, "walls", not args.no_walls, "path progress", not args.straight_progress,
          "log dir", log_dir, flush=True)
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
