"""Unitree Go1 tasks for retargeted dog motion: tracking it, then using it as a warm-start.

Two stages, both in mjlab:

1. ``Testudog-Go1-DogTracking``: mjlab's BeyondMimic tracking task on the Go1. The
   policy follows the retargeted clip (``testudog.retarget.retarget_dog`` output) as
   closely as physics allows. The actor never sees a global position (no
   ``motion_anchor_pos_b`` or ``base_lin_vel``), only things a real robot can measure.

2. ``Testudog-Go1-DogWarmStart-Velocity``: the actual task (here: follow a velocity
   command), started from the stage-1 policy (``testudog.rl.mjlab.warm_start``).
   The actor input is stage 1's, in the same order, plus the 3-value velocity command at
   the end, so the stage-1 weights load with zero weights on the new inputs: at
   iteration 0 the policy moves exactly like the tracking policy did.

   What changes in stage 2:
   - the reference clip loops in place instead of resetting the robot at its end, and
     is re-anchored under the robot every step (xy and heading follow the robot), so it
     acts as a gait and style reference while the robot goes where it is commanded;
   - the anchor observations compare against that re-anchored reference (same size and
     meaning as in stage 1 whenever stage 1 was tracking well);
   - rewards: velocity tracking (main), relative body pose to the clip at half weight
     (style), global clip position, heading and velocity rewards removed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch

from mjlab.asset_zoo.robots import GO1_ACTION_SCALE, get_go1_robot_cfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import matrix_from_quat, subtract_frame_transforms

DEFAULT_MOTION = str(Path(__file__).resolve().parents[3] / "data" / "motions" / "go1_dog_trot.npz")

LEGS = ("FR", "FL", "RR", "RL")
# Tracked bodies; the first one must be the floating base (the command writes it as the root).
BODY_NAMES = ("trunk", *(f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf")))
CALF_NAMES = tuple(f"{leg}_calf" for leg in LEGS)

# Go1 trunk stands at 0.28 m; mjlab's G1 thresholds (0.25 m) would let it lie down.
HEIGHT_THRESHOLD = 0.15


def go1_dog_tracking_env_cfg(motion_file: str = DEFAULT_MOTION, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 1: track the retargeted dog clip on the Go1."""
    cfg = make_tracking_env_cfg()
    cfg.scene.entities = {"robot": get_go1_robot_cfg()}
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
    )
    cfg.sim.nconmax = None
    cfg.sim.njmax = 300

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = GO1_ACTION_SCALE

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = motion_file
    motion_cmd.anchor_body_name = "trunk"
    motion_cmd.body_names = BODY_NAMES

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = r"^[FR][LR]_foot_collision$"
    cfg.events["base_com"].params["asset_cfg"].body_names = ("trunk",)

    cfg.terminations["anchor_pos"].params["threshold"] = HEIGHT_THRESHOLD
    cfg.terminations["ee_body_pos"].params["threshold"] = HEIGHT_THRESHOLD
    cfg.terminations["ee_body_pos"].params["body_names"] = CALF_NAMES

    cfg.viewer.body_name = "trunk"
    cfg.viewer.distance = 1.5

    # No global position on the real robot: drop it from the actor.
    actor = cfg.observations["actor"]
    cfg.observations["actor"] = ObservationGroupCfg(
        terms={k: v for k, v in actor.terms.items() if k not in ("motion_anchor_pos_b", "base_lin_vel")},
        concatenate_terms=True,
        enable_corruption=True,
    )

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        motion_cmd.pose_range = {}
        motion_cmd.velocity_range = {}
        motion_cmd.sampling_mode = "start"

    return cfg


@dataclass(kw_only=True)
class LoopingMotionCommandCfg(MotionCommandCfg):
    """Motion command whose clip wraps around without teleporting the robot."""

    def build(self, env: ManagerBasedRlEnv) -> LoopingMotionCommand:
        return LoopingMotionCommand(self, env)


class LoopingMotionCommand(MotionCommand):
    """The robot is put in the clip's pose only at episode start; after that the clip loops."""

    def _update_command(self):
        self.time_steps = (self.time_steps + 1) % self.motion.time_step_total
        self.update_relative_body_poses()


def motion_anchor_pos_rel_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """``motion_anchor_pos_b`` against the reference re-anchored under the robot."""
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    i = command.motion_anchor_body_index
    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.body_pos_relative_w[:, i],
        command.body_quat_relative_w[:, i],
    )
    return pos.view(env.num_envs, -1)


def motion_anchor_ori_rel_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """``motion_anchor_ori_b`` against the re-anchored reference: roll and pitch error only."""
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    i = command.motion_anchor_body_index
    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.body_pos_relative_w[:, i],
        command.body_quat_relative_w[:, i],
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


def go1_dog_warm_start_velocity_env_cfg(motion_file: str = DEFAULT_MOTION, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 2: velocity following, warm-started from the stage-1 tracking policy."""
    cfg = go1_dog_tracking_env_cfg(motion_file, play=play)
    cfg.episode_length_s = int(1e9) if play else 20.0

    old = cfg.commands["motion"]
    assert isinstance(old, MotionCommandCfg)
    cfg.commands["motion"] = LoopingMotionCommandCfg(
        entity_name=old.entity_name,
        resampling_time_range=old.resampling_time_range,
        debug_vis=old.debug_vis,
        pose_range=old.pose_range,
        velocity_range=old.velocity_range,
        joint_position_range=old.joint_position_range,
        motion_file=old.motion_file,
        anchor_body_name=old.anchor_body_name,
        body_names=old.body_names,
        sampling_mode="start" if play else "uniform",
    )
    cfg.commands["twist"] = UniformVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(3.0, 8.0),
        debug_vis=True,
        ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.3, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.5, 0.5)),
    )

    # Same inputs in the same order as stage 1, anchor terms re-anchored; the command goes last.
    rel_funcs = {"motion_anchor_pos_b": motion_anchor_pos_rel_b, "motion_anchor_ori_b": motion_anchor_ori_rel_b}
    for group in cfg.observations.values():
        for name, term in group.terms.items():
            if name in rel_funcs:
                term.func = rel_funcs[name]
        group.terms["twist"] = ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "twist"})

    for name in ("motion_global_root_pos", "motion_global_root_ori", "motion_body_lin_vel", "motion_body_ang_vel"):
        cfg.rewards.pop(name)
    cfg.rewards["motion_body_pos"].weight = 0.5
    cfg.rewards["motion_body_ori"].weight = 0.5
    cfg.rewards["track_linear_velocity"] = RewardTermCfg(
        func=velocity_mdp.track_linear_velocity, weight=2.0, params={"command_name": "twist", "std": math.sqrt(0.25)}
    )
    cfg.rewards["track_angular_velocity"] = RewardTermCfg(
        func=velocity_mdp.track_angular_velocity, weight=1.0, params={"command_name": "twist", "std": math.sqrt(0.5)}
    )
    return cfg


def go1_dog_ppo_cfg(experiment_name: str, max_iterations: int) -> RslRlOnPolicyRunnerCfg:
    """mjlab's tracking PPO settings (512-256-128 ELU, adaptive LR)."""
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    cfg.experiment_name = experiment_name
    cfg.max_iterations = max_iterations
    cfg.logger = "tensorboard"
    return cfg
