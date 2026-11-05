"""Stage 2: the deployable student, distilled from the Stage 1 teacher.

The same rough-terrain task as fine-tune 3 (per-joint action scale hip 0.25,
thigh 0.5, knee 0.8 rad), with two observation groups instead of actor/critic:

- ``teacher``: exactly the teacher's actor input (56 body values, exact height
  scan, 26 privileged values = 575), clean. Read by the frozen teacher only.
- ``student``: what the robot will have: the 56 body values, noisy as in
  training, and a height scan corrupted like an L2 elevation map
  (``mdp.noisy_height_scan``) and delayed 100-300 ms (5-15 policy steps). No
  privileged values (549).

The student drives the robot (DAgger) and learns to output the teacher's action;
see testudog.rl.mjlab.distill. The map corruption ramps from none to full over
``NOISE_RAMP_ITERATIONS``, so it first learns to copy, then to cope.
"""

from __future__ import annotations

import copy
import re
from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from testudog.control_law import HOME_JOINT_QPOS
from testudog.rl import policy_contract as contract
from testudog.rl.mjlab import mdp
from testudog.rl.mjlab.commands import SlowOnTerrainVelocityCommandCfg
from testudog.rl.mjlab.env_cfg import COMMAND, JOINT_ORDER
from testudog.rl.mjlab.env_cfg_rough import (
    FT2_ACTION_SCALE,
    TERRAIN_SCAN,
    testudog_rough_teacher_ft3_env_cfg,
    testudog_rough_teacher_ft4_env_cfg,
)

PROPRIO_TERMS = (
    "base_ang_vel", "projected_gravity", "command", "joint_pos",
    "joint_vel", "last_action", "base_lin_vel", "gait_phase",
)  # the 56-dim contract, in order

NOISE_RAMP_ITERATIONS = 1000
STEPS_PER_ITERATION = 24
CONTROL_HZ = 50
MAP_DELAY_MS = (100, 300)

# L2 elevation-map error model (docs/perceptive_policy.html, Stage 2).
L2_MAP_NOISE = {
    "cell_std": 0.02,  # L2 range accuracy <= 2 cm
    "max_drift": 0.05,  # odometry height drift
    "drift_step": 0.002,  # random walk per policy step
    "max_shift": 0.03,  # pose error, m
    "max_yaw_deg": 3.0,
    "max_missing": 0.20,  # L2 is denser than the L1: 0-20 % of cells
    "outlier_prob": 0.01,
    "outlier_size": 0.20,
}


def _student_group(actor: ObservationGroupCfg, *, play: bool, strength: float = 0.0) -> ObservationGroupCfg:
    """The student's input built from the teacher's actor group: its 56 body values
    and the L2-style noisy, delayed height scan, at map-noise ``strength``."""
    terms = {name: copy.deepcopy(actor.terms[name]) for name in PROPRIO_TERMS}
    terms["height_scan"] = ObservationTermCfg(
        func=mdp.noisy_height_scan,
        params={
            "sensor_name": TERRAIN_SCAN,
            "offset": contract.HEIGHT_SCAN_OFFSET_M,
            "clip": contract.HEIGHT_SCAN_CLIP_M,
            **L2_MAP_NOISE,
            "strength": strength,
        },
        delay_min_lag=MAP_DELAY_MS[0] * CONTROL_HZ // 1000,
        delay_max_lag=MAP_DELAY_MS[1] * CONTROL_HZ // 1000,
        delay_hold_prob=0.8,  # latency changes slowly
    )
    return ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=not play)


def testudog_student_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = testudog_rough_teacher_ft3_env_cfg(play=play)
    actor = cfg.observations["actor"]

    teacher = copy.deepcopy(actor)
    teacher.enable_corruption = False
    cfg.observations = {"student": _student_group(actor, play=play), "teacher": teacher}

    if not play:
        cfg.curriculum["map_noise"] = CurriculumTermCfg(
            func=mdp.noise_ramp,
            params={
                "group_name": "student",
                "term_name": "height_scan",
                "ramp_steps": NOISE_RAMP_ITERATIONS * STEPS_PER_ITERATION,
            },
        )
    return cfg


def testudog_student_ppo_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 2b: the distilled student trained further by PPO on its own reward, so it
    can do better than the teacher it copied (stairs up >= 12.8 cm, which the teacher
    also fails). Fine-tune 4's stairs-heavy terrain mix. The actor is the student
    input at full map noise; the critic keeps the teacher's privileged critic input,
    so the teacher's value network can warm-start it (student_to_ppo.py)."""
    cfg = testudog_rough_teacher_ft4_env_cfg(play=play)
    cfg.observations = {
        "actor": _student_group(cfg.observations["actor"], play=play, strength=1.0),
        "critic": cfg.observations["critic"],
    }
    return cfg


# -- Stage 2c: climbing fine-tune of the PPO student ------------------------------
# Stage 2b's model_2999 gets up 12.8 cm steps only on momentum (0 / 16 / 53 % at 0.3 /
# 0.5 / 0.8 m/s) and its knees run bang-bang (raw outputs ~+-5, 95 % at the clip).
# A first attempt kept the swing-arc reward on in front of steps: it paid for
# stepping in place, and stairs up 10.3 cm fell from 100 % to 22 % (job 8150891).
# So this pays for height gained, not for foot motion (mdp.climb_progress).
CLIMB_WEIGHT = 500.0  # a 12.8 cm step pays 500 * 0.128 * 0.02 s = 1.3, about 0.6 s of full tracking
SLOW_PROB = 0.4  # share of commands on stair tiles made slow and straight
SLOW_LIN_VEL_X = (0.15, 0.5)
OVER_CLIP_WEIGHT = -0.02  # per unit of raw output past +-1, summed over joints (~21 at the start)


def testudog_student_climb_env_cfg(*, play: bool = False, slow_commands: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 2b's task plus the climb reward and the over-clip penalty, and with
    ``slow_commands`` extra slow straight commands on stairs. The clip moves from
    rsl_rl (clip_actions) into the action term, so the penalty can see the raw
    output; ``last_action`` stays clipped, as the student has always seen it."""
    cfg = testudog_student_ppo_env_cfg(play=play)

    swing = cfg.rewards["foot_swing_height"].params
    cfg.rewards["climb_progress"] = RewardTermCfg(
        func=mdp.climb_progress,
        weight=CLIMB_WEIGHT,
        params={k: swing[k] for k in ("sensor_name", "command_name", "command_threshold", "asset_cfg")},
    )

    if slow_commands:
        old = cfg.commands[COMMAND]
        cfg.commands[COMMAND] = SlowOnTerrainVelocityCommandCfg(
            **{f.name: getattr(old, f.name) for f in fields(old) if f.init},
            slow_prob=0.0 if play else SLOW_PROB,
            slow_lin_vel_x=SLOW_LIN_VEL_X,
        )

    action = cfg.actions["joint_pos"]
    scale = {name: next(v for pat, v in FT2_ACTION_SCALE.items() if re.fullmatch(pat, name)) for name in JOINT_ORDER}
    action.clip = {
        name: (home - scale[name], home + scale[name])
        for name, home in zip(JOINT_ORDER, HOME_JOINT_QPOS, strict=True)
    }
    for group in cfg.observations.values():
        if "last_action" in group.terms:
            group.terms["last_action"] = copy.deepcopy(group.terms["last_action"])
            group.terms["last_action"].func = mdp.last_action_clipped
    cfg.rewards["action_beyond_clip"] = RewardTermCfg(
        func=mdp.action_beyond_clip, weight=OVER_CLIP_WEIGHT, params={"action_name": "joint_pos"}
    )
    return cfg
