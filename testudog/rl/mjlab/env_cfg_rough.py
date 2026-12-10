"""Rough-terrain joystick walking for Testudog in mjlab: the Stage 1 privileged teacher.

The mjlab counterpart of testudog/lab/env_cfg_rough.py, built on the flat task in
env_cfg.py with the primitive collision model (every link can touch the ground).
What changes:

- the ground is mjlab's terrain generator: 10 difficulty rows, one column per
  terrain type, and the game-inspired curriculum that moves each env up or down
  a row on reset (``terrain_levels_vel``);
- the actor input grows from the 56-dim contract to 56 + 493 + 26: an exact
  ray-cast height scan (29 x 17 at 5 cm, ``rl.policy_contract``), then
  simulation-only state the deployed student will not see;
- every foot-height reward measures height above the terrain under the foot;
- new terms: stumble and thigh/shoulder contact penalties, base height above the
  terrain under the hips; base contact (base or the L2 housing) ends the episode,
  and leaving the generated terrain ends it as a time-out.

Differences from the Isaac Lab task: mjlab has no gap terrain (a random box
grid stands in for it), and the flat mjlab task has no GaitLift v2 shaping
(per-joint action scale, 0.45 s trot, Raibert placement, scuff ramp, 200 Hz
stream), so neither does this one.
"""

from __future__ import annotations

import math
from dataclasses import replace

import mujoco

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    RayCastSensorCfg,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains import config as terrains
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from testudog.control_law import HOME_BASE_QPOS, HOME_JOINT_QPOS, JOINT_ORDER
from testudog.rl import policy_contract as contract
from testudog.rl.control import BASE_BODY_NAME, FOOT_SITE_NAMES, LEG_CORNERS
from testudog.rl.mjlab import mdp
from testudog.rl.mjlab.asset import get_primitive_spec
from testudog.rl.mjlab.env_cfg import (
    COMMAND,
    COMMAND_STAGES,
    CONTACT_SENSOR,
    testudog_velocity_env_cfg,
)

TILE_SIZE_M = 5.0
TERRAIN_ROWS = 10  # difficulty levels
MAX_INIT_TERRAIN_LEVEL = 2
# Flat square at every tile centre; resets put the base within +-0.5 m of it.
PLATFORM_WIDTH_M = 2.0
HF_SCALE_M = 0.05  # heightfield cell, = height scan resolution
MAX_SLOPE = math.tan(math.radians(25.0))

# Commands: share of robots that turn to and hold a random heading (the rest keep
# random yaw rates), share that walk straight ahead at >= 0.3 m/s, and the yaw
# rate per radian of heading error (clipped to the ang_vel_z range).
REL_HEADING_ENVS = 0.8
REL_FORWARD_ENVS = 0.2
HEADING_STIFFNESS = 0.5
# Gait rewards are scaled by exp(-tracking error^2 / GAIT_GATE_STD^2).
GAIT_GATE_STD = 0.3

# Sized for Testudog: 0.35 m base height, 8 cm of foot lift, 3 cm foot radius.
# Ranges go from row 0 (easy) to row 9 (hard).
_SUB_TERRAINS = {
    "flat": terrains.flat(proportion=0.10),
    "random_rough": terrains.random_rough(
        proportion=0.15, noise_range=(0.0, 0.04), noise_step=0.005,
        horizontal_scale=HF_SCALE_M, scale_with_difficulty=True,
    ),
    "slope_up": terrains.hf_pyramid_slope(
        proportion=0.10, slope_range=(0.0, MAX_SLOPE), platform_width=PLATFORM_WIDTH_M,
        horizontal_scale=HF_SCALE_M,
    ),
    "slope_down": terrains.hf_pyramid_slope_inv(
        proportion=0.10, slope_range=(0.0, MAX_SLOPE), platform_width=PLATFORM_WIDTH_M,
        horizontal_scale=HF_SCALE_M,
    ),
    "stairs_down": terrains.pyramid_stairs(
        proportion=0.15, step_height_range=(0.03, 0.14), step_width=0.28,
        platform_width=PLATFORM_WIDTH_M,
    ),
    "stairs_up": terrains.pyramid_stairs_inv(
        proportion=0.15, step_height_range=(0.03, 0.14), step_width=0.28,
        platform_width=PLATFORM_WIDTH_M,
    ),
    "obstacles": terrains.discrete_obstacles(
        proportion=0.15, obstacle_width_range=(0.2, 0.6), obstacle_height_range=(0.02, 0.10),
        num_obstacles=40, platform_width=PLATFORM_WIDTH_M, horizontal_scale=HF_SCALE_M,
    ),
    # mjlab has no gap terrain; uneven 30 cm blocks are the closest stand-in.
    "box_grid": terrains.box_random_grid(
        proportion=0.10, grid_width=0.3, grid_height_range=(0.0, 0.06),
        platform_width=PLATFORM_WIDTH_M,
    ),
}

TESTUDOG_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(TILE_SIZE_M, TILE_SIZE_M),
    border_width=20.0,
    num_rows=TERRAIN_ROWS,
    num_cols=len(_SUB_TERRAINS),  # mjlab gives each terrain type one column
    curriculum=True,
    sub_terrains=_SUB_TERRAINS,
    add_lights=True,
)

# The ray grid is centred on a site at the middle of the scan's x range.
SCAN_ORIGIN_SITE = "height_scan_origin"
_SCAN_X, _SCAN_Y = contract.HEIGHT_SCAN_X_RANGE_M, contract.HEIGHT_SCAN_Y_RANGE_M
SHOULDER_BODY_NAMES = tuple(f"{corner}_shoulder" for corner in LEG_CORNERS)

TERRAIN_SCAN = "terrain_scan"
FOOT_HEIGHT_SCAN = "foot_height_scan"
HIP_HEIGHT_SCAN = "hip_height_scan"
LEG_GROUND_CONTACT = "leg_ground_contact"
BASE_GROUND_CONTACT = "base_ground_contact"


def _rough_spec() -> mujoco.MjSpec:
    """The primitive model plus the height-scan origin site on the base."""
    spec = get_primitive_spec()
    x = 0.5 * (_SCAN_X[0] + _SCAN_X[1])
    y = 0.5 * (_SCAN_Y[0] + _SCAN_Y[1])
    spec.body(BASE_BODY_NAME).add_site(name=SCAN_ORIGIN_SITE, pos=[x, y, 0.0], group=5)
    return spec


def _sensors() -> tuple:
    terrain_only = (0,)
    terrain_scan = RayCastSensorCfg(
        name=TERRAIN_SCAN,
        frame=ObjRef(type="site", name=SCAN_ORIGIN_SITE, entity="robot"),
        ray_alignment="yaw",
        pattern=GridPatternCfg(
            size=(_SCAN_X[1] - _SCAN_X[0], _SCAN_Y[1] - _SCAN_Y[0]),
            resolution=contract.HEIGHT_SCAN_RESOLUTION_M,
        ),
        max_distance=2.0,
        include_geom_groups=terrain_only,
    )
    # Ground under each foot: the highest of five hits within 4 cm (reduction
    # "min" of site_z - hit_z), so a foot on a step edge reads the step.
    foot_height_scan = TerrainHeightSensorCfg(
        name=FOOT_HEIGHT_SCAN,
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITE_NAMES),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=4),
        ray_alignment="yaw",
        max_distance=1.0,
        include_geom_groups=terrain_only,
    )
    hip_height_scan = TerrainHeightSensorCfg(
        name=HIP_HEIGHT_SCAN,
        frame=tuple(ObjRef(type="body", name=b, entity="robot") for b in SHOULDER_BODY_NAMES),
        pattern=RingPatternCfg.single_ring(radius=0.05, num_samples=4),
        ray_alignment="yaw",
        reduction="mean",
        max_distance=2.0,
        include_geom_groups=terrain_only,
    )
    leg_ground = ContactSensorCfg(
        name=LEG_GROUND_CONTACT,
        primary=ContactMatch(mode="body", pattern=(".*_thigh", ".*_shoulder"), entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    # The L2 housing hangs under the base and is the lowest point of the torso.
    base_ground = ContactSensorCfg(
        name=BASE_GROUND_CONTACT,
        primary=ContactMatch(mode="body", pattern=(BASE_BODY_NAME, "lidar"), entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    return terrain_scan, foot_height_scan, hip_height_scan, leg_ground, base_ground


def _feet_sites() -> SceneEntityCfg:
    return SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES, preserve_order=True)


def _privileged_terms() -> dict[str, ObservationTermCfg]:
    """Simulation-only state the teacher may use and the student must infer (26)."""
    return {
        "foot_contact": ObservationTermCfg(
            func=velocity_mdp.foot_contact, params={"sensor_name": CONTACT_SENSOR}
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=velocity_mdp.foot_contact_forces, params={"sensor_name": CONTACT_SENSOR}
        ),
        "foot_clearance": ObservationTermCfg(
            func=mdp.foot_height,
            params={"asset_cfg": _feet_sites(), "height_sensor_name": FOOT_HEIGHT_SCAN},
        ),
        "base_com": ObservationTermCfg(func=mdp.base_com),
        "motor_strength": ObservationTermCfg(func=mdp.motor_strength),
    }


def testudog_rough_teacher_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the Stage 1 task. ``play=True`` turns off noise, pushes, randomization
    and the curriculum, and spreads the robots over a small random terrain."""
    cfg = testudog_velocity_env_cfg(play=play, primitive=True)

    # -- Scene ----------------------------------------------------------------
    cfg.scene.entities["robot"] = replace(cfg.scene.entities["robot"], spec_fn=_rough_spec)
    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=replace(TESTUDOG_ROUGH_TERRAINS_CFG),
        max_init_terrain_level=MAX_INIT_TERRAIN_LEVEL,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + _sensors()

    # -- Observations ---------------------------------------------------------
    # Actor: the 56-dim contract first, then the scan, then privileged state.
    height_scan = ObservationTermCfg(
        func=mdp.height_scan,
        params={
            "sensor_name": TERRAIN_SCAN,
            "offset": contract.HEIGHT_SCAN_OFFSET_M,
            "clip": contract.HEIGHT_SCAN_CLIP_M,
        },
    )
    actor = cfg.observations["actor"].terms
    actor["height_scan"] = height_scan
    actor.update(_privileged_terms())

    critic = cfg.observations["critic"].terms
    critic["foot_height"] = ObservationTermCfg(
        func=mdp.foot_height,
        params={"asset_cfg": _feet_sites(), "height_sensor_name": FOOT_HEIGHT_SCAN},
    )
    critic["height_scan"] = height_scan
    for name, term in _privileged_terms().items():
        critic.setdefault(name, term)

    # -- Commands -------------------------------------------------------------
    # Run 1 (2026-10-20) stalled: random yaw-rate commands walk the robot in
    # circles, so even a good walker rarely ended 2.5 m from its start and the
    # terrain curriculum never promoted it (flat terrain averaged row 2 of 9).
    # Heading commands hold a direction, so walking well means walking outward.
    twist = cfg.commands[COMMAND]
    twist.heading_command = True
    twist.ranges.heading = (-math.pi, math.pi)
    twist.heading_control_stiffness = HEADING_STIFFNESS
    twist.rel_heading_envs = REL_HEADING_ENVS
    twist.rel_forward_envs = REL_FORWARD_ENVS

    # -- Rewards --------------------------------------------------------------
    for name in ("foot_clearance", "foot_swing_height", "gait_swing_arc"):
        cfg.rewards[name].params["height_sensor_name"] = FOOT_HEIGHT_SCAN
    # Run 1 also trotted in place at the first stair: the gait rewards paid for
    # stepping whether or not the base moved. Pay them only while it follows the
    # command (Isaac Lab GaitLift v3).
    for name in ("gait_contact_timing", "gait_swing_arc"):
        cfg.rewards[name].params["gate_std"] = GAIT_GATE_STD
    cfg.rewards["stumble"] = RewardTermCfg(
        func=mdp.feet_stumble, weight=-1.0, params={"sensor_name": CONTACT_SENSOR}
    )
    cfg.rewards["leg_contact"] = RewardTermCfg(
        func=velocity_mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": LEG_GROUND_CONTACT, "force_threshold": 1.0},
    )
    cfg.rewards["base_height"] = RewardTermCfg(
        func=mdp.base_height_terrain_l2,
        weight=-20.0,
        params={
            "target_height": HOME_BASE_QPOS[2],
            "hip_height_sensor_name": HIP_HEIGHT_SCAN,
            "asset_cfg": SceneEntityCfg("robot", body_names=SHOULDER_BODY_NAMES, preserve_order=True),
        },
    )

    # -- Terminations and curriculum ------------------------------------------
    cfg.terminations["base_contact"] = TerminationTermCfg(
        func=velocity_mdp.illegal_contact,
        params={"sensor_name": BASE_GROUND_CONTACT, "force_threshold": 1.0},
    )
    cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
        func=velocity_mdp.out_of_terrain_bounds, time_out=True
    )
    if not play:
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
            func=velocity_mdp.terrain_levels_vel, params={"command_name": COMMAND}
        )

    # -- Simulation -----------------------------------------------------------
    # Every primitive link can now touch stairs and blocks. Per robot; 256 ran
    # out of memory at 4096 robots on an 11 GB GPU.
    cfg.sim.nconmax = 96
    cfg.sim.contact_sensor_maxmatch = 96

    if play:
        generator = cfg.scene.terrain.terrain_generator
        generator.curriculum = False
        generator.num_rows = 5
        generator.border_width = 10.0
        cfg.scene.terrain.max_init_terrain_level = None
        cfg.terminations.pop("out_of_terrain_bounds", None)

    _check_scan_size(cfg)
    return cfg


# -- Fine-tune (run 3): taller steps, working box terrain ------------------------
# Run 2's model_5700 climbed 8 cm steps but stalled at 10 cm and above: the swing
# rewards aim every foot 8 cm above the ground under it, whatever is ahead. And
# the box grid never left row 0: mjlab leaves a deep slot between its 2 m
# platform and the 30 cm grid, which the robot treats as a cliff.
FT_MAX_STEP_RISE = 0.10  # extra swing height in front of a step, m
FT_STEP_LOOKAHEAD = 0.25  # how far ahead of each foot to look for it, m
FT_MAX_INIT_TERRAIN_LEVEL = 5  # the warm-started policy already handles rows 0-5


def _ft_sub_terrains() -> dict:
    """Run 2's terrain mix with the box grid replaced by scattered boxes, same slot."""
    boxes = terrains.random_spread_boxes(
        proportion=0.10, num_boxes=60, box_width_range=(0.15, 0.5), box_length_range=(0.15, 0.5),
        box_height_range=(0.02, 0.10), platform_width=PLATFORM_WIDTH_M,
    )
    return {("boxes" if k == "box_grid" else k): (boxes if k == "box_grid" else v) for k, v in _SUB_TERRAINS.items()}


def testudog_rough_teacher_ft_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Run 2's task plus a step-aware foot lift and scattered boxes, for fine-tuning
    run 2's final checkpoint. Commands start at their full ranges, since a resumed
    run restarts the step counter that the command curriculum reads."""
    cfg = testudog_rough_teacher_env_cfg(play=play)

    generator = replace(cfg.scene.terrain.terrain_generator, sub_terrains=_ft_sub_terrains())
    cfg.scene.terrain = replace(cfg.scene.terrain, terrain_generator=generator)
    if not play:
        cfg.scene.terrain.max_init_terrain_level = FT_MAX_INIT_TERRAIN_LEVEL

    step_aware = {
        "step_scan_sensor_name": TERRAIN_SCAN,
        "step_lookahead": FT_STEP_LOOKAHEAD,
        "max_step_rise": FT_MAX_STEP_RISE,
    }
    for name in ("foot_clearance", "foot_swing_height", "gait_swing_arc"):
        cfg.rewards[name].params.update(step_aware)

    if not play:
        twist = cfg.commands[COMMAND]
        for axis, value in COMMAND_STAGES[-1].items():
            if axis != "step":
                setattr(twist.ranges, axis, value)
        cfg.curriculum.pop("command_vel", None)
    return cfg


# -- Fine-tune 2 (run 4): reach for taller steps --------------------------------
# The fine-tune still stalled at 10 cm steps. Not the rewards: with every joint
# limited to home +- 0.25 rad, the foot can lift at most 4.1 cm with the base at
# home height (FK, robot_primitive.xml), and the logged swing peak sat at 4 cm in
# every run. Per joint, as Isaac Lab GaitLift v2 found for the knee: thigh 0.5 and
# knee 0.8 rad reach 17 cm. This changes the policy output contract; deployment
# must use the same scales. Warm starts go through rescale_actions.py.
FT2_ACTION_SCALE = {r".*hip": 0.25, r".*leg": 0.5, r".*knee": 0.8}
# The posture reward must tolerate the wider swing it now allows.
FT2_POSE_STD_MOVING = {r".*hip": 0.15, r".*leg": 0.5, r".*knee": 0.8}


# A converted checkpoint acts exactly as before only while targets stay within the
# old +-0.25 rad: 42 % of model_14999's commands pushed past it, and with the full
# range at once it fell on stairs and boxes within 3-5 s. So the allowed range
# opens from 0.25 rad to FT2_ACTION_SCALE over the first iterations.
FT2_START_RANGE = 0.25
FT2_RANGE_RAMP_ITERATIONS = 600
STEPS_PER_ITERATION = 24  # rl_cfg num_steps_per_env


def testudog_rough_teacher_ft2_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Fine-tune 1 with the per-joint action scale above, opened gradually."""
    cfg = testudog_rough_teacher_ft_env_cfg(play=play)
    action = cfg.actions["joint_pos"]
    action.scale = dict(FT2_ACTION_SCALE)
    for regime in ("std_walking", "std_running"):
        cfg.rewards["pose"].params[regime] = dict(FT2_POSE_STD_MOVING)
    if not play:
        # Exact joint names, so the clip regexes match one joint each.
        action.clip = {
            name: (home - FT2_START_RANGE, home + FT2_START_RANGE)
            for name, home in zip(JOINT_ORDER, HOME_JOINT_QPOS, strict=True)
        }
        cfg.curriculum["joint_range"] = CurriculumTermCfg(
            func=mdp.joint_range_ramp,
            params={
                "action_name": "joint_pos",
                "start_range": FT2_START_RANGE,
                "ramp_steps": FT2_RANGE_RAMP_ITERATIONS * STEPS_PER_ITERATION,
            },
        )
    return cfg


def testudog_rough_teacher_ft3_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Fine-tune 3 (run 5): continue fine-tune 2's checkpoint at the full per-joint
    range from the first step. No clip or range ramp: that policy already uses the
    wider range, and clipping it back to 0.25 rad would undo it."""
    cfg = testudog_rough_teacher_ft2_env_cfg(play=play)
    cfg.actions["joint_pos"].clip = None
    cfg.curriculum.pop("joint_range", None)
    return cfg


# -- Fine-tune 4 (run 6): stairs focus ---------------------------------------------
# model_20997 climbs 12.8 cm stairs but falls descending tall ones at speed: on
# 12.8 cm steps at 0.8 m/s, 13 of 32 randomized robots fell. It gets airborne
# between steps, lands nose-first, and the front underside (the L2) hits a step.
# The curriculum calls stairs-down mastered, so little training time went to the
# hardest rows at speed. More robots on stairs, starting on harder rows; flat,
# slopes and rough ground (mastered) give up the share. Rewards unchanged.
FT4_PROPORTIONS = {
    "flat": 0.05, "random_rough": 0.10, "slope_up": 0.075, "slope_down": 0.075,
    "stairs_up": 0.25, "stairs_down": 0.25, "obstacles": 0.10, "boxes": 0.10,
}
FT4_MAX_INIT_TERRAIN_LEVEL = 7


def testudog_rough_teacher_ft4_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Fine-tune 3 with a stairs-heavy terrain mix, continued from model_20997."""
    cfg = testudog_rough_teacher_ft3_env_cfg(play=play)
    generator = cfg.scene.terrain.terrain_generator
    assert set(generator.sub_terrains) == set(FT4_PROPORTIONS), sorted(generator.sub_terrains)
    generator.sub_terrains = {
        name: replace(sub, proportion=FT4_PROPORTIONS[name]) for name, sub in generator.sub_terrains.items()
    }
    if not play:
        cfg.scene.terrain.max_init_terrain_level = FT4_MAX_INIT_TERRAIN_LEVEL
    return cfg



# -- Stairs-up probes: is 12.8-14 cm a motor limit? --------------------------------
# No teacher has passed 12.8 cm steps up at 0.5 m/s more than 38 % of the time, and
# during climbs the knee and thigh sit at the 1.5 Nm motor cap (9 Nm at the joint).
# Two short runs from fine-tune 4 on taller stairs only, one with the real motors and
# one with 1.5x the torque: if only the stronger robot learns, the motors are the limit.
PROBE_STEP_HEIGHT_RANGE = (0.10, 0.15)  # rows 0-9; 12.8 cm is about row 5
PROBE_MAX_INIT_TERRAIN_LEVEL = 3
PROBE_TORQUE_SCALE = 1.5


def _scaled_torque_spec(scale: float):
    def spec_fn() -> mujoco.MjSpec:
        spec = _rough_spec()
        for actuator in spec.actuators:
            actuator.forcerange = [scale * f for f in actuator.forcerange]
        return spec
    return spec_fn


def testudog_rough_teacher_probe_env_cfg(*, play: bool = False, torque_scale: float = 1.0) -> ManagerBasedRlEnvCfg:
    """Fine-tune 4 on 10-15 cm stairs up only, motor torque times ``torque_scale``."""
    cfg = testudog_rough_teacher_ft4_env_cfg(play=play)
    generator = cfg.scene.terrain.terrain_generator
    stairs = replace(generator.sub_terrains["stairs_up"], proportion=1.0, step_height_range=PROBE_STEP_HEIGHT_RANGE)
    generator.sub_terrains = {"stairs_up": stairs}
    if not play:
        cfg.scene.terrain.max_init_terrain_level = PROBE_MAX_INIT_TERRAIN_LEVEL
    if torque_scale != 1.0:
        robot = cfg.scene.entities["robot"]
        cfg.scene.entities["robot"] = replace(robot, spec_fn=_scaled_torque_spec(torque_scale))
    return cfg


# -- Fine-tune 5 (run 7): hills, turning, tall stairs ------------------------------
# From the stairs-up probe's model_24995 (fine-tune 4 + 1,000 iterations on 10-15 cm
# stairs up). What the 2026-11-08 tests found:
# - nav_course: on rolling hills of 22-28 degrees the Stage 2b student fell 67-83 %;
#   training had only planar pyramid slopes. Add mjlab's wave hills (the Perlin
#   terrain is terraced). Hills need more contacts per robot: at 96, MuJoCo Warp
#   crashed (CPU) once robots lay on a steep hill.
# - eval_turning: no falls while turning, but loose yaw tracking (teacher and student
#   alike: a 90 degree corner ended 28-178 % of the way round). Yaw tracking had half
#   the weight of speed tracking.
# - stairs-up probes: tall steps were a training-time problem, not torque or the knee
#   running at its clip. Stairs alone took 12.8 cm steps at 0.5 m/s 19 -> 72 % and
#   14 cm 0 -> 44 %; 1.5x torque did no better. Stairs down got worse meanwhile
#   (14 cm falls 12 -> 25 %), so this run brings back the full mix, with the stairs-up
#   rows moved to 6-15 cm so more of the curriculum sits on tall steps. No climb
#   reward or knee clip penalty: the probe climbed without them.
FT5_PROPORTIONS = {
    "flat": 0.05, "random_rough": 0.10, "slope_up": 0.075, "slope_down": 0.075,
    "stairs_up": 0.25, "stairs_down": 0.20, "obstacles": 0.10, "boxes": 0.05, "hills": 0.10,
}
FT5_HILL_AMPLITUDE_M = (0.10, 0.40)  # trough to crest 0.2-0.8 m; typical slope 7-28 degrees by row
FT5_STAIRS_UP_STEP_HEIGHT_M = (0.06, 0.15)  # rows 0-9; was 3-14 cm
FT5_NCONMAX = 256
FT5_YAW_TRACKING_WEIGHT = 2.0  # = linear tracking


def testudog_rough_teacher_ft5_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Fine-tune 4 plus hills, stronger yaw tracking and taller stairs up, for the
    stairs-up probe's checkpoint. Same actions and observations as fine-tune 4."""
    cfg = testudog_rough_teacher_ft4_env_cfg(play=play)
    generator = cfg.scene.terrain.terrain_generator
    subs = dict(generator.sub_terrains)
    subs["hills"] = terrains.wave_terrain(
        proportion=FT5_PROPORTIONS["hills"], amplitude_range=FT5_HILL_AMPLITUDE_M, num_waves=2,
        horizontal_scale=0.1, border_width=0.25,
    )
    subs["stairs_up"] = replace(subs["stairs_up"], step_height_range=FT5_STAIRS_UP_STEP_HEIGHT_M)
    assert set(subs) == set(FT5_PROPORTIONS), sorted(subs)
    generator.sub_terrains = {name: replace(sub, proportion=FT5_PROPORTIONS[name]) for name, sub in subs.items()}
    generator.num_cols = len(generator.sub_terrains)
    cfg.sim.nconmax = FT5_NCONMAX

    cfg.rewards["track_angular_velocity"].weight = FT5_YAW_TRACKING_WEIGHT
    return cfg

# -- Hills probe: can the teacher learn 22-28 degree hills at all? -------------------
# Fine-tune 5 put hills in the full mix and its hills curriculum fell back (level
# 3.3 -> 2.2): from the second row up 20-98 % of robots still fell. As with the
# stairs-up probe, a short run from fine-tune 4 on hills alone tells whether the
# terrain is learnable; if so, this checkpoint can teach hills to the next student.
PROBE_HILLS_MAX_INIT_TERRAIN_LEVEL = 3


def testudog_rough_teacher_probe_hills_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Fine-tune 4 on fine-tune 5's wave hills only (typical slope 7-28 degrees by row)."""
    cfg = testudog_rough_teacher_ft4_env_cfg(play=play)
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {"hills": terrains.wave_terrain(
        proportion=1.0, amplitude_range=FT5_HILL_AMPLITUDE_M, num_waves=2,
        horizontal_scale=0.1, border_width=0.25,
    )}  # keeps fine-tune 4's column count: each column is a different random hill
    cfg.sim.nconmax = FT5_NCONMAX
    if not play:
        cfg.scene.terrain.max_init_terrain_level = PROBE_HILLS_MAX_INIT_TERRAIN_LEVEL
    return cfg


def _check_scan_size(cfg: ManagerBasedRlEnvCfg) -> None:
    """The ray grid must have exactly the cells policy_contract declares."""
    scan = next(s for s in cfg.scene.sensors if s.name == TERRAIN_SCAN)
    offsets, _ = scan.pattern.generate_rays(None, "cpu")
    if offsets.shape[0] != contract.height_scan_size():
        raise ValueError(
            f"height scan has {offsets.shape[0]} rays, policy_contract says {contract.height_scan_size()}"
        )
