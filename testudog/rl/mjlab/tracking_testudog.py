"""Testudog tracks a retarget dog clip (``Testudog-DogTracking``), the Testudog version of
``tracking_go1``'s stage 1.

mjlab's BeyondMimic tracking task, wired to Testudog's own setup instead of the Go1's:

- the voltage DC-motor actuator and its startup randomization (``motor_model``), as in
  the velocity tasks;
- actions and joint observations in ``JOINT_ORDER`` (the deploy order), with the
  fine-tune 2+ per-joint action scale (hip 0.25, leg 0.5, knee 0.8 rad), so the policy
  can later warm-start the rough-terrain tasks without rescaling;
- 4 ms physics x 5 = 50 Hz control, which is also the motion file's frame rate;
- body velocities from the base state (the XML has only a gyro, not mjlab's IMU sensors);
- no self-collision term: only Testudog's feet collide.

The actor sees no global position (no ``motion_anchor_pos_b`` or ``base_lin_vel``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from pathlib import Path

import mujoco
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import TerrainHeightSensor
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from testudog.control_law import HOME_KEYFRAME, JOINT_ORDER
from testudog.retarget.robots import TESTUDOG_CORNERS
from testudog.rl.control import BASE_BODY_NAME, FOOT_COLLISION_GEOM_NAMES, MJLAB_SCENE_XML
from testudog.rl.mjlab import mdp
from testudog.rl.mjlab.actions import OrderedJointPositionActionCfg
from testudog.rl.mjlab.asset import get_testudog_robot_cfg
from testudog.rl.mjlab.hills import HfHillsTerrainCfg
from testudog.rl.mjlab.env_cfg import COMMAND, DECIMATION, PHYSICS_DT, robot_base, robot_feet_geoms, robot_joints
from testudog.rl.mjlab.env_cfg_rough import (
    FT2_ACTION_SCALE,
    FT_MAX_INIT_TERRAIN_LEVEL,
    HIP_HEIGHT_SCAN,
    _privileged_terms,
    testudog_rough_teacher_ft_env_cfg,
)
from testudog.rl.mjlab.tracking_go1 import (
    LoopingMotionCommand,
    LoopingMotionCommandCfg,
    motion_anchor_pos_rel_b,
    motion_anchor_ori_rel_b,
)

DEFAULT_MOTION = str(Path(__file__).resolve().parents[3] / "data" / "motions" / "testudog_dog_trot.npz")

# Tracked bodies; the first one must be the floating base (the command writes it as the root).
BODY_NAMES = (BASE_BODY_NAME, *(f"{c}_{part}" for c in TESTUDOG_CORNERS for part in ("shoulder", "thigh", "shin")))
SHIN_NAMES = tuple(f"{c}_shin" for c in TESTUDOG_CORNERS)

# Base stands at 0.35 m; mjlab's G1 thresholds (0.25 m) would let it lie down.
HEIGHT_THRESHOLD = 0.15
ROUGH_PRIVILEGED_TERMS = tuple(_privileged_terms())


def testudog_dog_tracking_env_cfg(motion_file: str = DEFAULT_MOTION, play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_tracking_env_cfg()
    cfg.scene.entities = {"robot": get_testudog_robot_cfg()}
    cfg.scene.sensors = ()
    cfg.rewards.pop("self_collisions")

    cfg.decimation = DECIMATION
    cfg.sim = SimulationCfg(
        nconmax=128,
        njmax=1500,
        mujoco=MujocoCfg(timestep=PHYSICS_DT, integrator="euler", iterations=10, ls_iterations=20, ccd_iterations=50),
    )

    cfg.actions = {
        "joint_pos": OrderedJointPositionActionCfg(
            entity_name="robot", actuator_names=JOINT_ORDER, scale=dict(FT2_ACTION_SCALE), use_default_offset=True
        )
    }

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = motion_file
    motion_cmd.anchor_body_name = BASE_BODY_NAME
    motion_cmd.body_names = BODY_NAMES

    # Testudog's sensors and joint order in place of mjlab's IMU sensor terms.
    for group in cfg.observations.values():
        terms = group.terms
        terms["base_ang_vel"].func = mdp.base_ang_vel
        terms["base_ang_vel"].params = {}
        if "base_lin_vel" in terms:
            terms["base_lin_vel"].func = mdp.base_lin_vel
            terms["base_lin_vel"].params = {}
        for name in ("joint_pos", "joint_vel"):
            terms[name].params = {**terms[name].params, "asset_cfg": robot_joints()}
    actor = cfg.observations["actor"]
    cfg.observations["actor"] = ObservationGroupCfg(
        terms={k: v for k, v in actor.terms.items() if k not in ("motion_anchor_pos_b", "base_lin_vel")},
        concatenate_terms=True,
        enable_corruption=True,
    )

    cfg.events["foot_friction"].params["asset_cfg"] = robot_feet_geoms()
    cfg.events["base_com"].params["asset_cfg"] = robot_base()
    cfg.events["encoder_bias"].params["asset_cfg"] = robot_joints()
    cfg.events["motor_model"] = EventTermCfg(mode="startup", func=mdp.randomize_voltage_actuator, params={})

    cfg.terminations["anchor_pos"].params["threshold"] = HEIGHT_THRESHOLD
    cfg.terminations["ee_body_pos"].params["threshold"] = HEIGHT_THRESHOLD
    cfg.terminations["ee_body_pos"].params["body_names"] = SHIN_NAMES

    cfg.viewer.body_name = BASE_BODY_NAME
    cfg.viewer.distance = 1.6

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        for name in ("push_robot", "foot_friction", "encoder_bias", "base_com", "motor_model"):
            cfg.events.pop(name)
        motion_cmd.pose_range = {}
        motion_cmd.velocity_range = {}
        motion_cmd.sampling_mode = "start"

    return cfg


# -- Rough terrain, warm-started from the tracking policy ----------------------------
# ``Testudog-DogWarmStart-Rough``: follow a velocity command over the rough-teacher
# terrain, started from the tracking checkpoint (warm_start.py). As in the Go1 stage 2
# (tracking_go1), the clip loops and is re-anchored under the robot as a gait and style
# reference. The actor input is the tracking one, then the velocity command and the
# height scan; the critic also gets the rough teacher's privileged state. All new
# inputs come last, so the widened checkpoint acts like the tracking policy at first.
#
# On terrain the re-anchored reference also has to follow the ground: mjlab keeps the
# clip's own height, which was recorded on a flat floor at the env origin. Here it is
# raised by the height of the ground under the robot's hips above that origin, so a
# robot climbing stairs is compared with the clip's pose on the step, not under it.
# The tracking policy has only seen flat ground: at iteration 0 it walks row 0's
# 2-3 cm steps and bumps with a few falls (4-6 of 32 robots in 8 s).
ROUGH_MAX_INIT_TERRAIN_LEVEL = 0
ROUGH_STYLE_WEIGHT = 0.5  # relative body pose to the clip, as in the Go1 stage 2
# Shin height off the (raised) reference that ends an episode. Looser than tracking's
# 0.15 m: on slopes and steps the pitched body and higher swing move the shins off the
# flat-ground clip without anything going wrong.
ROUGH_SHIN_THRESHOLD = 0.25


@dataclass(kw_only=True)
class TerrainMotionCommandCfg(LoopingMotionCommandCfg):
    """Looping motion command whose re-anchored reference stands on the terrain."""

    hip_height_sensor_name: str = HIP_HEIGHT_SCAN

    def build(self, env: ManagerBasedRlEnv) -> TerrainMotionCommand:
        return TerrainMotionCommand(self, env)


class TerrainMotionCommand(LoopingMotionCommand):
    """``body_pos_relative_w`` raised by the ground height under the robot."""

    cfg: TerrainMotionCommandCfg

    def __init__(self, cfg: TerrainMotionCommandCfg, env: ManagerBasedRlEnv):
        self.ground_offset = torch.zeros(env.num_envs, device=env.device)
        self._just_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        super().__init__(cfg, env)

    def _resample_command(self, env_ids: torch.Tensor):
        super()._resample_command(env_ids)
        # The height sensor still holds the pre-reset pose until the next sense; the
        # robot respawns on its tile's flat platform, level with the env origin.
        self._just_reset[env_ids] = True

    def _write_reference_state_to_sim(self, env_ids: torch.Tensor, root_pos: torch.Tensor, *args) -> None:
        # mjlab spawns the robot where the clip's base is at the sampled frame, up to the
        # clip's 20 m of travel from the env origin: onto other tiles, into steps. Spawn
        # it on its own tile's platform instead, keeping the reset pose noise.
        root_pos = root_pos.clone()
        root_pos[:, :2] += self._env.scene.env_origins[env_ids, :2] - self.body_pos_w[env_ids, 0, :2]
        super()._write_reference_state_to_sim(env_ids, root_pos, *args)

    def _update_command(self):
        sensor: TerrainHeightSensor = self._env.scene[self.cfg.hip_height_sensor_name]
        ground = torch.mean(sensor.data.frame_pos_w[..., 2] - sensor.data.heights, dim=1)
        offset = ground - self._env.scene.env_origins[:, 2]
        self.ground_offset = torch.where(self._just_reset, torch.zeros_like(offset), offset)
        self._just_reset[:] = False
        super()._update_command()

    def update_relative_body_poses(self) -> None:
        super().update_relative_body_poses()
        self.body_pos_relative_w[..., 2] += self.ground_offset[:, None]


def testudog_dog_warm_start_rough_env_cfg(motion_file: str = DEFAULT_MOTION, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Rough-terrain velocity following, warm-started from ``Testudog-DogTracking``."""
    cfg = testudog_dog_tracking_env_cfg(motion_file, play=play)
    rough = testudog_rough_teacher_ft_env_cfg(play=play)
    cfg.episode_length_s = int(1e9) if play else 20.0

    # -- Scene: the rough teacher's robot (every link collides, scan site), terrain, sensors.
    cfg.scene.entities = {"robot": replace(rough.scene.entities["robot"])}
    cfg.scene.terrain = rough.scene.terrain
    if not play:
        cfg.scene.terrain.max_init_terrain_level = ROUGH_MAX_INIT_TERRAIN_LEVEL
    cfg.scene.sensors = rough.scene.sensors
    cfg.sim.nconmax = rough.sim.nconmax
    cfg.sim.contact_sensor_maxmatch = rough.sim.contact_sensor_maxmatch

    # -- Commands: the clip as a terrain-following loop, the rough teacher's twist command.
    old = cfg.commands["motion"]
    assert isinstance(old, MotionCommandCfg)
    cfg.commands["motion"] = TerrainMotionCommandCfg(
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
    twist = rough.commands[COMMAND]
    twist.rel_standing_envs = 0.0  # the trot clip has no standing still
    cfg.commands[COMMAND] = twist

    # -- Observations: tracking inputs (anchor terms re-anchored), then the new ones.
    rel_funcs = {"motion_anchor_pos_b": motion_anchor_pos_rel_b, "motion_anchor_ori_b": motion_anchor_ori_rel_b}
    for group in cfg.observations.values():
        for name, term in group.terms.items():
            if name in rel_funcs:
                term.func = rel_funcs[name]
    twist_obs = ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": COMMAND})
    rough_actor = rough.observations["actor"].terms
    rough_critic = rough.observations["critic"].terms
    actor = cfg.observations["actor"].terms
    actor["twist"] = twist_obs
    actor["height_scan"] = rough_actor["height_scan"]
    critic = cfg.observations["critic"].terms
    critic["twist"] = twist_obs
    critic["height_scan"] = rough_critic["height_scan"]
    for name in ("foot_height", *ROUGH_PRIVILEGED_TERMS):
        critic[name] = rough_critic[name]

    # -- Rewards: velocity tracking, clip style, the rough teacher's contact penalties.
    for name in ("motion_global_root_pos", "motion_global_root_ori", "motion_body_lin_vel", "motion_body_ang_vel"):
        cfg.rewards.pop(name)
    cfg.rewards["motion_body_pos"].weight = ROUGH_STYLE_WEIGHT
    cfg.rewards["motion_body_ori"].weight = ROUGH_STYLE_WEIGHT
    cfg.rewards["track_linear_velocity"] = RewardTermCfg(
        func=velocity_mdp.track_linear_velocity, weight=2.0, params={"command_name": COMMAND, "std": math.sqrt(0.25)}
    )
    cfg.rewards["track_angular_velocity"] = RewardTermCfg(
        func=velocity_mdp.track_angular_velocity, weight=1.0, params={"command_name": COMMAND, "std": math.sqrt(0.5)}
    )
    for name in ("stumble", "leg_contact"):
        cfg.rewards[name] = rough.rewards[name]

    # -- Terminations: base too low over the ground (the base against the raised
    # reference), tipped over, shin off the reference, base on the ground, off the map.
    cfg.terminations["anchor_pos"] = TerminationTermCfg(
        func=tracking_mdp.bad_motion_body_pos_z_only,
        params={"command_name": "motion", "threshold": HEIGHT_THRESHOLD, "body_names": (BASE_BODY_NAME,)},
    )
    cfg.terminations["ee_body_pos"].params["threshold"] = ROUGH_SHIN_THRESHOLD
    for name in ("base_contact", "out_of_terrain_bounds"):
        if name in rough.terminations:
            cfg.terminations[name] = rough.terminations[name]
    if "terrain_levels" in rough.curriculum:
        cfg.curriculum["terrain_levels"] = rough.curriculum["terrain_levels"]
    return cfg


# -- Noisy height map, for the real robot ---------------------------------------------
# ``Testudog-DogWarmStart-Rough-NoisyMap``: the rough task with the actor's height
# scan corrupted like the L2 elevation map (env_cfg_student: cell noise, drift, pose
# error, missing patches, outliers, 100-300 ms delay). Every other actor input is
# already noisy in training or exact on the robot too (the clip reference, the
# commands), so the map is the one sim-only input left. The critic keeps the exact
# map. Resumed from the rough checkpoint, whose shapes this keeps; the noise ramps
# from none to full so the policy first walks as before, then learns to cope.
NOISY_MAP_RAMP_ITERATIONS = 1000


def testudog_dog_noisy_map_env_cfg(motion_file: str = DEFAULT_MOTION, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``Testudog-DogWarmStart-Rough`` with an L2-style noisy, delayed actor height map."""
    from testudog.rl.mjlab.env_cfg_student import (
        CONTROL_HZ,
        L2_MAP_NOISE,
        MAP_DELAY_MS,
        STEPS_PER_ITERATION,
    )

    cfg = testudog_dog_warm_start_rough_env_cfg(motion_file, play=play)
    exact = cfg.observations["actor"].terms["height_scan"]
    cfg.observations["actor"].terms["height_scan"] = ObservationTermCfg(
        func=mdp.noisy_height_scan,
        params={**exact.params, **L2_MAP_NOISE, "strength": 1.0 if play else 0.0},
        delay_min_lag=MAP_DELAY_MS[0] * CONTROL_HZ // 1000,
        delay_max_lag=MAP_DELAY_MS[1] * CONTROL_HZ // 1000,
        delay_hold_prob=0.8,  # latency changes slowly
    )
    if not play:
        # Resumed from a policy that already walks rows 0-9: start robots spread out.
        cfg.scene.terrain.max_init_terrain_level = FT_MAX_INIT_TERRAIN_LEVEL
        cfg.curriculum["map_noise"] = CurriculumTermCfg(
            func=mdp.noise_ramp,
            params={
                "group_name": "actor",
                "term_name": "height_scan",
                "ramp_steps": NOISY_MAP_RAMP_ITERATIONS * STEPS_PER_ITERATION,
            },
        )
    return cfg


# -- Ready for hardware ---------------------------------------------------------------
# ``Testudog-DogReady``: the noisy-map task with the three things the onboard plan measured
# as missing (docs/onboard_program_plan.md), same inputs and network, resumed from it:
#
# - motor commands arrive 0-40 ms late (40 ms made 8 of 24 robots fall);
# - a torque penalty: sum of tau^2, which is what heats a motor (I^2 R). A knee holds 2.5 N m
#   standing and about twice that on two legs, so RMS cannot reach the 3 N m rating at a trot;
# - zero command means stand still. The clip never stands, so one extra frame, the home pose,
#   is added after its last frame. A standing robot's reference sits on it; when the robot
#   starts again the clip resumes at the frame nearest home.
READY_ACTION_DELAY_STEPS = 10  # physics steps of 4 ms
READY_DELAY_HOLD_STEPS = 250  # latency changes slowly: a new draw every second
READY_STANDING_SHARE = 0.15
READY_TORQUE_WEIGHT = -0.002  # about -0.4 per second at the noisy-map policy's 195 N^2 m^2
READY_STILL_WEIGHT = -0.005


@dataclass(kw_only=True)
class StandingMotionCommandCfg(TerrainMotionCommandCfg):
    """Terrain-following clip with a home-pose frame for robots told to stand."""

    twist_name: str = COMMAND

    def build(self, env: ManagerBasedRlEnv) -> StandingMotionCommand:
        return StandingMotionCommand(self, env)


class StandingMotionCommand(TerrainMotionCommand):
    """``time_step_total`` keeps the clip's length, so looping and sampling never reach the
    home frame; only ``_update_command`` puts a robot on it. The ONNX export copies the
    tables, so that frame is its last one too."""

    cfg: StandingMotionCommandCfg

    def __init__(self, cfg: StandingMotionCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        motion = self.motion
        model = mujoco.MjModel.from_xml_path(str(MJLAB_SCENE_XML))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key(HOME_KEYFRAME).id)
        mujoco.mj_kinematics(model, data)
        bodies = [model.body(name).id for name in cfg.body_names]

        def append(table: torch.Tensor, frame) -> torch.Tensor:
            frame = torch.as_tensor(frame, dtype=table.dtype, device=table.device)
            return torch.cat((table, frame[None]))

        home_q = data.qpos[7:]  # model order, as in the clip
        self.stand_frame = motion.time_step_total
        clip_q = motion.joint_pos
        self.resume_frame = int(torch.linalg.norm(clip_q - torch.as_tensor(home_q, dtype=clip_q.dtype, device=clip_q.device), dim=1).argmin())
        motion.joint_pos = append(motion.joint_pos, home_q)
        motion.joint_vel = append(motion.joint_vel, data.qvel[6:])
        motion.body_pos_w = append(motion.body_pos_w, data.xpos[bodies])
        motion.body_quat_w = append(motion.body_quat_w, data.xquat[bodies])
        motion.body_lin_vel_w = append(motion.body_lin_vel_w, torch.zeros(len(bodies), 3))
        motion.body_ang_vel_w = append(motion.body_ang_vel_w, torch.zeros(len(bodies), 3))
        self._was_standing = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def _update_command(self):
        super()._update_command()
        standing = self._env.command_manager.get_term(self.cfg.twist_name).is_standing_env
        self.time_steps[self._was_standing & ~standing] = self.resume_frame
        self.time_steps[standing] = self.stand_frame
        self._was_standing = standing.clone()
        self.update_relative_body_poses()


def joint_heat(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Sum of squared joint torques: motor heating is proportional to it."""
    return torch.sum(torch.square(env.scene["robot"].data.qfrc_actuator), dim=1)


def standing_joint_motion(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Sum of squared joint velocities of robots told to stand, so they stop stepping."""
    standing = env.command_manager.get_term(command_name).is_standing_env
    return torch.sum(torch.square(env.scene["robot"].data.joint_vel), dim=1) * standing


def testudog_dog_ready_env_cfg(motion_file: str = DEFAULT_MOTION, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``Testudog-DogWarmStart-Rough-NoisyMap`` with latency, a torque penalty and standing still."""
    cfg = testudog_dog_noisy_map_env_cfg(motion_file, play=play)

    # Full map noise from the first step: the resumed policy already copes with it.
    cfg.observations["actor"].terms["height_scan"].params["strength"] = 1.0
    cfg.curriculum.pop("map_noise", None)

    robot = cfg.scene.entities["robot"]
    actuators = tuple(
        replace(a, delay_max_lag=READY_ACTION_DELAY_STEPS, delay_update_period=READY_DELAY_HOLD_STEPS)
        for a in robot.articulation.actuators
    )
    cfg.scene.entities["robot"] = replace(robot, articulation=replace(robot.articulation, actuators=actuators))

    old = cfg.commands["motion"]
    assert isinstance(old, TerrainMotionCommandCfg)
    cfg.commands["motion"] = StandingMotionCommandCfg(**{f.name: getattr(old, f.name) for f in fields(old)})
    cfg.commands[COMMAND].rel_standing_envs = READY_STANDING_SHARE

    cfg.rewards["joint_heat"] = RewardTermCfg(func=joint_heat, weight=READY_TORQUE_WEIGHT)
    cfg.rewards["stand_still"] = RewardTermCfg(
        func=standing_joint_motion, weight=READY_STILL_WEIGHT, params={"command_name": COMMAND}
    )
    return cfg


# -- Hills ------------------------------------------------------------------------------
# ``Testudog-DogReady-Hills``: the hardware-ready task with two more terrain columns of
# smooth hills and valleys (hills.py), up to the 25 deg of the slope tiles but long and
# rolling instead of a 1.5 m ramp. Same inputs and network, resumed from DogReady.
HILLS_SLOPE_RANGE = (0.05, 0.47)  # rise over run: 3 to 25 deg, as the slope tiles
HILLS_PROPORTION = 0.1  # each of the two hill columns


def testudog_dog_hills_env_cfg(motion_file: str = DEFAULT_MOTION, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``Testudog-DogReady`` with one big hill and four small ones per tile added to the terrain."""
    cfg = testudog_dog_ready_env_cfg(motion_file, play=play)
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {
        **generator.sub_terrains,
        "hills": HfHillsTerrainCfg(proportion=HILLS_PROPORTION, slope_range=HILLS_SLOPE_RANGE, num_hills=1),
        "hills_small": HfHillsTerrainCfg(proportion=HILLS_PROPORTION, slope_range=HILLS_SLOPE_RANGE, num_hills=2),
    }
    return cfg


# -- Tall stairs ------------------------------------------------------------------------
# ``Testudog-DogReady-TallStairs``: the hardware-ready task, resumed from model_11997, with
# two changes for steps of 12.8 cm and more (docs/onboard_program_plan.md):
#
# - DogReady lost the hardest stairs up (row 8 54 -> 46 %, row 9 46 -> 16 %) and the plan
#   named the torque penalty as the likely cause, so it is halved here. The knees already
#   run above the 3 N m continuous rating, so re-run docs/dog_ready_probe.py after this.
# - The teacher's stairs-up probe (env_cfg_rough) learned 12.8 cm steps in 1,000
#   iterations on 10-15 cm stairs alone, but stairs down got worse; fine-tune 5 put the
#   tall steps in the full mix and lost the climbing. So the probe's stairs come in as one
#   extra column beside the full mix, and that column gets the largest share of robots.
#   The standard stairs-up column (3-14 cm) stays, so the short steps are not forgotten.
TALL_STAIRS_TORQUE_WEIGHT = READY_TORQUE_WEIGHT / 2
TALL_STAIRS_STEP_HEIGHT_RANGE = (0.10, 0.15)  # the probe's: rows 0-9, 12.8 cm about row 5
TALL_STAIRS_PROPORTION = 0.30  # of 1.30 in all: 23 % of robots, 35 % on any stairs up


def testudog_dog_tall_stairs_env_cfg(motion_file: str = DEFAULT_MOTION, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``Testudog-DogReady`` with half the torque penalty and a 10-15 cm stairs-up column."""
    from testudog.rl.mjlab.env_cfg_rough import PROBE_STEP_HEIGHT_RANGE

    assert TALL_STAIRS_STEP_HEIGHT_RANGE == PROBE_STEP_HEIGHT_RANGE
    cfg = testudog_dog_ready_env_cfg(motion_file, play=play)
    generator = cfg.scene.terrain.terrain_generator
    stairs_up = generator.sub_terrains["stairs_up"]
    generator.sub_terrains = {
        **generator.sub_terrains,
        "stairs_up_tall": replace(
            stairs_up, proportion=TALL_STAIRS_PROPORTION, step_height_range=TALL_STAIRS_STEP_HEIGHT_RANGE
        ),
    }
    cfg.rewards["joint_heat"].weight = TALL_STAIRS_TORQUE_WEIGHT
    return cfg
