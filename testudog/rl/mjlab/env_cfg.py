"""Flat-ground joystick walking task for Testudog.

One function, ``testudog_velocity_env_cfg``, builds the whole task.  Read it top to
bottom: sensors, observations, actions, commands, resets and randomization,
rewards, terminations, curriculum, simulation settings.  Everything the policy
sees is decided in ``testudog.rl.policy_contract``.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from testudog.control_law import JOINT_ORDER
from testudog.rl import policy_contract
from testudog.rl.control import (
    BASE_BODY_NAME,
    FOOT_COLLISION_GEOM_NAMES,
    FOOT_SITE_NAMES,
    PolicyControlCfg,
)
from testudog.rl.mjlab import mdp
from testudog.rl.mjlab.actions import OrderedJointPositionActionCfg
from testudog.rl.mjlab.asset import get_testudog_robot_cfg
from testudog.rl.mjlab.sensors import OrderedContactSensorCfg

# Control runs at 1 / (PHYSICS_DT * DECIMATION) = 50 Hz.
PHYSICS_DT = 0.004
DECIMATION = 5
EPISODE_LENGTH_S = 20.0
NUM_ENVS = 4096

# Joystick command limits (forward m/s, lateral m/s, yaw rad/s).  Training starts
# with the first stage and widens at the listed learning-iteration counts.
COMMAND_STAGES = [
    {
        "step": 0,
        "lin_vel_x": (-0.3, 0.5),
        "lin_vel_y": (-0.3, 0.3),
        "ang_vel_z": (-0.5, 0.5),
    },
    {
        "step": 2500 * 24,
        "lin_vel_x": (-0.5, 1.0),
        "lin_vel_y": (-0.4, 0.4),
        "ang_vel_z": (-0.8, 0.8),
    },
]
PLAY_COMMAND_RANGES = {
    "lin_vel_x": (-0.5, 1.0),
    "lin_vel_y": (-0.4, 0.4),
    "ang_vel_z": (-0.8, 0.8),
}

# Below this command magnitude the robot is asked to stand still.
STAND_THRESHOLD = 0.05
# Height a swinging foot should reach (m).  ~ a quarter of the leg length.
SWING_HEIGHT = 0.08
# Trot clock: one full gait cycle every TROT_PERIOD_S; diagonal feet share a phase
# (offsets follow FOOT_SITE_NAMES order: frontleft, frontright, backright, backleft)
# and each foot is on the ground for TROT_STANCE_RATIO of the cycle.
TROT_PERIOD_S = 0.6
TROT_OFFSETS = [0.0, 0.5, 0.0, 0.5]
TROT_STANCE_RATIO = 0.56
CONTACT_SENSOR = "feet_ground_contact"
COMMAND = "twist"


def robot_joints() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True)


def robot_feet_sites() -> SceneEntityCfg:
    return SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES, preserve_order=True)


def robot_feet_geoms() -> SceneEntityCfg:
    return SceneEntityCfg(
        "robot", geom_names=FOOT_COLLISION_GEOM_NAMES, preserve_order=True
    )


def robot_base() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=(BASE_BODY_NAME,))


def testudog_velocity_env_cfg(
    *, play: bool = False, primitive: bool = False
) -> ManagerBasedRlEnvCfg:
    """Build the task.  ``play=True`` turns off noise, pushes and randomization."""

    # -- Sensors --------------------------------------------------------------
    foot_contact_sensor = OrderedContactSensorCfg(
        name=CONTACT_SENSOR,
        primary=ContactMatch(
            mode="geom", pattern=FOOT_COLLISION_GEOM_NAMES, entity="robot"
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    # -- Observations ---------------------------------------------------------
    # Order matters: this is the layout the deployed policy will be fed.
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2)
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
        ),
        "command": ObservationTermCfg(
            func=env_mdp.generated_commands, params={"command_name": COMMAND}
        ),
        "joint_pos": ObservationTermCfg(
            func=env_mdp.joint_pos_rel,
            params={"asset_cfg": robot_joints()},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=env_mdp.joint_vel_rel,
            params={"asset_cfg": robot_joints()},
            noise=Unoise(n_min=-1.5, n_max=1.5),
        ),
        "last_action": ObservationTermCfg(func=env_mdp.last_action),
    }
    if policy_contract.INCLUDE_ACTOR_BASE_LIN_VEL:
        actor_terms["base_lin_vel"] = ObservationTermCfg(
            func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
    if policy_contract.INCLUDE_ACTOR_GAIT_PHASE:
        actor_terms["gait_phase"] = ObservationTermCfg(
            func=mdp.gait_phase,
            params={
                "period": TROT_PERIOD_S,
                "offset": TROT_OFFSETS,
                "command_name": COMMAND,
                "command_threshold": STAND_THRESHOLD,
            },
        )
    if policy_contract.INCLUDE_ACTOR_FOOT_CONTACTS:
        actor_terms["foot_contact"] = ObservationTermCfg(
            func=velocity_mdp.foot_contact, params={"sensor_name": CONTACT_SENSOR}
        )

    # The critic is never deployed, so it may see clean, privileged signals.
    critic_terms = {
        **actor_terms,
        "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
        "foot_contact": ObservationTermCfg(
            func=velocity_mdp.foot_contact, params={"sensor_name": CONTACT_SENSOR}
        ),
        "foot_height": ObservationTermCfg(
            func=mdp.foot_height, params={"asset_cfg": robot_feet_sites()}
        ),
        "foot_air_time": ObservationTermCfg(
            func=velocity_mdp.foot_air_time, params={"sensor_name": CONTACT_SENSOR}
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=velocity_mdp.foot_contact_forces,
            params={"sensor_name": CONTACT_SENSOR},
        ),
    }
    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms, concatenate_terms=True, enable_corruption=not play
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms, concatenate_terms=True, enable_corruption=False
        ),
    }

    # -- Actions --------------------------------------------------------------
    # target = HOME_JOINT_QPOS + action * action_scale, then a PD servo -> voltage.
    actions = {
        "joint_pos": OrderedJointPositionActionCfg(
            entity_name="robot",
            actuator_names=JOINT_ORDER,
            scale=PolicyControlCfg().action_scale,
            use_default_offset=True,
            preserve_order=True,
        )
    }

    # -- Commands -------------------------------------------------------------
    commands: dict[str, CommandTermCfg] = {
        COMMAND: UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(4.0, 8.0),
            rel_standing_envs=0.2,
            heading_command=False,
            debug_vis=False,
            ranges=UniformVelocityCommandCfg.Ranges(**_stage_ranges(COMMAND_STAGES[0])),
        )
    }

    # -- Resets and domain randomization --------------------------------------
    events = {
        "reset_base": EventTermCfg(
            func=env_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {},
            },
        ),
        "reset_joints": EventTermCfg(
            func=env_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.05, 0.05),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": robot_joints(),
            },
        ),
        "foot_friction": EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": robot_feet_geoms(),
                "operation": "abs",
                "ranges": (0.4, 1.2),
                "shared_random": True,
            },
        ),
        "encoder_bias": EventTermCfg(
            mode="startup",
            func=dr.encoder_bias,
            params={"asset_cfg": robot_joints(), "bias_range": (-0.015, 0.015)},
        ),
        "base_com": EventTermCfg(
            mode="startup",
            func=dr.body_com_offset,
            params={
                "asset_cfg": robot_base(),
                "operation": "add",
                "ranges": {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.02, 0.02)},
            },
        ),
        "motor_model": EventTermCfg(
            mode="startup", func=mdp.randomize_voltage_actuator, params={}
        ),
        "push_robot": EventTermCfg(
            func=env_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 8.0),
            params={
                "velocity_range": {
                    "x": (-0.3, 0.3),
                    "y": (-0.3, 0.3),
                    "z": (-0.1, 0.1),
                    "roll": (-0.3, 0.3),
                    "pitch": (-0.3, 0.3),
                    "yaw": (-0.5, 0.5),
                },
            },
        ),
    }

    # -- Rewards --------------------------------------------------------------
    rewards = {
        "track_linear_velocity": RewardTermCfg(
            func=mdp.track_linear_velocity,
            weight=2.0,
            params={"command_name": COMMAND, "std": math.sqrt(0.25)},
        ),
        "track_angular_velocity": RewardTermCfg(
            func=mdp.track_angular_velocity,
            weight=1.0,
            params={"command_name": COMMAND, "std": math.sqrt(0.25)},
        ),
        "upright": RewardTermCfg(
            func=velocity_mdp.upright,
            weight=1.0,
            params={"std": math.sqrt(0.2), "asset_cfg": robot_base()},
        ),
        "pose": RewardTermCfg(
            func=velocity_mdp.variable_posture,
            weight=1.0,
            params={
                "asset_cfg": robot_joints(),
                "command_name": COMMAND,
                "std_standing": {r".*hip": 0.05, r".*leg": 0.10, r".*knee": 0.15},
                "std_walking": {r".*hip": 0.15, r".*leg": 0.35, r".*knee": 0.50},
                "std_running": {r".*hip": 0.15, r".*leg": 0.35, r".*knee": 0.50},
                "walking_threshold": STAND_THRESHOLD,
                "running_threshold": 1.5,
            },
        ),
        "lin_vel_z": RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-0.5),
        "ang_vel_xy": RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05),
        "joint_pos_limits": RewardTermCfg(
            func=env_mdp.joint_pos_limits,
            weight=-1.0,
            params={"asset_cfg": robot_joints()},
        ),
        "action_rate": RewardTermCfg(func=env_mdp.action_rate_l2, weight=-0.1),
        "foot_clearance": RewardTermCfg(
            func=mdp.feet_clearance,
            weight=-2.0,
            params={
                "target_height": SWING_HEIGHT,
                "command_name": COMMAND,
                "command_threshold": STAND_THRESHOLD,
                "asset_cfg": robot_feet_sites(),
            },
        ),
        "foot_swing_height": RewardTermCfg(
            func=mdp.feet_swing_height,
            weight=-0.25,
            params={
                "sensor_name": CONTACT_SENSOR,
                "target_height": SWING_HEIGHT,
                "command_name": COMMAND,
                "command_threshold": STAND_THRESHOLD,
                "asset_cfg": robot_feet_sites(),
            },
        ),
        "gait_contact_timing": RewardTermCfg(
            func=mdp.feet_gait,
            weight=1.0,
            params={
                "period": TROT_PERIOD_S,
                "offset": TROT_OFFSETS,
                "stance_ratio": TROT_STANCE_RATIO,
                "command_name": COMMAND,
                "command_threshold": STAND_THRESHOLD,
                "sensor_name": CONTACT_SENSOR,
            },
        ),
        "gait_swing_arc": RewardTermCfg(
            func=mdp.feet_phase_height,
            weight=1.25,
            params={
                "period": TROT_PERIOD_S,
                "offset": TROT_OFFSETS,
                "stance_height": 0.03,
                "swing_height": SWING_HEIGHT,
                "stance_ratio": TROT_STANCE_RATIO,
                "std": 0.05,
                "command_name": COMMAND,
                "command_threshold": STAND_THRESHOLD,
                "asset_cfg": robot_feet_sites(),
            },
        ),
        "foot_slip": RewardTermCfg(
            func=velocity_mdp.feet_slip,
            weight=-0.1,
            params={
                "sensor_name": CONTACT_SENSOR,
                "command_name": COMMAND,
                "command_threshold": STAND_THRESHOLD,
                "asset_cfg": robot_feet_sites(),
            },
        ),
        "soft_landing": RewardTermCfg(
            func=velocity_mdp.soft_landing,
            weight=-1e-5,
            params={
                "sensor_name": CONTACT_SENSOR,
                "command_name": COMMAND,
                "command_threshold": STAND_THRESHOLD,
            },
        ),
        "is_terminated": RewardTermCfg(func=env_mdp.is_terminated, weight=-100.0),
    }

    # -- Terminations ---------------------------------------------------------
    terminations = {
        "time_out": TerminationTermCfg(func=env_mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=env_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
        ),
    }

    # -- Curriculum -----------------------------------------------------------
    curriculum = {
        "command_vel": CurriculumTermCfg(
            func=velocity_mdp.commands_vel,
            params={"command_name": COMMAND, "velocity_stages": COMMAND_STAGES},
        ),
    }

    # -- Play-mode overrides --------------------------------------------------
    if play:
        for name in (
            "push_robot",
            "foot_friction",
            "encoder_bias",
            "base_com",
            "motor_model",
        ):
            events.pop(name)
        events["reset_base"].params["pose_range"] = {}
        events["reset_joints"].params["position_range"] = (0.0, 0.0)
        commands[COMMAND].rel_standing_envs = 0.0
        for axis, value in PLAY_COMMAND_RANGES.items():
            setattr(commands[COMMAND].ranges, axis, value)
        curriculum = {}

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane", terrain_generator=None),
            entities={"robot": get_testudog_robot_cfg(primitive=primitive)},
            sensors=(foot_contact_sensor,),
            num_envs=1 if play else NUM_ENVS,
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum=curriculum,
        metrics={"mean_action_acc": MetricsTermCfg(func=env_mdp.mean_action_acc)},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name=BASE_BODY_NAME,
            distance=2.0,
            elevation=-10.0,
            azimuth=210.0,
        ),
        sim=SimulationCfg(
            nconmax=128,
            njmax=1500,
            mujoco=MujocoCfg(
                timestep=PHYSICS_DT,
                integrator="euler",
                iterations=10,
                ls_iterations=20,
                ccd_iterations=50,
            ),
        ),
        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,
    )


def _stage_ranges(stage: dict) -> dict:
    """Curriculum stage -> keyword arguments for ``UniformVelocityCommandCfg.Ranges``."""
    return {key: value for key, value in stage.items() if key != "step"}
