"""Flat-ground joystick walking for Testudog in Isaac Lab (primitive collisions).

A port of testudog/rl/mjlab/env_cfg.py: same observation layout (the 56-dim
policy contract), action, command curriculum, rewards and weights, resets,
domain randomization and terminations. Read it top to bottom like the mjlab
file. Differences that come from the simulator, not from the task:

- Physics is PhysX (Isaac Sim) at the same 4 ms step and 50 Hz control.
- Foot contact is the shin link's net contact force (> 1 N) instead of the
  MuJoCo foot-geom contact; foot sites are shin poses plus the MJCF offsets.
- Foot friction is randomized per shape of the shin links (PhysX material
  buckets), not one shared value for the four foot spheres.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

import isaaclab.envs.mdp as lab_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.utils import PresetCfg

from testudog.control_law import HOME_BASE_QPOS, HOME_JOINT_QPOS, HOME_KEYFRAME, JOINT_ORDER
from testudog.lab import mdp
from testudog.lab.actuator import VoltageDcmotorActuatorCfg
from testudog.rl.control import BASE_BODY_NAME, LEG_CORNERS, PRIMITIVE_ROBOT_XML, PolicyControlCfg

# Control runs at 1 / (PHYSICS_DT * DECIMATION) = 50 Hz, as in mjlab.
PHYSICS_DT = 0.004
DECIMATION = 5
EPISODE_LENGTH_S = 20.0
NUM_ENVS = 4096

# Joystick command limits (forward m/s, lateral m/s, yaw rad/s); widened at the
# listed env-step counts (iteration * 24 steps), identical to mjlab.
COMMAND_STAGES = [
    {"step": 0, "lin_vel_x": (-0.3, 0.5), "lin_vel_y": (-0.3, 0.3), "ang_vel_z": (-0.5, 0.5)},
    {"step": 2500 * 24, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.4, 0.4), "ang_vel_z": (-0.8, 0.8)},
]
PLAY_COMMAND_RANGES = {"lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.4, 0.4), "ang_vel_z": (-0.8, 0.8)}

STAND_THRESHOLD = 0.05
SWING_HEIGHT = 0.08
TROT_PERIOD_S = 0.6
TROT_OFFSETS = [0.0, 0.5, 0.0, 0.5]  # frontleft, frontright, backright, backleft
TROT_STANCE_RATIO = 0.56
COMMAND = "twist"

USD_PATH = Path(__file__).resolve().parents[1] / "isaac" / "testudog_primitive.usd"
SHIN_NAMES = [f"{corner}_shin" for corner in LEG_CORNERS]


def _mjcf_values():
    """Foot-site offsets in the shin frames, armature and frictionloss, from the MJCF."""
    model = mujoco.MjModel.from_xml_path(str(PRIMITIVE_ROBOT_XML))
    offsets = []
    for corner in LEG_CORNERS:
        site = model.site(f"{corner}_foot")
        if model.body(site.bodyid[0]).name != f"{corner}_shin":
            raise ValueError(f"{corner}_foot is not attached to {corner}_shin")
        offsets.append([float(v) for v in model.site_pos[site.id]])
    dofs = [model.jnt_dofadr[model.joint(name).id] for name in JOINT_ORDER]
    armature = {name: float(model.dof_armature[d]) for name, d in zip(JOINT_ORDER, dofs)}
    friction = {name: float(model.dof_frictionloss[d]) for name, d in zip(JOINT_ORDER, dofs)}
    return offsets, armature, friction


FOOT_OFFSETS, JOINT_ARMATURE, JOINT_FRICTION = _mjcf_values()


def _home_offsets():
    """Base-frame xy of each foot site relative to its shoulder, and of each shoulder
    relative to the base, at the home keyframe (the Raibert reference)."""
    model = mujoco.MjModel.from_xml_path(str(PRIMITIVE_ROBOT_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOME_KEYFRAME).id)
    mujoco.mj_kinematics(model, data)
    base = model.body(BASE_BODY_NAME).id
    to_base = data.xmat[base].reshape(3, 3).T
    foot, shoulder = [], []
    for corner in LEG_CORNERS:
        s = to_base @ (data.xpos[model.body(f"{corner}_shoulder").id] - data.xpos[base])
        f = to_base @ (data.site_xpos[model.site(f"{corner}_foot").id] - data.xpos[base])
        foot.append([float(v) for v in (f - s)[:2]])
        shoulder.append([float(v) for v in s[:2]])
    return foot, shoulder


FOOT_HOME_OFFSETS, SHOULDER_OFFSETS = _home_offsets()


def robot_joints() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=list(JOINT_ORDER), preserve_order=True)


def robot_feet() -> SceneEntityCfg:
    """The shin links, in foot order; foot sites are offsets from them."""
    return SceneEntityCfg("robot", body_names=SHIN_NAMES, preserve_order=True)


def feet_contact() -> SceneEntityCfg:
    return SceneEntityCfg("feet_contact", body_names=SHIN_NAMES, preserve_order=True)


def robot_base() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=[BASE_BODY_NAME])


# -- Robot ----------------------------------------------------------------------
TESTUDOG_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD_PATH),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=HOME_BASE_QPOS[:3],
        rot=(*HOME_BASE_QPOS[4:7], HOME_BASE_QPOS[3]),  # MuJoCo wxyz -> Isaac Lab xyzw
        joint_pos=dict(zip(JOINT_ORDER, HOME_JOINT_QPOS, strict=True)),
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": VoltageDcmotorActuatorCfg(
            joint_names_expr=list(JOINT_ORDER),
            stiffness=PolicyControlCfg().kp,
            damping=PolicyControlCfg().kd,
            actuator_effort_limit=9.0,
            joint_effort_limit=9.0,
            armature=JOINT_ARMATURE,
            friction=JOINT_FRICTION,
            dynamic_friction=JOINT_FRICTION,
            physics_dt=PHYSICS_DT,
        )
    },
)


@configclass
class TestudogPhysicsCfg(PresetCfg):
    """PhysX through Isaac Sim, or kit-less OVPhysX when Isaac Sim is absent."""

    isaacsim_physx = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    ovphysx = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    physx = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    default = physx


@configclass
class TestudogSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        # friction 1.0 x "multiply" leaves the robot material's MJCF friction.
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = TESTUDOG_CFG
    feet_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_shin", history_length=3, track_air_time=True
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9))
    )


# -- Observations ---------------------------------------------------------------
# Order matters: this is the 56-dim layout of testudog.rl.policy_contract.
_GAIT = {
    "period": TROT_PERIOD_S,
    "offset": TROT_OFFSETS,
    "command_name": COMMAND,
    "command_threshold": STAND_THRESHOLD,
}


@configclass
class PolicyObsCfg(ObsGroup):
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    command = ObsTerm(func=lab_mdp.generated_commands, params={"command_name": COMMAND})
    joint_pos = ObsTerm(
        func=lab_mdp.joint_pos_rel, params={"asset_cfg": robot_joints()}, noise=Unoise(n_min=-0.01, n_max=0.01)
    )
    joint_vel = ObsTerm(
        func=lab_mdp.joint_vel_rel, params={"asset_cfg": robot_joints()}, noise=Unoise(n_min=-1.5, n_max=1.5)
    )
    last_action = ObsTerm(func=lab_mdp.last_action)
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
    gait_phase = ObsTerm(func=mdp.gait_phase, params=_GAIT)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CriticObsCfg(PolicyObsCfg):
    """Everything the actor sees, clean, plus privileged simulation state."""

    foot_contact = ObsTerm(func=mdp.foot_contact, params={"sensor_cfg": feet_contact()})
    foot_height = ObsTerm(func=mdp.foot_height, params={"asset_cfg": robot_feet()})
    foot_air_time = ObsTerm(func=mdp.foot_air_time, params={"sensor_cfg": feet_contact()})
    foot_contact_forces = ObsTerm(func=mdp.foot_contact_forces, params={"sensor_cfg": feet_contact()})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    policy: PolicyObsCfg = PolicyObsCfg()
    critic: CriticObsCfg = CriticObsCfg()


# -- Actions ----------------------------------------------------------------------
@configclass
class ActionsCfg:
    # target = HOME_JOINT_QPOS + action * 0.25 - encoder bias, then the MIT servo.
    joint_pos = mdp.BiasedJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(JOINT_ORDER),
        preserve_order=True,
        scale=PolicyControlCfg().action_scale,
        use_default_offset=True,
        encoder_bias_range=(-0.015, 0.015),
    )


# -- Commands ---------------------------------------------------------------------
@configclass
class CommandsCfg:
    twist = lab_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 8.0),
        rel_standing_envs=0.2,
        heading_command=False,
        debug_vis=False,
        ranges=lab_mdp.UniformVelocityCommandCfg.Ranges(
            **{k: v for k, v in COMMAND_STAGES[0].items() if k != "step"}
        ),
    )


# -- Resets and domain randomization ----------------------------------------------
@configclass
class EventsCfg:
    reset_base = EventTerm(
        func=lab_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)}, "velocity_range": {}},
    )
    reset_joints = EventTerm(
        func=lab_mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0), "asset_cfg": robot_joints()},
    )
    foot_friction = EventTerm(
        func=lab_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": robot_feet(),
            "static_friction_range": (0.4, 1.2),
            "dynamic_friction_range": (0.4, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    base_com = EventTerm(
        func=lab_mdp.randomize_rigid_body_com,
        mode="startup",
        params={"asset_cfg": robot_base(), "com_range": {"x": (-0.025, 0.025), "y": (-0.025, 0.025), "z": (-0.02, 0.02)}},
    )
    motor_model = EventTerm(func=mdp.randomize_voltage_actuator, mode="startup", params={})
    push_robot = EventTerm(
        func=lab_mdp.push_by_setting_velocity,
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
            }
        },
    )


# -- Rewards --------------------------------------------------------------------------
_ACTIVE = {"command_name": COMMAND, "command_threshold": STAND_THRESHOLD}


@configclass
class RewardsCfg:
    track_linear_velocity = RewTerm(
        func=mdp.track_linear_velocity, weight=2.0, params={"command_name": COMMAND, "std": math.sqrt(0.25)}
    )
    track_angular_velocity = RewTerm(
        func=mdp.track_angular_velocity, weight=1.0, params={"command_name": COMMAND, "std": math.sqrt(0.25)}
    )
    upright = RewTerm(func=mdp.upright, weight=1.0, params={"std": math.sqrt(0.2)})
    pose = RewTerm(
        func=mdp.variable_posture,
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
    )
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.5)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_pos_limits = RewTerm(func=lab_mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": robot_joints()})
    action_rate = RewTerm(func=lab_mdp.action_rate_l2, weight=-0.1)
    foot_clearance = RewTerm(
        func=mdp.feet_clearance,
        weight=-2.0,
        params={"target_height": SWING_HEIGHT, "asset_cfg": robot_feet(), **_ACTIVE},
    )
    foot_swing_height = RewTerm(
        func=mdp.feet_swing_height,
        weight=-0.25,
        params={"sensor_cfg": feet_contact(), "target_height": SWING_HEIGHT, "asset_cfg": robot_feet(), **_ACTIVE},
    )
    gait_contact_timing = RewTerm(
        func=mdp.feet_gait,
        weight=1.0,
        params={
            "period": TROT_PERIOD_S,
            "offset": TROT_OFFSETS,
            "stance_ratio": TROT_STANCE_RATIO,
            "sensor_cfg": feet_contact(),
            **_ACTIVE,
        },
    )
    gait_swing_arc = RewTerm(
        func=mdp.feet_phase_height,
        weight=1.25,
        params={
            "period": TROT_PERIOD_S,
            "offset": TROT_OFFSETS,
            "stance_height": 0.03,
            "swing_height": SWING_HEIGHT,
            "stance_ratio": TROT_STANCE_RATIO,
            "std": 0.05,
            "asset_cfg": robot_feet(),
            **_ACTIVE,
        },
    )
    foot_slip = RewTerm(
        func=mdp.feet_slip, weight=-0.1, params={"sensor_cfg": feet_contact(), "asset_cfg": robot_feet(), **_ACTIVE}
    )
    soft_landing = RewTerm(func=mdp.soft_landing, weight=-1e-5, params={"sensor_cfg": feet_contact(), **_ACTIVE})
    is_terminated = RewTerm(func=lab_mdp.is_terminated, weight=-100.0)


# -- Terminations and curriculum ------------------------------------------------------
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=lab_mdp.time_out, time_out=True)
    fell_over = DoneTerm(func=lab_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})


@configclass
class CurriculumCfg:
    command_vel = CurrTerm(
        func=mdp.commands_vel, params={"command_name": COMMAND, "velocity_stages": COMMAND_STAGES}
    )


# -- Environment ------------------------------------------------------------------------
@configclass
class TestudogFlatEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(physics=TestudogPhysicsCfg())
    scene: TestudogSceneCfg = TestudogSceneCfg(num_envs=NUM_ENVS, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    viewer: ViewerCfg = ViewerCfg(eye=(1.6, 1.6, 0.9), origin_type="asset_root", asset_name="robot")
    foot_offsets: list = FOOT_OFFSETS

    # Class constants (not config fields): physics step and steps per policy action.
    CONTROL_PHYSICS_DT = PHYSICS_DT
    CONTROL_DECIMATION = DECIMATION

    def __post_init__(self):
        self.decimation = self.CONTROL_DECIMATION
        self.episode_length_s = EPISODE_LENGTH_S
        self.sim.dt = self.CONTROL_PHYSICS_DT
        self.sim.render_interval = DECIMATION
        self.sim.physics_material = self.scene.terrain.physics_material
        # Run the Testudog motor model in Isaac Lab; native (Newton / host
        # adapter) execution only supports Isaac Lab's built-in actuator models.
        self.sim.use_newton_actuators = False
        self.scene.feet_contact.update_period = self.sim.dt
        self.scene.robot.actuators["legs"].physics_dt = self.sim.dt

    def play_mode(self):
        """Play: no noise, pushes or randomization; fixed wide command ranges."""
        super().play_mode()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        for name in ("push_robot", "foot_friction", "base_com", "motor_model"):
            setattr(self.events, name, None)
        self.events.reset_base.params["pose_range"] = {}
        self.events.reset_joints.params["position_range"] = (0.0, 0.0)
        self.actions.joint_pos.encoder_bias_range = (0.0, 0.0)
        self.commands.twist.rel_standing_envs = 0.0
        self.commands.twist.debug_vis = True
        for axis, value in PLAY_COMMAND_RANGES.items():
            setattr(self.commands.twist.ranges, axis, value)
        self.curriculum.command_vel = None


# -- 200 Hz command streaming ------------------------------------------------------
STREAM_PHYSICS_DT = 0.0025  # 400 Hz simulated MIT servo; two physics steps per 200 Hz command
STREAM_DECIMATION = 8  # still a 50 Hz policy


@configclass
class TestudogFlatStreamEnvCfg(TestudogFlatEnvCfg):
    """Same task; the 50 Hz policy's targets reach the servo as a 200 Hz MIT command
    stream (testudog.command_stream), with 0-5 ms of latency. Choose the
    interpolation to match the robot, e.g. ``env.actions.joint_pos.interpolation=hold``."""

    CONTROL_PHYSICS_DT = STREAM_PHYSICS_DT
    CONTROL_DECIMATION = STREAM_DECIMATION

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos = mdp.StreamedJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(JOINT_ORDER),
            preserve_order=True,
            scale=PolicyControlCfg().action_scale,
            use_default_offset=True,
            encoder_bias_range=(-0.015, 0.015),
            command_hz=200.0,
            interpolation="linear",
            delay_ticks=(0, 1),
        )


# -- Gait v2: knees, quicker steps, Raibert placement, four-foot stance -------------
GAIT_PERIOD_S = 0.45  # was 0.6: quicker, shorter steps
GAIT_ACTION_SCALE = {r".*hip": 0.25, r".*leg": 0.35, r".*knee": 0.5}  # rad per unit action


@configclass
class TestudogFlatGaitEnvCfg(TestudogFlatStreamEnvCfg):
    """The 200 Hz streaming task with gait shaping from the model_10000 analysis
    (scripts/isaaclab/analyze_gait.py):

    - the knee sat at the action limit (home + 0.25 rad) through every swing, so
      the action scale is per joint: hip 0.25, thigh 0.35, knee 0.5 rad. This
      changes the policy output contract (``GAIT_ACTION_SCALE``);
    - the trot clock is 0.45 s instead of 0.6 s, for shorter, quicker steps;
    - touchdowns are rewarded at the Raibert neutral point, home offset +
      v * T_stance / 2;
    - standing rewards four feet on the ground and penalizes joint motion (the
      policy stood on three legs);
    - the posture term lets the knee bend further while walking.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = dict(GAIT_ACTION_SCALE)
        for obs in (self.observations.policy, self.observations.critic):
            obs.gait_phase.params["period"] = GAIT_PERIOD_S
        self.rewards.gait_contact_timing.params["period"] = GAIT_PERIOD_S
        self.rewards.gait_swing_arc.params["period"] = GAIT_PERIOD_S
        for regime in ("std_walking", "std_running"):
            self.rewards.pose.params[regime] = {r".*hip": 0.15, r".*leg": 0.45, r".*knee": 0.80}
        self.rewards.stand_feet_contact = RewTerm(
            func=mdp.stand_feet_contact, weight=1.0, params={"sensor_cfg": feet_contact(), **_ACTIVE}
        )
        self.rewards.stand_still = RewTerm(
            func=mdp.stand_still_joint_vel, weight=-0.02, params={"asset_cfg": robot_joints(), **_ACTIVE}
        )
        self.rewards.raibert_placement = RewTerm(
            func=mdp.raibert_foot_placement,
            weight=0.5,
            params={
                "sensor_cfg": feet_contact(),
                "asset_cfg": robot_feet(),
                "home_offsets": FOOT_HOME_OFFSETS,
                "shoulder_offsets": SHOULDER_OFFSETS,
                "stance_time": GAIT_PERIOD_S * TROT_STANCE_RATIO,
                "std": 0.05,
                **_ACTIVE,
            },
        )



# -- Gait v3: lift the foot before swinging it forward ---------------------------
TRACKING_STD = 0.3  # was sqrt(0.25) = 0.5: a 0.3 m/s miss now keeps 37 % of the reward, not 70 %
GAIT_GATE_STD = 0.3  # gait rewards scaled by exp(-tracking error^2 / 0.3^2)
SCUFF_RAMP_ITERATIONS = (1500, 3500)  # foot_scuff weight 0 -> -1.0 over these PPO iterations
STEPS_PER_ITERATION = 24  # agents.py num_steps_per_env

@configclass
class TestudogFlatGaitLiftEnvCfg(TestudogFlatGaitEnvCfg):
    """Gait v2 plus clearance shaping against foot dragging (sim-to-real scuffing).

    The model_7800 analysis (analyze_gait.py): the foot left the ground at ~15 deg
    and did ~30 % of its forward travel within 2 cm of the floor. Here:

    - the swing reference rises to full height in the first quarter of the swing,
      carries the foot, and drops it over the last quarter (``lift_first``);
    - ``foot_scuff`` penalizes horizontal foot speed weighted by how far the foot
      is below 3 cm, in or out of contact. It is ramped in after the policy can
      walk (iterations 1500-3500); from the start it stops walking being learned;
    - velocity tracking uses a tighter kernel, and the trot timing, swing arc and
      Raibert rewards are scaled by how well the base tracks the command.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.gait_swing_arc.params["profile"] = "lift_first"
        self.rewards.gait_swing_arc.params["edge"] = 0.25
        self.rewards.foot_scuff = RewTerm(
            func=mdp.foot_scuff,
            weight=0.0,  # ramped in by the curriculum below
            params={"clearance": 0.03, "foot_radius": 0.03, "asset_cfg": robot_feet(), **_ACTIVE},
        )
        # From iteration 0 the scuff penalty blocks walking (any early forward
        # shuffle is punished, so the policy stands still): learn to walk first,
        # then ramp it to full weight.
        self.curriculum.foot_scuff_ramp = CurrTerm(
            func=mdp.reward_weight_ramp,
            params={
                "term_name": "foot_scuff",
                "start_step": SCUFF_RAMP_ITERATIONS[0] * STEPS_PER_ITERATION,
                "end_step": SCUFF_RAMP_ITERATIONS[1] * STEPS_PER_ITERATION,
                "final_weight": -1.0,
            },
        )
        # Walking has to beat standing still (the tall home pose learned to squat its
        # rear and tap one front foot): a tighter tracking kernel, and gait rewards
        # that pay only while the base follows the command.
        for term in (self.rewards.track_linear_velocity, self.rewards.track_angular_velocity):
            term.params["std"] = TRACKING_STD
        for term in (self.rewards.gait_contact_timing, self.rewards.gait_swing_arc, self.rewards.raibert_placement):
            term.params["gate_std"] = GAIT_GATE_STD


@configclass
class TestudogFlatGaitLiftFinetuneEnvCfg(TestudogFlatGaitLiftEnvCfg):
    """For fine-tuning a trained gait policy: commands start at the full ranges
    (a resumed run restarts the env step counter, which would replay the curriculum)."""

    def __post_init__(self):
        super().__post_init__()
        last = COMMAND_STAGES[-1]
        for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
            setattr(self.commands.twist.ranges, axis, last[axis])
        self.curriculum.command_vel = None
        # The resumed policy already walks: scuff penalty at full weight from the start.
        self.rewards.foot_scuff.weight = self.curriculum.foot_scuff_ramp.params["final_weight"]
        self.curriculum.foot_scuff_ramp = None


# -- GaitLift v2: 8 cm of lift, velocity feed-forward ------------------------------
FOOT_RADIUS = 0.03
SWING_LIFT_V2 = 0.08  # foot lift above the floor [m]; the foot site is the sphere centre


def _gait_lift_v2(cfg: TestudogFlatGaitLiftEnvCfg) -> None:
    """tall_home_v2 lifted its feet 5.4-5.8 cm, not 8: foot_clearance and
    foot_swing_height aimed the foot *site* (sphere centre) at 0.08 m, i.e. 5 cm of
    lift, while the swing arc asked for 0.03 + 0.08 = 0.11 m. All three now aim at
    8 cm of lift. The stream also sends the interpolation's rate as the MIT
    velocity target, so kd stops braking the ramp (the 5 ms knee torque chatter)."""
    site_z = FOOT_RADIUS + SWING_LIFT_V2
    cfg.rewards.foot_clearance.params["target_height"] = site_z
    cfg.rewards.foot_swing_height.params["target_height"] = site_z
    cfg.rewards.gait_swing_arc.params["stance_height"] = FOOT_RADIUS
    cfg.rewards.gait_swing_arc.params["swing_height"] = SWING_LIFT_V2
    cfg.actions.joint_pos.velocity_feedforward = True


@configclass
class TestudogFlatGaitLiftV2EnvCfg(TestudogFlatGaitLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _gait_lift_v2(self)


@configclass
class TestudogFlatGaitLiftV2FinetuneEnvCfg(TestudogFlatGaitLiftFinetuneEnvCfg):
    """GaitLift v2 for fine-tuning a GaitLift policy (e.g. tall_home_v2)."""

    def __post_init__(self):
        super().__post_init__()
        _gait_lift_v2(self)
