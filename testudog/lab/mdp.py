"""Testudog observation, reward, event, action and curriculum terms for Isaac Lab.

Ports of testudog/rl/mjlab/mdp.py and the mjlab library terms that the MuJoCo
task uses (``upright``, ``variable_posture``, ``feet_slip``, ``soft_landing``,
``commands_vel``, ``encoder_bias``), so the two tasks compute the same things.

Isaac Lab has no MJCF sites: a foot site is its shin link pose plus the site's
fixed offset from the MJCF (``FOOT_OFFSETS``). Foot contact is the net contact
force on the shin link, which in the primitive model is the foot sphere unless
the shin itself hits the ground. Quaternions are Isaac Lab's (x, y, z, w).
The foot offsets come from ``env.cfg.foot_offsets`` (set by env_cfg.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from isaaclab.utils.string import resolve_matching_names_values

from testudog.command_stream import CommandStream, StreamCfg
from testudog.lab.actuator import VoltageDcmotorActuator
from testudog.rl.control import LEG_CORNERS

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor

_ROBOT = SceneEntityCfg("robot")
CONTACT_FORCE_THRESHOLD = 1.0  # N, Isaac Lab's ContactSensor default


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _command_active(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """1.0 for envs whose joystick command asks the robot to move."""
    command = env.command_manager.get_command(command_name)
    magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    return (magnitude > threshold).float()


def _tracking_gate(env: ManagerBasedRLEnv, command_name: str, gate_std: float | None) -> torch.Tensor:
    """How well the base follows the command, in (0, 1]; 1 when ``gate_std`` is None.

    exp(-(|v_xy - v_cmd|^2 + (w_z - w_cmd)^2) / gate_std^2). Multiplying gait
    rewards by it pays for stepping only while the robot actually moves as
    commanded, so stepping in place cannot collect them.
    """
    if gate_std is None:
        return torch.ones(env.num_envs, device=env.device)
    command = env.command_manager.get_command(command_name)
    asset = env.scene["robot"]
    lin = asset.data.root_link_lin_vel_b.torch[:, :2]
    yaw = asset.data.root_link_ang_vel_b.torch[:, 2]
    error = torch.sum(torch.square(command[:, :2] - lin), dim=1) + torch.square(command[:, 2] - yaw)
    return torch.exp(-error / gate_std**2)


def _feet(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    """World position and linear velocity of the foot sites, (B, 4, 3) each.

    ``asset_cfg.body_ids`` are the shin links in foot order; ``env.cfg.foot_offsets``
    is the site position in each shin frame.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    offsets = torch.as_tensor(env.cfg.foot_offsets, device=env.device, dtype=torch.float32)
    pos = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    lever = quat_apply(quat, offsets.expand_as(pos))
    vel = asset.data.body_link_lin_vel_w.torch[:, asset_cfg.body_ids]
    omega = asset.data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids]
    return pos + lever, vel + torch.cross(omega, lever, dim=-1)


def _torch(value) -> torch.Tensor:
    """Sensor buffers are warp-backed with a ``.torch`` view in this Isaac Lab; plain tensors elsewhere."""
    return value.torch if hasattr(value, "torch") else value


def _scan_hits(env: ManagerBasedRLEnv, scan_cfg: SceneEntityCfg) -> torch.Tensor:
    """World positions of the height scanner's ray hits, (B, N, 3). Misses (inf) read as z = 0."""
    hits = _torch(env.scene.sensors[scan_cfg.name].data.ray_hits_w)
    return torch.nan_to_num(hits, nan=0.0, posinf=0.0, neginf=0.0)


def _ground_z(hits: torch.Tensor, xy: torch.Tensor, radius: float) -> torch.Tensor:
    """Terrain height under points ``xy`` (B, K, 2), from scan hits (B, N, 3), (B, K).

    The highest hit within ``radius``, so a foot standing on a step edge reads the
    step, not the floor below it; the nearest hit when none is that close.
    """
    dist = torch.cdist(xy, hits[..., :2])
    z = hits[..., 2].unsqueeze(1).expand_as(dist)
    near = torch.where(dist < radius, z, torch.full_like(z, -torch.inf)).amax(dim=-1)
    nearest = torch.gather(hits[..., 2], 1, dist.argmin(dim=-1))
    return torch.where(torch.isfinite(near), near, nearest)


# Foot sphere radius plus half a 5 cm scan cell.
GROUND_SEARCH_RADIUS = 0.055


def _foot_z(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, scan_cfg: SceneEntityCfg | None) -> torch.Tensor:
    """Height of each foot site, (B, 4): world z on flat ground, or above the
    terrain under the foot when a height scanner ``scan_cfg`` is given."""
    pos = _feet(env, asset_cfg)[0]
    if scan_cfg is None:
        return pos[..., 2]
    return pos[..., 2] - _ground_z(_scan_hits(env, scan_cfg), pos[..., :2], GROUND_SEARCH_RADIUS)


def _in_contact(sensor: ContactSensor, body_ids) -> torch.Tensor:
    forces = sensor.data.net_forces_w.torch[:, body_ids]
    return torch.linalg.norm(forces, dim=-1) > CONTACT_FORCE_THRESHOLD


def foot_phase_fraction(env: ManagerBasedRLEnv, period: float, offset: list[float]) -> torch.Tensor:
    """Gait phase of each foot in [0, 1), from the episode clock plus a per-foot offset."""
    global_phase = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
    offsets = torch.as_tensor(offset, device=env.device, dtype=torch.float32)
    return (global_phase + offsets.view(1, -1)) % 1.0


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def base_lin_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Base-origin (link frame) velocity, as the IMU body-centre correction gives."""
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b.torch


def base_ang_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch


def projected_gravity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.projected_gravity_b.torch


def gait_phase(
    env: ManagerBasedRLEnv, period: float, offset: list[float], command_name: str, command_threshold: float
) -> torch.Tensor:
    """Actor input: sin and cos of every foot's phase, zeroed when told to stand."""
    angle = foot_phase_fraction(env, period, offset) * 2.0 * torch.pi
    out = torch.cat((torch.sin(angle), torch.cos(angle)), dim=1)
    return out * _command_active(env, command_name, command_threshold).unsqueeze(1)


def foot_height(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, scan_cfg: SceneEntityCfg | None = None
) -> torch.Tensor:
    """Foot site heights: world z (flat ground), or above the terrain with ``scan_cfg``."""
    return _foot_z(env, asset_cfg, scan_cfg)


def height_scan(env: ManagerBasedRLEnv, scan_cfg: SceneEntityCfg, offset: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Actor input: base_z - terrain_z - offset at every scan cell (policy_contract).

    Measured from the base origin, not the ray-caster frame, so the ray start
    height (cast from well above the robot) does not enter the observation.
    """
    base_z = env.scene[asset_cfg.name].data.root_link_pos_w.torch[:, 2:3]
    return base_z - _scan_hits(env, scan_cfg)[..., 2] - offset


def base_com(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Privileged: the base centre of mass in the base frame (randomized at startup)."""
    return env.scene[asset_cfg.name].data.body_com_pos_b.torch[:, asset_cfg.body_ids[0]]


def motor_strength(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Privileged: per-env mean of the randomized kp, torque-limit and resistance scales, (B, 3)."""
    asset: Articulation = env.scene[asset_cfg.name]
    scales = []
    for actuator in asset.actuators.values():
        if isinstance(actuator, VoltageDcmotorActuator):
            kp = actuator.stiffness / actuator.default_stiffness
            scales.append(torch.stack((kp, actuator.torque_scale, actuator.resistance_scale), dim=-1))
    return torch.cat(scales, dim=1).mean(dim=1)


def foot_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    return _in_contact(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids).float()


def foot_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]


def foot_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].flatten(start_dim=1)
    return torch.sign(forces) * torch.log1p(torch.abs(forces))


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------


def track_linear_velocity(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    actual = env.scene[asset_cfg.name].data.root_link_lin_vel_b.torch
    xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
    z_error = torch.square(actual[:, 2])
    return torch.exp(-(xy_error + z_error) / std**2)


def track_angular_velocity(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    actual = env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch
    z_error = torch.square(command[:, 2] - actual[:, 2])
    xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
    return torch.exp(-(z_error + xy_error) / std**2)


def upright(env: ManagerBasedRLEnv, std: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """exp(-|g_xy|^2 / std^2) with g the gravity direction in the base frame."""
    gravity_b = env.scene[asset_cfg.name].data.projected_gravity_b.torch
    return torch.exp(-torch.sum(torch.square(gravity_b[:, :2]), dim=1) / std**2)


def lin_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    return torch.square(env.scene[asset_cfg.name].data.root_link_lin_vel_w.torch[:, 2])


def ang_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    return torch.sum(torch.square(env.scene[asset_cfg.name].data.root_link_ang_vel_w.torch[:, :2]), dim=1)


class variable_posture(ManagerTermBase):
    """exp(-mean(err^2 / std^2)) around the home pose, std chosen by command speed."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        asset: Articulation = env.scene[asset_cfg.name]
        _, names = asset.find_joints(asset_cfg.joint_names, preserve_order=True)
        self.std = {}
        for regime in ("std_standing", "std_walking", "std_running"):
            _, _, values = resolve_matching_names_values(cfg.params[regime], names, preserve_order=True)
            self.std[regime] = torch.tensor(values, device=env.device, dtype=torch.float32)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std_standing,
        std_walking,
        std_running,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        walking_threshold: float = 0.5,
        running_threshold: float = 1.5,
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        speed = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
        standing = (speed < walking_threshold).float().unsqueeze(1)
        walking = ((speed >= walking_threshold) & (speed < running_threshold)).float().unsqueeze(1)
        running = (speed >= running_threshold).float().unsqueeze(1)
        std = (
            self.std["std_standing"] * standing
            + self.std["std_walking"] * walking
            + self.std["std_running"] * running
        )
        ids = asset_cfg.joint_ids
        error = asset.data.joint_pos.torch[:, ids] - asset.data.default_joint_pos.torch[:, ids]
        return torch.exp(-torch.mean(torch.square(error) / std**2, dim=1))


def feet_clearance(
    env: ManagerBasedRLEnv,
    target_height: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
    scan_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize fast-moving feet that are not at the target swing height."""
    vel = _feet(env, asset_cfg)[1]
    speed = torch.linalg.norm(vel[..., :2], dim=-1)
    cost = torch.sum(torch.abs(_foot_z(env, asset_cfg, scan_cfg) - target_height) * speed, dim=1)
    return cost * _command_active(env, command_name, command_threshold)


class feet_swing_height(ManagerTermBase):
    """Penalize swing peaks that miss the target height, evaluated at touchdown."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        num_feet = len(cfg.params["asset_cfg"].body_names)
        self.peak_heights = torch.zeros((env.num_envs, num_feet), device=env.device)

    def reset(self, env_ids=None):
        self.peak_heights[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        target_height: float,
        command_name: str,
        command_threshold: float,
        asset_cfg: SceneEntityCfg,
        scan_cfg: SceneEntityCfg | None = None,
    ) -> torch.Tensor:
        sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        foot_z = _foot_z(env, asset_cfg, scan_cfg)
        in_air = ~_in_contact(sensor, sensor_cfg.body_ids)
        self.peak_heights.copy_(torch.where(in_air, torch.maximum(self.peak_heights, foot_z), self.peak_heights))
        landed = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids].float()
        error = self.peak_heights / target_height - 1.0
        cost = torch.sum(torch.square(error) * landed, dim=1)
        cost = cost * _command_active(env, command_name, command_threshold)
        num_landings = torch.clamp(torch.sum(landed), min=1.0)
        env.extras.setdefault("log", {})["Metrics/peak_height_mean"] = (
            torch.sum(self.peak_heights * landed) / num_landings
        )
        self.peak_heights.masked_fill_(landed > 0, 0.0)
        return cost


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    stance_ratio: float,
    command_name: str,
    command_threshold: float,
    sensor_cfg: SceneEntityCfg,
    gate_std: float | None = None,
) -> torch.Tensor:
    """Reward feet that are on the ground exactly when the trot clock says so."""
    in_contact = _in_contact(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids)
    should_stance = foot_phase_fraction(env, period, offset) < stance_ratio
    match = (should_stance == in_contact).float().mean(dim=1)
    # Pronking (all feet together) is never part of a trot; penalize it.
    all_sync = torch.all(in_contact, dim=1) | torch.all(~in_contact, dim=1)
    expected_sync = torch.all(should_stance, dim=1) | torch.all(~should_stance, dim=1)
    score = torch.clamp(match - 0.5 * (all_sync & ~expected_sync).float(), min=0.0)
    return score * _command_active(env, command_name, command_threshold) * _tracking_gate(env, command_name, gate_std)


def feet_phase_height(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    stance_height: float,
    swing_height: float,
    stance_ratio: float,
    std: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
    profile: str = "sine",
    edge: float = 0.25,
    gate_std: float | None = None,
    scan_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward each foot for following a swing height profile timed by the trot clock.

    ``profile="sine"``: half-sine over the swing (slow rise and fall).
    ``profile="lift_first"``: rise to full height in the first ``edge`` of the
    swing, carry the foot at height, come straight down over the last ``edge``
    (smoothstep edges). The foot clears the ground before it travels forward.
    """
    phase = foot_phase_fraction(env, period, offset)
    swing_progress = torch.clamp((phase - stance_ratio) / (1.0 - stance_ratio), 0.0, 1.0)
    if profile == "sine":
        shape = torch.sin(torch.pi * swing_progress)
    elif profile == "lift_first":
        u = torch.clamp(torch.minimum(swing_progress, 1.0 - swing_progress) / edge, 0.0, 1.0)
        shape = u * u * (3.0 - 2.0 * u)
    else:
        raise ValueError(f"unknown swing profile {profile!r}")
    target = stance_height + swing_height * shape
    target = torch.where(phase < stance_ratio, torch.full_like(target, stance_height), target)
    foot_z = _foot_z(env, asset_cfg, scan_cfg)
    error = torch.mean(torch.square(foot_z - target), dim=1)
    return (
        torch.exp(-error / std**2)
        * _command_active(env, command_name, command_threshold)
        * _tracking_gate(env, command_name, gate_std)
    )


def foot_scuff(
    env: ManagerBasedRLEnv,
    clearance: float,
    foot_radius: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
    scan_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Foot horizontal speed weighted by how far the foot is below ``clearance``.

    sum over feet of |v_xy| * clamp(1 - h / clearance, 0, 1), with h the height
    of the bottom of the foot sphere. Zero for a planted foot (no speed) or a
    foot carried above the clearance; largest for a foot sliding along the
    ground, in or out of contact, e.g. a shallow liftoff that drags forward.
    """
    vel = _feet(env, asset_cfg)[1]
    lowness = torch.clamp(1.0 - (_foot_z(env, asset_cfg, scan_cfg) - foot_radius) / clearance, 0.0, 1.0)
    speed = torch.linalg.norm(vel[..., :2], dim=-1)
    return torch.sum(speed * lowness, dim=1) * _command_active(env, command_name, command_threshold)


def feet_slip(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize foot xy speed squared while in contact."""
    in_contact = _in_contact(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids).float()
    speed = torch.linalg.norm(_feet(env, asset_cfg)[1][..., :2], dim=-1)
    cost = torch.sum(torch.square(speed) * in_contact, dim=1)
    env.extras.setdefault("log", {})["Metrics/slip_velocity_mean"] = torch.sum(speed * in_contact) / torch.clamp(
        torch.sum(in_contact), min=1
    )
    return cost * _command_active(env, command_name, command_threshold)


def soft_landing(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str, command_threshold: float
) -> torch.Tensor:
    """Penalize the contact force magnitude at touchdown."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = torch.linalg.norm(sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids], dim=-1)
    first_contact = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids].float()
    impact = force * first_contact
    env.extras.setdefault("log", {})["Metrics/landing_force_mean"] = torch.sum(impact) / torch.clamp(
        torch.sum(first_contact), min=1
    )
    return torch.sum(impact, dim=1) * _command_active(env, command_name, command_threshold)


def stand_feet_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str, command_threshold: float
) -> torch.Tensor:
    """Fraction of feet on the ground while the command says stand (0 while walking)."""
    in_contact = _in_contact(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids).float()
    return in_contact.mean(dim=1) * (1.0 - _command_active(env, command_name, command_threshold))


def stand_still_joint_vel(
    env: ManagerBasedRLEnv, command_name: str, command_threshold: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Sum of squared joint speeds while the command says stand."""
    qd = env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(qd), dim=1) * (1.0 - _command_active(env, command_name, command_threshold))


class raibert_foot_placement(ManagerTermBase):
    """Reward touchdowns at the Raibert neutral point, exp(-|e|^2 / std^2) per landing.

    Target, per foot, in the heading frame relative to its shoulder: the foot's
    home-pose offset plus v_cmd * T_stance / 2 (the commanded base velocity,
    yaw rate included, at the shoulder). ``home_offsets`` (foot - shoulder) and
    ``shoulder_offsets`` (shoulder - base) are (4, 2) in the base frame, from the
    MJCF home pose (env_cfg.FOOT_HOME_OFFSETS, SHOULDER_OFFSETS).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.home = torch.tensor(cfg.params["home_offsets"], device=env.device, dtype=torch.float32)
        self.shoulder = torch.tensor(cfg.params["shoulder_offsets"], device=env.device, dtype=torch.float32)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        shoulders = [name.replace("_shin", "_shoulder") for name in cfg.params["asset_cfg"].body_names]
        self.shoulder_ids, _ = asset.find_bodies(shoulders, preserve_order=True)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        home_offsets,
        shoulder_offsets,
        stance_time: float,
        std: float,
        command_name: str,
        command_threshold: float,
        gate_std: float | None = None,
        terrain_level_fade: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        landed = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids].float()
        foot = _feet(env, asset_cfg)[0]
        shoulder = asset.data.body_link_pos_w.torch[:, self.shoulder_ids]
        heading = yaw_quat(asset.data.root_link_quat_w.torch).unsqueeze(1).expand(-1, foot.shape[1], -1)
        rel = quat_apply_inverse(heading, foot - shoulder)[..., :2]
        command = env.command_manager.get_command(command_name)
        # Commanded velocity of each shoulder: v + w x r, with r the shoulder's home offset.
        r = self.shoulder
        v_xy = command[:, None, :2] + command[:, 2, None, None] * torch.stack((-r[:, 1], r[:, 0]), dim=-1)
        target = self.home + v_xy * stance_time / 2.0
        error = torch.sum(torch.square(rel - target), dim=-1)
        reward = torch.sum(torch.exp(-error / std**2) * landed, dim=1)
        if terrain_level_fade is not None:
            # On hard terrain the foothold must come from the map, not a flat-ground
            # heuristic: full weight up to the first level, zero from the second.
            lo, hi = terrain_level_fade
            level = env.scene.terrain.terrain_levels.float()
            reward = reward * torch.clamp((hi - level) / max(hi - lo, 1), 0.0, 1.0)
        return reward * _command_active(env, command_name, command_threshold) * _tracking_gate(env, command_name, gate_std)


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, ratio: float = 2.0) -> torch.Tensor:
    """Number of feet (shins) pushing into a vertical face: |F_xy| > ratio * |F_z|.

    A foot sliding on the ground has |F_xy| <= mu |F_z| < F_z, so this fires only
    when a shin or foot hits a step riser or an obstacle side.
    """
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    horizontal = torch.linalg.norm(forces[..., :2], dim=-1)
    hit = (horizontal > ratio * torch.abs(forces[..., 2])) & (horizontal > CONTACT_FORCE_THRESHOLD)
    return torch.sum(hit.float(), dim=1)


class base_height_terrain_l2(ManagerTermBase):
    """(h - target)^2, with h the base height above the terrain under the four hips."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        shoulders = [f"{corner}_shoulder" for corner in LEG_CORNERS]
        self.shoulder_ids, _ = asset.find_bodies(shoulders, preserve_order=True)

    def __call__(
        self, env: ManagerBasedRLEnv, target_height: float, scan_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        hips_xy = asset.data.body_link_pos_w.torch[:, self.shoulder_ids, :2]
        ground = _ground_z(_scan_hits(env, scan_cfg), hips_xy, GROUND_SEARCH_RADIUS).mean(dim=1)
        height = asset.data.root_link_pos_w.torch[:, 2] - ground
        return torch.square(height - target_height)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def randomize_voltage_actuator(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    kp_range: tuple[float, float] = (0.85, 1.15),
    kd_range: tuple[float, float] = (0.85, 1.15),
    resistance_range: tuple[float, float] = (0.9, 1.1),
    torque_range: tuple[float, float] = (0.8, 1.1),
    current_range: tuple[float, float] = (0.85, 1.05),
    voltage_range: tuple[float, float] = (0.95, 1.0),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """Per-env, per-joint scaling of servo gains and driver constants (mjlab ranges)."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    for actuator in asset.actuators.values():
        if not isinstance(actuator, VoltageDcmotorActuator):
            continue
        shape = (len(env_ids), actuator.num_joints)

        def sample(bounds):
            return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(shape, device=env.device)

        actuator.scale_motor_model(
            env_ids,
            kp=sample(kp_range),
            kd=sample(kd_range),
            resistance=sample(resistance_range),
            torque=sample(torque_range),
            current=sample(current_range),
            voltage=sample(voltage_range),
        )


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


class BiasedJointPositionAction(JointPositionAction):
    """Joint position targets with a per-env encoder calibration bias.

    mjlab's ``encoder_bias``: the servo believes it is at q + b, so a target t
    lands the joint at t - b. Sampled once at startup; observations stay unbiased,
    exactly as in the MuJoCo task.
    """

    cfg: BiasedJointPositionActionCfg

    def __init__(self, cfg: BiasedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        lo, hi = cfg.encoder_bias_range
        self.encoder_bias = lo + (hi - lo) * torch.rand((self.num_envs, self.action_dim), device=self.device)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        self._processed_actions -= self.encoder_bias


@configclass
class BiasedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = BiasedJointPositionAction
    encoder_bias_range: tuple[float, float] = (0.0, 0.0)


class StreamedJointPositionAction(BiasedJointPositionAction):
    """Policy targets streamed to the servo at ``command_hz`` (testudog.command_stream).

    The policy acts at 1 / step_dt; the physics substeps of one policy step are
    split into command ticks, and on each tick the interpolator decides the
    MIT position target, held until the next tick. The interpolation scheme and
    the latency are configuration, so they can follow the robot implementation.
    """

    cfg: StreamedJointPositionActionCfg

    def __init__(self, cfg: StreamedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self.stream_cfg = StreamCfg(
            command_hz=cfg.command_hz,
            policy_hz=1.0 / env.step_dt,
            interpolation=cfg.interpolation,
            ramp_ticks=cfg.ramp_ticks,
            time_constant_s=cfg.time_constant_s,
            delay_ticks=tuple(cfg.delay_ticks),
            velocity_feedforward=cfg.velocity_feedforward,
        )
        ticks = self.stream_cfg.ticks_per_policy
        if env.cfg.decimation % ticks:
            raise ValueError(f"decimation {env.cfg.decimation} is not a multiple of {ticks} command ticks")
        self.substeps_per_tick = env.cfg.decimation // ticks
        self.stream = CommandStream(self.stream_cfg, self.num_envs, self.action_dim, device=self.device)
        self.stream.reset(slice(None), self._home_command(slice(None)))
        self._substep = 0

    def _home_command(self, env_ids):
        offset = self._offset if torch.is_tensor(self._offset) else torch.full_like(self.encoder_bias, self._offset)
        return (offset - self.encoder_bias)[env_ids]

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        self.stream.new_target(self._processed_actions)
        self._substep = 0

    def apply_actions(self):
        if self._substep % self.substeps_per_tick == 0:
            self.stream.tick()
        self._substep += 1
        self._asset.set_joint_position_target_index(target=self.stream.sent, joint_ids=self._joint_ids)
        if self.stream_cfg.velocity_feedforward:
            self._asset.set_joint_velocity_target_index(target=self.stream.sent_velocity, joint_ids=self._joint_ids)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.stream.reset(ids, self._home_command(ids))


@configclass
class StreamedJointPositionActionCfg(BiasedJointPositionActionCfg):
    class_type: type = StreamedJointPositionAction
    command_hz: float = 200.0
    interpolation: str = "linear"  # testudog.command_stream.INTERPOLATORS
    ramp_ticks: int | None = None
    time_constant_s: float = 0.01
    delay_ticks: tuple[int, int] = (0, 0)
    velocity_feedforward: bool = False  # MIT v* = the stream's rate (else 0)


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------


def reward_weight_ramp(
    env: ManagerBasedRLEnv, env_ids, term_name: str, start_step: int, end_step: int, final_weight: float
) -> torch.Tensor:
    """Ramp a reward term's weight linearly from 0 to ``final_weight`` between two
    env-step counts (iteration * num_steps_per_env). Lets a term that would block
    early learning switch on once the skill it refines exists."""
    progress = min(max((env.common_step_counter - start_step) / max(end_step - start_step, 1), 0.0), 1.0)
    term = env.reward_manager.get_term_cfg(term_name)
    term.weight = final_weight * progress
    env.reward_manager.set_term_cfg(term_name, term)
    return torch.tensor(term.weight)


def terrain_levels(env: ManagerBasedRLEnv, env_ids, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Game-inspired terrain curriculum (Rudin et al. 2022), run on reset.

    An env moves one difficulty row up when it walked further than half a tile
    and one row down when it covered less than half its commanded distance.
    Isaac Lab's ``terrain_levels_vel`` does the same but reads a command named
    "base_velocity"; this one takes the Testudog command name.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    command = env.command_manager.get_command(command_name)
    walked = torch.linalg.norm(
        asset.data.root_link_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
    )
    move_up = walked > terrain.cfg.terrain_generator.size[0] / 2
    move_down = walked < torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down &= ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def commands_vel(env: ManagerBasedRLEnv, env_ids, command_name: str, velocity_stages: list[dict]) -> dict:
    """Widen the joystick ranges once ``env.common_step_counter`` reaches each stage."""
    ranges = env.command_manager.get_term(command_name).cfg.ranges
    for stage in velocity_stages:
        if env.common_step_counter >= stage["step"]:
            for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
                if stage.get(axis) is not None:
                    setattr(ranges, axis, stage[axis])
    return {
        "lin_vel_x_max": torch.tensor(ranges.lin_vel_x[1]),
        "lin_vel_y_max": torch.tensor(ranges.lin_vel_y[1]),
        "ang_vel_z_max": torch.tensor(ranges.ang_vel_z[1]),
    }

