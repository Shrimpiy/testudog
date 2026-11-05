"""Testudog-specific observation, reward and randomization terms for mjlab.

Anything that mjlab already provides is imported from mjlab in ``env_cfg.py``;
only the pieces that depend on Testudog's body frame, its foot sites, or its
voltage actuator live here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor, TerrainHeightSensor

from testudog.rl.mjlab.actuator import VoltageDcmotorActuator

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def body_to_locomotion_frame(vector_b: torch.Tensor) -> torch.Tensor:
    """The canonical base is already +X forward, +Y left, +Z up."""
    return vector_b


def _command_active(
    env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
    """1.0 for envs whose joystick command asks the robot to move."""
    command = env.command_manager.get_command(command_name)
    assert command is not None
    magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    return (magnitude > threshold).float()


def _tracking_gate(
    env: ManagerBasedRlEnv, command_name: str, gate_std: float | None
) -> torch.Tensor:
    """How well the base follows the command, in (0, 1]; 1 when ``gate_std`` is None.

    exp(-(|v_xy - v_cmd|^2 + (w_z - w_cmd)^2) / gate_std^2). Multiplying gait
    rewards by it pays for stepping only while the robot actually moves as
    commanded, so trotting in place (e.g. stalled at a stair) earns nothing.
    Same as testudog/lab/mdp.py.
    """
    if gate_std is None:
        return torch.ones(env.num_envs, device=env.device)
    asset: Entity = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    lin = asset.data.root_link_lin_vel_b[:, :2]
    yaw = asset.data.root_link_ang_vel_b[:, 2]
    error = torch.sum(torch.square(command[:, :2] - lin), dim=1) + torch.square(
        command[:, 2] - yaw
    )
    return torch.exp(-error / gate_std**2)


def _site_height(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, height_sensor_name: str | None
) -> torch.Tensor:
    """Height of the ``asset_cfg`` sites: world z on flat ground, or the clearance
    above the terrain under each site from a ``TerrainHeightSensor`` whose frames
    are those sites."""
    if height_sensor_name is None:
        asset: Entity = env.scene[asset_cfg.name]
        return asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    sensor: TerrainHeightSensor = env.scene[height_sensor_name]
    return sensor.data.heights


def _step_rise(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    height_sensor_name: str,
    step_scan_sensor_name: str,
    lookahead: float,
    half_width: float,
    max_rise: float,
) -> torch.Tensor:
    """How far the terrain rises just ahead of each foot, (B, F), in [0, max_rise].

    The highest height-scan hit in a strip from 3 cm to ``lookahead`` in front of
    the foot (along the base heading, +-``half_width`` sideways), minus the ground
    under the foot. Adding it to a swing-height target asks for a higher lift in
    front of a step and changes nothing on flat ground.
    """
    asset: Entity = env.scene[asset_cfg.name]
    feet = asset.data.site_pos_w[:, asset_cfg.site_ids]  # [B, F, 3]
    foot_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
    ground = feet[..., 2] - foot_sensor.data.heights  # [B, F]
    scan: RayCastSensor = env.scene[step_scan_sensor_name]
    hits = scan.data.hit_pos_w  # [B, N, 3]
    valid = scan.data.distances >= 0  # [B, N]
    heading = asset.data.heading_w  # [B]
    cos_h, sin_h = torch.cos(heading)[:, None, None], torch.sin(heading)[:, None, None]
    delta = hits[:, None, :, :2] - feet[:, :, None, :2]  # [B, F, N, 2]
    ahead = cos_h * delta[..., 0] + sin_h * delta[..., 1]
    side = -sin_h * delta[..., 0] + cos_h * delta[..., 1]
    in_strip = (ahead > 0.03) & (ahead < lookahead) & (side.abs() < half_width) & valid[:, None, :]
    hit_z = hits[:, None, :, 2].expand_as(ahead)
    highest = torch.where(in_strip, hit_z, torch.full_like(hit_z, -torch.inf)).amax(dim=-1)
    rise = torch.where(torch.isfinite(highest), highest - ground, torch.zeros_like(ground))
    return torch.clamp(rise, 0.0, max_rise)


def _rise_or_zero(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    height_sensor_name: str | None,
    step_scan_sensor_name: str | None,
    step_lookahead: float,
    max_step_rise: float,
) -> torch.Tensor | float:
    if step_scan_sensor_name is None:
        return 0.0
    assert height_sensor_name is not None, "a step-aware target needs the foot height sensor"
    return _step_rise(
        env, asset_cfg, height_sensor_name, step_scan_sensor_name,
        step_lookahead, STEP_STRIP_HALF_WIDTH, max_step_rise,
    )


# Half width of the strip ahead of each foot that _step_rise searches: the foot
# sphere (3 cm) plus a scan cell (5 cm).
STEP_STRIP_HALF_WIDTH = 0.08


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def base_lin_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT):
    asset: Entity = env.scene[asset_cfg.name]
    return body_to_locomotion_frame(asset.data.root_link_lin_vel_b)


def base_ang_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT):
    asset: Entity = env.scene[asset_cfg.name]
    return body_to_locomotion_frame(asset.data.root_link_ang_vel_b)


def projected_gravity(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT):
    asset: Entity = env.scene[asset_cfg.name]
    return body_to_locomotion_frame(asset.data.projected_gravity_b)


def foot_phase_fraction(
    env: ManagerBasedRlEnv, period: float, offset: list[float]
) -> torch.Tensor:
    """Gait phase of each foot in [0, 1), from the episode clock plus a per-foot offset.

    Feet with the same offset move together; a trot pairs the diagonal legs.
    """
    global_phase = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
    offsets = torch.as_tensor(offset, device=env.device, dtype=torch.float32)
    return (global_phase + offsets.view(1, -1)) % 1.0


def gait_phase(
    env: ManagerBasedRlEnv,
    period: float,
    offset: list[float],
    command_name: str,
    command_threshold: float,
) -> torch.Tensor:
    """Actor input: sin and cos of every foot's phase, zeroed when told to stand."""
    angle = foot_phase_fraction(env, period, offset) * 2.0 * torch.pi
    out = torch.cat((torch.sin(angle), torch.cos(angle)), dim=1)
    active = _command_active(env, command_name, command_threshold).unsqueeze(1)
    return out * active


def foot_height(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    height_sensor_name: str | None = None,
):
    """Foot site heights: world z (flat ground), or above the terrain with a sensor."""
    return _site_height(env, asset_cfg, height_sensor_name)


def height_scan(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    offset: float,
    clip: float,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Actor input: base_z - terrain_z - offset per scan cell (policy_contract).

    Measured from the base origin, not the ray origin, so it matches the Isaac Lab
    task. Rays that find no ground within range (a gap) read as ``clip``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor: RayCastSensor = env.scene[sensor_name]
    base_z = asset.data.root_link_pos_w[:, 2:3]
    height = base_z - sensor.data.hit_pos_w[..., 2] - offset
    height = torch.where(sensor.data.distances < 0, torch.full_like(height, clip), height)
    return torch.clamp(height, -clip, clip)


class noisy_height_scan:
    """Student input: ``height_scan`` corrupted the way an L2 elevation map is (Stage 2).

    Errors, all scaled by ``self.strength`` in [0, 1] (the ``strength`` param at
    start, then raised by ``noise_ramp`` if the task has it):

    - per-cell Gaussian noise, ``cell_std`` (L2 range accuracy <= 2 cm);
    - a whole-map height offset that drifts slowly within +-``max_drift`` (odometry);
    - misregistration: the map is sampled shifted by up to +-``max_shift`` m and
      turned by up to +-``max_yaw_deg``, fixed per episode (pose error);
    - missing patches, up to ``max_missing`` of the cells per episode, which keep
      their last value (the elevation map's memory of cells it cannot see now);
    - outlier spikes on ``outlier_prob`` of the cells, up to +-``outlier_size`` m.

    Latency is not modelled here: the term's ``delay_*`` settings do that.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        from testudog.rl import policy_contract as contract

        self.strength = cfg.params.get("strength", 0.0)  # 1.0 for a student already trained on full noise
        self.nx, self.ny = contract.height_scan_shape()
        n, dev = env.num_envs, env.device
        xs = torch.linspace(*contract.HEIGHT_SCAN_X_RANGE_M, self.nx, device=dev)
        ys = torch.linspace(*contract.HEIGHT_SCAN_Y_RANGE_M, self.ny, device=dev)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [ny, nx], x fastest when flattened
        self.cells = torch.stack((gx, gy), dim=-1)  # [ny, nx, 2]
        self.x_range, self.y_range = contract.HEIGHT_SCAN_X_RANGE_M, contract.HEIGHT_SCAN_Y_RANGE_M
        # Per-episode draws in [-1, 1] (or [0, 1]), scaled at use time so the ramp acts at once.
        self.unit_shift = torch.zeros(n, 2, device=dev)
        self.unit_yaw = torch.zeros(n, device=dev)
        self.unit_missing = torch.zeros(n, device=dev)
        self.unit_drift = torch.zeros(n, device=dev)
        self.patches = torch.ones(n, 1, 4, 6, device=dev)
        self.last = None  # last output, the memory missing cells fall back to
        self.step = 0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        k = self.unit_yaw[ids].numel()
        dev = self.unit_yaw.device
        self.unit_shift[ids] = torch.rand(k, 2, device=dev) * 2 - 1
        self.unit_yaw[ids] = torch.rand(k, device=dev) * 2 - 1
        self.unit_missing[ids] = torch.rand(k, device=dev)
        self.unit_drift[ids] = torch.rand(k, device=dev) * 2 - 1
        if self.last is not None:
            self.last[ids] = float("nan")

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        offset: float,
        clip: float,
        cell_std: float,
        max_drift: float,
        drift_step: float,
        max_shift: float,
        max_yaw_deg: float,
        max_missing: float,
        outlier_prob: float,
        outlier_size: float,
        strength: float = 0.0,  # read once in __init__; noise_ramp changes self.strength
    ) -> torch.Tensor:
        exact = height_scan(env, sensor_name, offset, clip)
        s = self.strength
        if s <= 0.0:
            self.last = exact.clone()
            return exact
        b, dev = exact.shape[0], exact.device
        grid = exact.view(b, 1, self.ny, self.nx)

        # Misregistration: read the map at the rotated, shifted cell positions.
        yaw = torch.deg2rad(torch.tensor(max_yaw_deg, device=dev)) * self.unit_yaw * s
        cos, sin = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
        px, py = self.cells[..., 0], self.cells[..., 1]
        qx = cos * px - sin * py + (self.unit_shift[:, 0] * max_shift * s)[:, None, None]
        qy = sin * px + cos * py + (self.unit_shift[:, 1] * max_shift * s)[:, None, None]
        u = 2 * (qx - self.x_range[0]) / (self.x_range[1] - self.x_range[0]) - 1
        v = 2 * (qy - self.y_range[0]) / (self.y_range[1] - self.y_range[0]) - 1
        sampled = torch.nn.functional.grid_sample(
            grid, torch.stack((u, v), dim=-1), mode="bilinear", padding_mode="border", align_corners=True
        ).view(b, -1)

        # Height errors: slow drift, per-cell noise, occasional spikes.
        self.unit_drift = torch.clamp(
            self.unit_drift + torch.randn(b, device=dev) * drift_step / max(max_drift, 1e-6), -1.0, 1.0
        )
        noisy = sampled + (self.unit_drift * max_drift * s)[:, None]
        noisy = noisy + torch.randn_like(noisy) * cell_std * s
        spikes = torch.rand_like(noisy) < outlier_prob * s
        noisy = torch.where(spikes, noisy + (torch.rand_like(noisy) * 2 - 1) * outlier_size, noisy)

        # Missing patches (coarse 4 x 6 field, redrawn every 10 steps) keep the last value.
        if self.step % 10 == 0:
            self.patches = torch.rand(b, 1, 4, 6, device=dev)
        self.step += 1
        coarse = torch.nn.functional.interpolate(self.patches, size=(self.ny, self.nx), mode="nearest").view(b, -1)
        missing = coarse < (self.unit_missing * max_missing * s)[:, None]
        last = exact if self.last is None else torch.where(torch.isnan(self.last), exact, self.last)
        noisy = torch.where(missing, last, noisy)

        out = torch.clamp(noisy, -clip, clip)
        self.last = out.detach().clone()
        return out


def base_com(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT):
    """Privileged: the base centre of mass in the base frame (randomized at startup)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.model.body_ipos[:, asset.data.indexing.root_body_id]


def motor_strength(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT):
    """Privileged: per-env mean of the randomized kp, torque-limit and resistance scales."""
    asset: Entity = env.scene[asset_cfg.name]
    scales = []
    for actuator in asset.actuators:
        if isinstance(actuator, VoltageDcmotorActuator):
            assert actuator.stiffness is not None and actuator.default_stiffness is not None
            kp = actuator.stiffness / actuator.default_stiffness
            scales.append(
                torch.stack((kp, actuator.torque_scale, actuator.resistance_scale), dim=-1)
            )
    return torch.cat(scales, dim=1).mean(dim=1)


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------


def track_linear_velocity(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    actual = body_to_locomotion_frame(asset.data.root_link_lin_vel_b)
    xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
    z_error = torch.square(actual[:, 2])
    return torch.exp(-(xy_error + z_error) / std**2)


def track_angular_velocity(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    actual = body_to_locomotion_frame(asset.data.root_link_ang_vel_b)
    z_error = torch.square(command[:, 2] - actual[:, 2])
    xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
    return torch.exp(-(z_error + xy_error) / std**2)


def lin_vel_z_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT):
    asset: Entity = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_link_lin_vel_w[:, 2])


def ang_vel_xy_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT):
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_ang_vel_w[:, :2]), dim=1)


def feet_clearance(
    env: ManagerBasedRlEnv,
    target_height: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg = _ROBOT,
    height_sensor_name: str | None = None,
    step_scan_sensor_name: str | None = None,
    step_lookahead: float = 0.25,
    max_step_rise: float = 0.10,
) -> torch.Tensor:
    """Penalize fast-moving feet that are not at the target swing height.

    Same idea as mjlab's ``feet_clearance``. Measured from the world plane unless
    ``height_sensor_name`` names a terrain height sensor on the foot sites. With
    ``step_scan_sensor_name`` the target rises by the step ahead (``_step_rise``).
    """
    asset: Entity = env.scene[asset_cfg.name]
    foot_z = _site_height(env, asset_cfg, height_sensor_name)
    target = target_height + _rise_or_zero(
        env, asset_cfg, height_sensor_name, step_scan_sensor_name, step_lookahead, max_step_rise
    )
    foot_speed = torch.linalg.norm(
        asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1
    )
    cost = torch.sum(torch.abs(foot_z - target) * foot_speed, dim=1)
    return cost * _command_active(env, command_name, command_threshold)


class feet_swing_height:
    """Penalize swing peaks that miss the target height, evaluated at touchdown."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        num_feet = len(cfg.params["asset_cfg"].site_names)
        self.peak_heights = torch.zeros((env.num_envs, num_feet), device=env.device)
        self.peak_rises = torch.zeros_like(self.peak_heights)
        self.step_dt = env.step_dt

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        target_height: float,
        command_name: str,
        command_threshold: float,
        asset_cfg: SceneEntityCfg,
        height_sensor_name: str | None = None,
        step_scan_sensor_name: str | None = None,
        step_lookahead: float = 0.25,
        max_step_rise: float = 0.10,
    ) -> torch.Tensor:
        sensor: ContactSensor = env.scene[sensor_name]
        assert sensor.data.found is not None

        foot_z = _site_height(env, asset_cfg, height_sensor_name)
        in_air = sensor.data.found == 0
        self.peak_heights = torch.where(
            in_air, torch.maximum(self.peak_heights, foot_z), self.peak_heights
        )
        # The tallest step seen ahead during this swing raises the peak target.
        rise = _rise_or_zero(
            env, asset_cfg, height_sensor_name, step_scan_sensor_name, step_lookahead, max_step_rise
        )
        self.peak_rises = torch.where(
            in_air, torch.maximum(self.peak_rises, torch.as_tensor(rise)), self.peak_rises
        )

        landed = sensor.compute_first_contact(dt=self.step_dt).float()
        error = self.peak_heights / (target_height + self.peak_rises) - 1.0
        cost = torch.sum(torch.square(error) * landed, dim=1)
        cost = cost * _command_active(env, command_name, command_threshold)

        num_landings = torch.clamp(torch.sum(landed), min=1.0)
        env.extras["log"]["Metrics/peak_height_mean"] = (
            torch.sum(self.peak_heights * landed) / num_landings
        )
        self.peak_heights = torch.where(
            landed > 0, torch.zeros_like(self.peak_heights), self.peak_heights
        )
        self.peak_rises = torch.where(
            landed > 0, torch.zeros_like(self.peak_rises), self.peak_rises
        )
        return cost


def feet_gait(
    env: ManagerBasedRlEnv,
    period: float,
    offset: list[float],
    stance_ratio: float,
    command_name: str,
    command_threshold: float,
    sensor_name: str,
    gate_std: float | None = None,
) -> torch.Tensor:
    """Reward feet that are on the ground exactly when the trot clock says so."""
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    in_contact = sensor.data.found > 0
    should_stance = foot_phase_fraction(env, period, offset) < stance_ratio
    match = (should_stance == in_contact).float().mean(dim=1)

    # Pronking (all feet together) is never part of a trot; penalize it.
    all_sync = torch.all(in_contact, dim=1) | torch.all(~in_contact, dim=1)
    expected_sync = torch.all(should_stance, dim=1) | torch.all(~should_stance, dim=1)
    bad_sync = (all_sync & ~expected_sync).float()
    score = torch.clamp(match - 0.5 * bad_sync, min=0.0)
    return (
        score
        * _command_active(env, command_name, command_threshold)
        * _tracking_gate(env, command_name, gate_std)
    )


def feet_phase_height(
    env: ManagerBasedRlEnv,
    period: float,
    offset: list[float],
    stance_height: float,
    swing_height: float,
    stance_ratio: float,
    std: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg = _ROBOT,
    height_sensor_name: str | None = None,
    gate_std: float | None = None,
    step_scan_sensor_name: str | None = None,
    step_lookahead: float = 0.25,
    max_step_rise: float = 0.10,
) -> torch.Tensor:
    """Reward each foot for following a half-sine swing arc timed by the trot clock.

    With ``step_scan_sensor_name`` the arc is taller by the step ahead (``_step_rise``).
    """
    phase = foot_phase_fraction(env, period, offset)
    swing_progress = torch.clamp(
        (phase - stance_ratio) / (1.0 - stance_ratio), 0.0, 1.0
    )
    rise = _rise_or_zero(
        env, asset_cfg, height_sensor_name, step_scan_sensor_name, step_lookahead, max_step_rise
    )
    target = stance_height + (swing_height + rise) * torch.sin(torch.pi * swing_progress)
    target = torch.where(
        phase < stance_ratio, torch.full_like(target, stance_height), target
    )

    foot_z = _site_height(env, asset_cfg, height_sensor_name)
    error = torch.mean(torch.square(foot_z - target), dim=1)
    return (
        torch.exp(-error / std**2)
        * _command_active(env, command_name, command_threshold)
        * _tracking_gate(env, command_name, gate_std)
    )


def feet_stumble(
    env: ManagerBasedRlEnv, sensor_name: str, ratio: float = 2.0, min_force: float = 1.0
) -> torch.Tensor:
    """Number of feet pushing into a vertical face: |F_xy| > ratio * |F_z|.

    A foot sliding on the ground has |F_xy| <= mu |F_z| < F_z, so this fires only
    when a foot hits a step riser or an obstacle side. Needs a netforce sensor.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.force is not None
    force = sensor.data.force
    horizontal = torch.linalg.norm(force[..., :2], dim=-1)
    hit = (horizontal > ratio * torch.abs(force[..., 2])) & (horizontal > min_force)
    return torch.sum(hit.float(), dim=1)


def base_height_terrain_l2(
    env: ManagerBasedRlEnv,
    target_height: float,
    hip_height_sensor_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """(h - target)^2, h the base height above the mean terrain under the four hips.

    ``hip_height_sensor_name`` is a terrain height sensor whose frames are the
    shoulder bodies named in ``asset_cfg.body_names``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor: TerrainHeightSensor = env.scene[hip_height_sensor_name]
    hip_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    ground = torch.mean(hip_z - sensor.data.heights, dim=1)
    return torch.square(asset.data.root_link_pos_w[:, 2] - ground - target_height)


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------


def noise_ramp(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    group_name: str,
    term_name: str,
    ramp_steps: int,
) -> dict[str, torch.Tensor]:
    """Raise a class observation term's ``strength`` from 0 to 1 over ``ramp_steps``
    env steps, counted from the first call after training starts (as joint_range_ramp).
    Lets a student first learn to copy the teacher, then to cope with a bad map."""
    term = env.observation_manager.get_term_cfg(group_name, term_name).func
    if not hasattr(term, "ramp_origin") and env.common_step_counter > 0:
        term.ramp_origin = env.common_step_counter
    origin = getattr(term, "ramp_origin", env.common_step_counter)
    term.strength = min(max((env.common_step_counter - origin) / max(ramp_steps, 1), 0.0), 1.0)
    return {"strength": torch.tensor(term.strength)}


def joint_range_ramp(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    action_name: str,
    start_range: float,
    ramp_steps: int,
) -> dict[str, torch.Tensor]:
    """Widen how far each joint target may move from home, from ``start_range``
    (rad, every joint) to the action term's own per-joint scale, linearly over
    ``ramp_steps`` env steps (iterations * num_steps_per_env) counted from the
    first call after training starts. A resumed run moves the env step counter to
    the checkpoint's iteration after the first reset (counter 0), so the ramp is
    keyed to neither absolute step counts nor that first call.

    With ``start_range`` equal to a checkpoint's old scale, a policy converted to a
    wider scale (rescale_actions.py) first acts exactly as before, then learns to
    use the extra range as it opens. Needs a ``clip`` on the action term.
    """
    term = env.action_manager.get_term(action_name)
    final = term.scale if torch.is_tensor(term.scale) else torch.full_like(term._clip[..., 0], term.scale)
    if not hasattr(term, "range_ramp_origin") and env.common_step_counter > 0:
        term.range_ramp_origin = env.common_step_counter
    origin = getattr(term, "range_ramp_origin", env.common_step_counter)
    progress = min(max((env.common_step_counter - origin) / max(ramp_steps, 1), 0.0), 1.0)
    limit = start_range + (final - start_range) * progress
    home = term._offset
    term._clip[..., 0] = home - limit
    term._clip[..., 1] = home + limit
    return {"progress": torch.tensor(progress), "knee_or_widest_rad": limit.max()}


# ---------------------------------------------------------------------------
# Domain randomization
# ---------------------------------------------------------------------------


def randomize_voltage_actuator(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    kp_range: tuple[float, float] = (0.85, 1.15),
    kd_range: tuple[float, float] = (0.85, 1.15),
    resistance_range: tuple[float, float] = (0.9, 1.1),
    torque_range: tuple[float, float] = (0.8, 1.1),
    current_range: tuple[float, float] = (0.85, 1.05),
    voltage_range: tuple[float, float] = (0.95, 1.0),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """Per-env scaling of servo gains and motor constants, applied once at startup."""
    asset: Entity = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

    def sample(range_: tuple[float, float], width: int) -> torch.Tensor:
        lo, hi = range_
        return lo + (hi - lo) * torch.rand((len(env_ids), width), device=env.device)

    for actuator in asset.actuators:
        if not isinstance(actuator, VoltageDcmotorActuator):
            continue
        width = len(actuator.target_names)
        assert actuator.default_stiffness is not None
        assert actuator.default_damping is not None
        actuator.set_gains(
            env_ids,
            kp=actuator.default_stiffness[env_ids] * sample(kp_range, width),
            kd=actuator.default_damping[env_ids] * sample(kd_range, width),
        )
        actuator.set_motor_scales(
            env_ids,
            resistance_scale=sample(resistance_range, width),
            torque_scale=sample(torque_range, width),
            current_scale=sample(current_range, width),
            voltage_scale=sample(voltage_range, width),
        )


def action_beyond_clip(env: ManagerBasedRlEnv, action_name: str = "joint_pos", limit: float = 1.0) -> torch.Tensor:
    """Sum over joints of how far the raw policy output goes past +-``limit``.

    The environment clips it there anyway, so this costs the robot nothing in
    motion; it only stops the network from driving joints bang-bang with outputs
    of +-5 (the teacher's knees, inherited by the student)."""
    raw = env.action_manager.get_term(action_name).raw_action
    return torch.sum(torch.clamp(raw.abs() - limit, min=0.0), dim=1)


def last_action_clipped(env: ManagerBasedRlEnv, limit: float = 1.0) -> torch.Tensor:
    """``last_action`` as policies trained with rsl_rl's clip_actions saw it."""
    return torch.clamp(env.action_manager.action, -limit, limit)


class climb_progress:
    """Pay for height actually gained: metres the stance reaches above its best so far.

    The stance height is the mean over the feet of each foot's height at its last
    ground contact, so a foot only counts once it stands on the higher tread. Only
    a new episode best pays, so stepping up and down or stepping in place earns
    nothing, and the most an episode can earn is the height it climbed.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        num_feet = len(cfg.params["asset_cfg"].site_names)
        self.foot_z = torch.full((env.num_envs, num_feet), float("nan"), device=env.device)
        self.best = torch.full((env.num_envs,), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.foot_z[ids] = float("nan")
        self.best[ids] = float("nan")

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        command_name: str,
        command_threshold: float,
        asset_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        sensor: ContactSensor = env.scene[sensor_name]
        assert sensor.data.found is not None
        asset: Entity = env.scene[asset_cfg.name]
        z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
        self.foot_z = torch.where(sensor.data.found > 0, z, self.foot_z)
        height = self.foot_z.mean(dim=1)  # NaN until every foot has touched down

        self.best = torch.where(self.best.isnan(), height, self.best)  # the start pays nothing
        gain = torch.nan_to_num(torch.clamp(height - self.best, min=0.0))
        self.best = torch.where(gain > 0, height, self.best)
        return gain * _command_active(env, command_name, command_threshold)
