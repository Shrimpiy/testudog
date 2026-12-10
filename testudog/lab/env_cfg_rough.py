"""Rough-terrain joystick walking for Testudog: the Stage 1 privileged teacher.

Builds on GaitLift v2 (env_cfg.py): same robot, action contract, 200 Hz command
stream, gait shaping and command curriculum. What changes:

- the ground is Isaac Lab's terrain generator, 10 difficulty rows x 20 columns,
  with a game-inspired curriculum that moves each env up or down a row on reset;
- a ray-cast height scan (29 x 17 at 5 cm, ``rl.policy_contract``) is a second
  actor input group. On the robot it comes from the Unitree L2 elevation map;
  here it is exact, because the teacher is privileged;
- a third actor group carries simulation-only state (contacts, foot clearance,
  COM, motor scales). The deployed student never sees it;
- every foot-height reward measures height above the terrain under the foot,
  not world z (they were written for flat ground);
- new terms: stumble and thigh-contact penalties, base height above the terrain,
  and base contact (which includes the L2, folded into the base link) ends the
  episode. The Raibert placement reward fades out on the harder rows.
"""

from __future__ import annotations

import math

import torch

import isaaclab.envs.mdp as lab_mdp
import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass

from testudog.control_law import HOME_BASE_QPOS
from testudog.lab import mdp
from testudog.lab.env_cfg import (
    COMMAND,
    NUM_ENVS,
    CriticObsCfg,
    PolicyObsCfg,
    TestudogFlatGaitLiftV2EnvCfg,
    TestudogSceneCfg,
    feet_contact,
    robot_base,
    robot_feet,
)
from testudog.rl import policy_contract as contract
from testudog.rl.control import BASE_BODY_NAME

TILE_SIZE_M = 5.0
TERRAIN_ROWS = 10  # difficulty levels
TERRAIN_COLS = 20
MAX_INIT_TERRAIN_LEVEL = 2
# Flat square at every tile centre. Resets put the base within +-0.5 m of it
# (EventsCfg.reset_base), and the 0.66 m body must start on the platform.
PLATFORM_WIDTH_M = 2.0

# Raibert placement: full weight up to this row, none from the next value on.
RAIBERT_FADE_LEVELS = (3, 5)

# Sized for Testudog: 0.35 m base height, 8 cm of foot lift, 3 cm foot radius.
# Ranges go from row 0 (easy) to row 9 (hard), except random rough, whose
# noise Isaac Lab does not scale with difficulty.
TESTUDOG_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(TILE_SIZE_M, TILE_SIZE_M),
    border_width=20.0,
    num_rows=TERRAIN_ROWS,
    num_cols=TERRAIN_COLS,
    horizontal_scale=0.05,  # heightfield cell, = height scan resolution
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.10),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.0, 0.04), noise_step=0.01, border_width=0.25
        ),
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, math.tan(math.radians(25.0))), platform_width=PLATFORM_WIDTH_M,
            border_width=0.25,
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, math.tan(math.radians(25.0))), platform_width=PLATFORM_WIDTH_M,
            border_width=0.25,
        ),
        "stairs_down": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.03, 0.14), step_width=0.28, platform_width=PLATFORM_WIDTH_M,
            border_width=1.0, holes=False,
        ),
        "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.03, 0.14), step_width=0.28, platform_width=PLATFORM_WIDTH_M,
            border_width=1.0, holes=False,
        ),
        "obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.15, obstacle_height_mode="choice", obstacle_width_range=(0.2, 0.6),
            obstacle_height_range=(0.02, 0.10), num_obstacles=40, platform_width=PLATFORM_WIDTH_M,
            border_width=0.25,
        ),
        "gaps": terrain_gen.MeshGapTerrainCfg(
            proportion=0.10, gap_width_range=(0.02, 0.12), platform_width=PLATFORM_WIDTH_M,
        ),
    },
)

_SCAN_X, _SCAN_Y = contract.HEIGHT_SCAN_X_RANGE_M, contract.HEIGHT_SCAN_Y_RANGE_M
# Isaac Lab's GridPattern is arange(-size/2, size/2, resolution): in float32 a
# 1.4 m extent gives 28 cells, not 29. A 0.1 mm pad keeps the last cell in.
_SCAN_PAD_M = 1.0e-4
_SCAN_SIZE = [_SCAN_X[1] - _SCAN_X[0] + _SCAN_PAD_M, _SCAN_Y[1] - _SCAN_Y[0] + _SCAN_PAD_M]


def height_scanner() -> SceneEntityCfg:
    return SceneEntityCfg("height_scanner")


def body_contact(names: list[str]) -> SceneEntityCfg:
    return SceneEntityCfg("body_contact", body_names=names)


# -- Scene ----------------------------------------------------------------------
@configclass
class TestudogRoughSceneCfg(TestudogSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TESTUDOG_ROUGH_TERRAINS_CFG,
        max_init_terrain_level=MAX_INIT_TERRAIN_LEVEL,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    # One vertical ray per height-scan cell, cast from 20 m above the base and
    # turned with its yaw only. The grid centre sits at the middle of the x range.
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + BASE_BODY_NAME,
        offset=RayCasterCfg.OffsetCfg(pos=(0.5 * (_SCAN_X[0] + _SCAN_X[1]), 0.5 * (_SCAN_Y[0] + _SCAN_Y[1]), 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(
            resolution=contract.HEIGHT_SCAN_RESOLUTION_M,
            size=_SCAN_SIZE,
            ordering="xy",  # x runs fastest in the flattened observation
        ),
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )
    # Every link, for the thigh-contact penalty and the base-contact termination.
    body_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3)


# -- Observations ---------------------------------------------------------------
_SCAN_PARAMS = {"scan_cfg": height_scanner(), "offset": contract.HEIGHT_SCAN_OFFSET_M}
_SCAN_CLIP = (-contract.HEIGHT_SCAN_CLIP_M, contract.HEIGHT_SCAN_CLIP_M)


@configclass
class HeightScanObsCfg(ObsGroup):
    """Exact for the teacher; the Stage 2 student replaces it with a noisy map."""

    height_scan = ObsTerm(func=mdp.height_scan, params=_SCAN_PARAMS, clip=_SCAN_CLIP)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class PrivilegedObsCfg(ObsGroup):
    """Simulation-only state the teacher may use and the student must infer (26)."""

    foot_contact = ObsTerm(func=mdp.foot_contact, params={"sensor_cfg": feet_contact()})
    foot_contact_forces = ObsTerm(func=mdp.foot_contact_forces, params={"sensor_cfg": feet_contact()})
    foot_clearance = ObsTerm(func=mdp.foot_height, params={"asset_cfg": robot_feet(), "scan_cfg": height_scanner()})
    base_com = ObsTerm(func=mdp.base_com, params={"asset_cfg": robot_base()})
    motor_strength = ObsTerm(func=mdp.motor_strength)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class RoughObservationsCfg:
    # The policy group stays the 56-dim contract, first in the actor input.
    policy: PolicyObsCfg = PolicyObsCfg()
    height_scan: HeightScanObsCfg = HeightScanObsCfg()
    privileged: PrivilegedObsCfg = PrivilegedObsCfg()
    critic: CriticObsCfg = CriticObsCfg()


# -- Environment ------------------------------------------------------------------
@configclass
class TestudogRoughTeacherEnvCfg(TestudogFlatGaitLiftV2EnvCfg):
    scene: TestudogRoughSceneCfg = TestudogRoughSceneCfg(num_envs=NUM_ENVS, env_spacing=2.0)
    observations: RoughObservationsCfg = RoughObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.body_contact.update_period = self.sim.dt
        _check_scan_size()

        # Foot heights above the terrain, not world z.
        scan = height_scanner()
        self.observations.critic.foot_height.params["scan_cfg"] = scan
        for term in (
            self.rewards.foot_clearance,
            self.rewards.foot_swing_height,
            self.rewards.gait_swing_arc,
            self.rewards.foot_scuff,
        ):
            term.params["scan_cfg"] = scan
        self.rewards.raibert_placement.params["terrain_level_fade"] = RAIBERT_FADE_LEVELS

        self.rewards.stumble = RewTerm(func=mdp.feet_stumble, weight=-1.0, params={"sensor_cfg": feet_contact()})
        self.rewards.thigh_contact = RewTerm(
            func=lab_mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": body_contact([".*_thigh", ".*_shoulder"]), "threshold": 1.0},
        )
        self.rewards.base_height = RewTerm(
            func=mdp.base_height_terrain_l2,
            weight=-20.0,
            params={"target_height": HOME_BASE_QPOS[2], "scan_cfg": scan, "asset_cfg": SceneEntityCfg("robot")},
        )
        # The L2 housing is the lowest point of the torso and is part of the base link.
        self.terminations.base_contact = DoneTerm(
            func=lab_mdp.illegal_contact,
            params={"sensor_cfg": body_contact([BASE_BODY_NAME]), "threshold": 1.0},
        )
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels, params={"command_name": COMMAND})

    def play_mode(self):
        """Play: 16 robots spread over every row, no terrain curriculum."""
        super().play_mode()
        generator = self.scene.terrain.terrain_generator
        generator.num_rows = 5
        generator.num_cols = 5
        generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None


def _check_scan_size() -> None:
    """The ray grid must have exactly the cells policy_contract declares; computed
    the way Isaac Lab's GridPattern does."""
    res = contract.HEIGHT_SCAN_RESOLUTION_M
    nx, ny = (torch.arange(-size / 2, size / 2 + 1.0e-9, res, dtype=torch.float32).numel() for size in _SCAN_SIZE)
    if (nx, ny) != contract.height_scan_shape():
        raise ValueError(f"height scan grid is {nx} x {ny}, policy_contract says {contract.height_scan_shape()}")
