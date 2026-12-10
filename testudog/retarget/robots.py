"""The robots the dog retargeting can target: what the IK and export need to know about each.

Legs are always listed in ``keypoints.LEGS`` order (FR, FL, RR, RL), whatever order the
robot's own XML or policy uses; the names below do the mapping.

    go1        Unitree Go1 from mjlab's asset zoo (the stepping stone)
    testudog   our robot, ``robot_mjlab.xml``: left thighs mirrored, knees not, knee
               range allows both bend directions (the IK's pull to the home pose and
               its frame-to-frame warm start keep it on the home pose's branch)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from testudog.retarget.keypoints import LEGS


@dataclass(frozen=True)
class RobotSpec:
    name: str
    xml: Callable[[], str]
    trunk: str  # floating-base body
    thighs: tuple[str, ...]  # body at each leg's thigh (pitch) joint, LEGS order
    feet: tuple[str, ...]  # foot-centre sites, LEGS order
    foot_radius: float
    stand_qpos: Callable[[mujoco.MjModel], np.ndarray]
    entity_cfg: Callable[[], object]  # mjlab EntityCfg factory, for the export


def _go1_xml() -> str:
    from mjlab.asset_zoo.robots.unitree_go1.go1_constants import GO1_XML

    return str(GO1_XML)


def _go1_stand(model: mujoco.MjModel) -> np.ndarray:
    q = model.qpos0.copy()
    q[:7] = (0.0, 0.0, 0.278, 1.0, 0.0, 0.0, 0.0)  # mjlab GO1 INIT_STATE, hip roll 0
    for leg in LEGS:
        for part, angle in (("hip", 0.0), ("thigh", 0.9), ("calf", -1.8)):
            q[model.joint(f"{leg}_{part}_joint").qposadr[0]] = angle
    return q


def _go1_entity():
    from mjlab.asset_zoo.robots import get_go1_robot_cfg

    return get_go1_robot_cfg()


GO1 = RobotSpec(
    name="go1",
    xml=_go1_xml,
    trunk="trunk",
    thighs=tuple(f"{leg}_thigh" for leg in LEGS),
    feet=LEGS,
    foot_radius=0.023,
    stand_qpos=_go1_stand,
    entity_cfg=_go1_entity,
)

TESTUDOG_CORNERS = ("frontright", "frontleft", "backright", "backleft")  # LEGS order


def _testudog_xml() -> str:
    from testudog.rl.control import MJLAB_ROBOT_XML

    return str(MJLAB_ROBOT_XML)


def _testudog_stand(model: mujoco.MjModel) -> np.ndarray:
    from testudog.control_law import HOME_BASE_QPOS, HOME_JOINT_QPOS, JOINT_ORDER

    q = model.qpos0.copy()
    q[:7] = HOME_BASE_QPOS
    for name, angle in zip(JOINT_ORDER, HOME_JOINT_QPOS, strict=True):
        q[model.joint(name).qposadr[0]] = angle
    return q


def _testudog_entity():
    from testudog.rl.mjlab.asset import get_testudog_robot_cfg

    return get_testudog_robot_cfg()


TESTUDOG = RobotSpec(
    name="testudog",
    xml=_testudog_xml,
    trunk="base",
    thighs=tuple(f"{c}_thigh" for c in TESTUDOG_CORNERS),
    feet=tuple(f"{c}_foot" for c in TESTUDOG_CORNERS),
    foot_radius=0.015,  # 30 mm foot balls
    stand_qpos=_testudog_stand,
    entity_cfg=_testudog_entity,
)

ROBOTS = {spec.name: spec for spec in (GO1, TESTUDOG)}
