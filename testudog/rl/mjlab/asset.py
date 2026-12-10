"""Testudog robot description for mjlab."""

from __future__ import annotations

import mujoco

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from testudog.control_law import HOME_BASE_QPOS, HOME_JOINT_QPOS, JOINT_ORDER
from testudog.rl.control import (
    FOOT_COLLISION_GEOM_NAMES,
    FOOT_CONTACT,
    FOOT_SITE_NAMES,
    MJLAB_ROBOT_XML,
    PRIMITIVE_ROBOT_XML,
)
from testudog.rl.mjlab.actuator import VoltageDcmotorActuatorCfg

__all__ = ["FOOT_SITE_NAMES", "get_testudog_robot_cfg"]


def get_spec(*, primitive: bool = False) -> mujoco.MjSpec:
    """Load the training model.  mjlab sets the initial state itself, so the XML
    keyframe is dropped to avoid two sources of truth."""
    path = PRIMITIVE_ROBOT_XML if primitive else MJLAB_ROBOT_XML
    spec = mujoco.MjSpec.from_file(str(path))
    while spec.keys:
        spec.delete(spec.keys[0])
    return spec


def get_primitive_spec() -> mujoco.MjSpec:
    return get_spec(primitive=True)


# A PD position servo around the policy's joint targets, converted to the voltage
# that the XML <dcmotor> actuators expect.  kp/kd match visualize_home.py so the
# policy sees the same low-level behaviour in simulation and on hardware.
TESTUDOG_VOLTAGE_ACTUATOR = VoltageDcmotorActuatorCfg(
    target_names_expr=JOINT_ORDER,
    stiffness=60.0,
    damping=0.5,
    use_home_bias_ff=False,
    frictionloss=None,
    armature=None,
)

# Only the four foot spheres collide with the ground.  The values repeat what
# scripts/build_mjlab_robot.py wrote into the XML, from the same FOOT_CONTACT source.
FOOT_COLLISION = CollisionCfg(
    geom_names_expr=FOOT_COLLISION_GEOM_NAMES,
    condim=FOOT_CONTACT.condim,
    priority=FOOT_CONTACT.priority,
    friction=FOOT_CONTACT.friction,
    solimp=FOOT_CONTACT.solimp,
    solref=FOOT_CONTACT.solref,
    disable_other_geoms=True,
)

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=HOME_BASE_QPOS[:3],
    rot=HOME_BASE_QPOS[3:7],
    joint_pos=dict(zip(JOINT_ORDER, HOME_JOINT_QPOS, strict=True)),
    joint_vel={".*": 0.0},
)


def get_testudog_robot_cfg(*, primitive: bool = False) -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        spec_fn=get_primitive_spec if primitive else get_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(TESTUDOG_VOLTAGE_ACTUATOR,),
            soft_joint_pos_limit_factor=0.95,
        ),
        # The full-body model already defines its terrain-only collision masks
        # and foot parameters in XML. FOOT_COLLISION disables all other links.
        collisions=() if primitive else (FOOT_COLLISION,),
    )
