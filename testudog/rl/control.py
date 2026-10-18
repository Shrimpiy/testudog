from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from testudog.control_law import HOME_JOINT_QPOS, JOINT_ORDER, command_to_voltage


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "testudog"
ROBOT_XML = MODEL_DIR / "robot.xml"
SCENE_XML = MODEL_DIR / "scene.xml"
MJLAB_ROBOT_XML = MODEL_DIR / "robot_mjlab.xml"
MJLAB_SCENE_XML = MODEL_DIR / "scene_mjlab.xml"
PRIMITIVE_ROBOT_XML = MODEL_DIR / "robot_primitive.xml"
PRIMITIVE_SCENE_XML = MODEL_DIR / "scene_primitive.xml"

# Names written into robot.xml by scripts/update_mjcf_dcmotors.py and into
# robot_mjlab.xml by scripts/build_mjlab_robot.py.  Everything else in the repo
# refers to these constants rather than to literal strings.
BASE_BODY_NAME = "base"
LEG_CORNERS = ("frontleft", "frontright", "backright", "backleft")
FOOT_SITE_NAMES = tuple(f"{corner}_foot" for corner in LEG_CORNERS)
FOOT_COLLISION_GEOM_NAMES = tuple(f"{corner}_foot_collision" for corner in LEG_CORNERS)


@dataclass(frozen=True)
class FootContactCfg:
    """Contact parameters of the primitive foot spheres in robot_mjlab.xml.

    These are the only geoms that touch the ground during training, so they are
    also what mjlab's ``CollisionCfg`` applies.  Keeping the values here means the
    XML and the mjlab entity config cannot drift apart.
    """

    condim: int = 3
    priority: int = 1
    friction: tuple[float, ...] = (0.8,)
    solimp: tuple[float, ...] = (0.9, 0.95, 0.023)
    solref: tuple[float, ...] = (0.01, 1.0)


FOOT_CONTACT = FootContactCfg()


@dataclass(frozen=True)
class PolicyControlCfg:
    """Policy action contract for sim and deployment.

    The policy does not learn motor voltage directly. It learns joint-position
    offsets around the standing pose; this layer converts those targets to the
    same voltage command path used by ``visualize_home.py``.
    """

    kp: float = 60.0
    kd: float = 0.5
    action_scale: float = 0.25
    max_voltage: float = 24.0
    use_bias_ff: bool = False
    low_pass_alpha: float = 0.25


def default_joint_pos() -> np.ndarray:
    return np.asarray(HOME_JOINT_QPOS, dtype=np.float64)


def clip_policy_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (len(JOINT_ORDER),):
        expected_shape = (len(JOINT_ORDER),)
        raise ValueError(f"Expected action shape {expected_shape}, got {action.shape}")
    return np.clip(action, -1.0, 1.0)


def action_to_joint_targets(
    action: np.ndarray,
    cfg: PolicyControlCfg = PolicyControlCfg(),
) -> np.ndarray:
    return default_joint_pos() + clip_policy_action(action) * cfg.action_scale


def joint_targets_to_voltage(
    q: np.ndarray,
    qdot: np.ndarray,
    targets: np.ndarray,
    bias_force: np.ndarray | None = None,
    cfg: PolicyControlCfg = PolicyControlCfg(),
) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    qdot = np.asarray(qdot, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if bias_force is None:
        bias_force = np.zeros_like(targets)

    voltages = np.zeros(len(JOINT_ORDER), dtype=np.float64)
    for i, joint_name in enumerate(JOINT_ORDER):
        tau_ff = float(bias_force[i]) if cfg.use_bias_ff else 0.0
        voltages[i] = command_to_voltage(
            joint_name=joint_name,
            q=float(q[i]),
            qd=float(targets[i]),
            qdot=float(qdot[i]),
            qdotd=0.0,
            kp=cfg.kp,
            kd=cfg.kd,
            tau_ff=tau_ff,
        )
    return np.clip(voltages, -cfg.max_voltage, cfg.max_voltage)


def action_to_voltage(
    action: np.ndarray,
    q: np.ndarray,
    qdot: np.ndarray,
    bias_force: np.ndarray | None = None,
    cfg: PolicyControlCfg = PolicyControlCfg(),
) -> tuple[np.ndarray, np.ndarray]:
    targets = action_to_joint_targets(action, cfg)
    voltages = joint_targets_to_voltage(q, qdot, targets, bias_force, cfg)
    return targets, voltages
