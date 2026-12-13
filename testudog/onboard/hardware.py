"""Which motor drives which joint, and how its reading maps to the joint angle the policy uses.

    joint angle = direction * motor position + offset

``direction`` and ``offset`` come from the Phase 1 bench check (``check_phase1``), which can write
them back here. The defaults in ``hardware.json`` are placeholders: bus split front/back, driver IDs
1-12 in ``JOINT_ORDER``, every direction +1, every offset 0. ``measured`` stays false until the bench
check has passed with them.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from testudog.control_law import JOINT_ORDER

DEFAULT_HARDWARE = Path(__file__).with_name("hardware.json")
ROBOT_XML = Path(__file__).resolve().parents[1] / "robot_mjlab.xml"


@dataclass
class JointWiring:
    joint: str
    bus: str  # SocketCAN interface, e.g. can0
    motor_id: int
    direction: int = 1
    offset: float = 0.0  # rad

    def to_joint(self, motor_value: float) -> float:
        return self.direction * motor_value + self.offset

    def to_motor(self, joint_angle: float) -> float:
        return self.direction * (joint_angle - self.offset)


@dataclass
class Hardware:
    joints: list[JointWiring]  # JOINT_ORDER
    temperature_offset_c: float = -40.0  # reply byte 6 + this; firmware-dependent, see ak60.py
    measured: bool = False
    notes: str = ""
    lower: np.ndarray = field(default=None, repr=False)  # joint limits, JOINT_ORDER, from the MJCF
    upper: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        names = tuple(j.joint for j in self.joints)
        if names != JOINT_ORDER:
            raise ValueError(f"hardware joints must be JOINT_ORDER, got {names}")
        keys = [(j.bus, j.motor_id) for j in self.joints]
        if len(set(keys)) != len(keys):
            raise ValueError("two joints share a bus and motor ID")
        if any(j.direction not in (1, -1) for j in self.joints):
            raise ValueError("direction must be +1 or -1")
        if self.lower is None or self.upper is None:
            self.lower, self.upper = joint_limits()

    @property
    def buses(self) -> list[str]:
        return sorted({j.bus for j in self.joints})

    @classmethod
    def load(cls, path: str | Path = DEFAULT_HARDWARE) -> Hardware:
        raw = json.loads(Path(path).read_text())
        joints = [JointWiring(**j) for j in raw.pop("joints")]
        return cls(joints=joints, **raw)

    def save(self, path: str | Path = DEFAULT_HARDWARE) -> None:
        raw = {
            "measured": self.measured,
            "notes": self.notes,
            "temperature_offset_c": self.temperature_offset_c,
            "joints": [asdict(j) for j in self.joints],
        }
        Path(path).write_text(json.dumps(raw, indent=2) + "\n")


def joint_limits(path: Path = ROBOT_XML) -> tuple[np.ndarray, np.ndarray]:
    """Hinge ranges from the MJCF, JOINT_ORDER. Plain XML, so the robot needs no MuJoCo."""
    ranges = {}
    for joint in ET.parse(path).iter("joint"):
        if joint.get("range"):
            ranges[joint.get("name")] = [float(v) for v in joint.get("range").split()]
    lower, upper = np.array([ranges[name] for name in JOINT_ORDER]).T
    return lower, upper
