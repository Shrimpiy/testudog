import numpy as np
import pytest

from testudog.onboard.can_robot import CanRobot
from testudog.onboard.fake_can import fake_buses
from testudog.onboard.hardware import Hardware


class TickClock:
    """Advances a little on every call, so polling loops end without real waiting."""

    def __init__(self, step: float = 1e-4):
        self.t, self.step = 0.0, step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


@pytest.fixture
def hardware():
    return Hardware.load()


@pytest.fixture
def rig(hardware):
    """A robot on fake buses, I/O run by hand. Returns (robot, motors by joint name, clock)."""
    buses = fake_buses(hardware)
    clock = TickClock()
    robot = CanRobot(hardware, buses=buses, clock=clock)
    motors = {j.joint: buses[j.bus].motors[j.motor_id] for j in hardware.joints}
    return robot, motors, clock


def set_joint(hardware, motors, name, angle):
    """Put a joint at ``angle`` (joint frame), as a hand on the leg would."""
    joint = next(j for j in hardware.joints if j.joint == name)
    motors[name].position = joint.to_motor(angle)


def zeros():
    return np.zeros(12)
