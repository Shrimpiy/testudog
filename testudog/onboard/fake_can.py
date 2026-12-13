"""AK60-6 motors on a pretend CAN bus, for tests and for trying the bench tools without a robot.

Each fake motor answers exactly as the manual says a real one does: a reply to every command and
to enter/exit motor mode, nothing while out of motor mode except to enter. Its position does not
follow the command; tests set ``position`` to play the person moving a leg by hand.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from testudog.onboard import ak60


@dataclass
class FakeMotor:
    motor_id: int
    position: float = 0.0  # motor frame
    velocity: float = 0.0
    torque: float = 0.0
    temperature: float = 25.0
    error: int = 0
    enabled: bool = False
    last_command: tuple[float, float, float, float, float] | None = None
    commands: int = 0
    silent: bool = False  # a motor that is unplugged or has the wrong ID


@dataclass
class FakeBus:
    motors: dict[int, FakeMotor] = field(default_factory=dict)
    temperature_offset: float = ak60.TEMPERATURE_OFFSET_C
    _rx: deque = field(default_factory=deque)
    closed: bool = False
    sent: list[ak60.Frame] = field(default_factory=list)

    def send(self, frame: ak60.Frame) -> None:
        self.sent.append(frame)
        motor = self.motors.get(frame.can_id)
        if motor is None or motor.silent:
            return
        if frame.data == ak60.ENTER_MOTOR_MODE:
            motor.enabled = True
        elif frame.data == ak60.EXIT_MOTOR_MODE:
            motor.enabled = False
        elif frame.data == ak60.SET_ZERO:
            motor.position = 0.0
        elif motor.enabled:
            motor.last_command = ak60.unpack_command(frame.data)
            motor.commands += 1
        else:
            return
        self._rx.append(ak60.Frame(0, ak60.pack_reply(motor.motor_id, motor.position, motor.velocity, motor.torque,
                                                     motor.temperature, motor.error, self.temperature_offset)))

    def recv(self, timeout: float) -> ak60.Frame | None:
        return self._rx.popleft() if self._rx else None

    def close(self) -> None:
        self.closed = True


def fake_buses(hardware) -> dict[str, FakeBus]:
    """One fake bus per interface in ``hardware``, with a motor at every configured ID."""
    buses = {name: FakeBus() for name in hardware.buses}
    for joint in hardware.joints:
        buses[joint.bus].motors[joint.motor_id] = FakeMotor(joint.motor_id)
    return buses
