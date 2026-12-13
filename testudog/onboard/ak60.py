"""CubeMars AK60-6 MIT-mode CAN frames. Pure codec: no I/O, numpy-free.

From the CubeMars AK series manual (MIT mode section): every frame is a standard 11-bit frame
with 8 data bytes. The host addresses a motor by its driver ID; the reply carries the driver ID
in its first byte, so replies are matched by that byte, not by their arbitration ID (which differs
between firmware versions).

Command, big-endian bit fields: position 16, velocity 12, kp 12, kd 12, torque 12.
Reply: id 8, position 16, velocity 12, torque 12, temperature 8 (deg C + 40), error 8.

Ranges are the manual's AK60-6 column. The manual's own example code uses other velocity and
torque ranges (+-30, +-18): if the motor's readings come back scaled wrong, check these first.
"""

from __future__ import annotations

from dataclasses import dataclass

P_MIN, P_MAX = -12.5, 12.5  # rad, at the output
V_MIN, V_MAX = -45.0, 45.0  # rad/s
T_MIN, T_MAX = -15.0, 15.0  # N m
KP_MIN, KP_MAX = 0.0, 500.0
KD_MIN, KD_MAX = 0.0, 5.0

ENTER_MOTOR_MODE = bytes([0xFF] * 7 + [0xFC])
EXIT_MOTOR_MODE = bytes([0xFF] * 7 + [0xFD])
# Makes the current position the motor's zero. Not used by the driver: joint zeros are software
# offsets in hardware.json, so a mistake is undone by editing a file.
SET_ZERO = bytes([0xFF] * 7 + [0xFE])

TEMPERATURE_OFFSET_C = -40.0  # reply byte 6 minus 40, per the manual


@dataclass(frozen=True)
class Frame:
    can_id: int
    data: bytes


@dataclass(frozen=True)
class MotorReply:
    motor_id: int
    position: float  # rad, motor output, motor's own sign and zero
    velocity: float  # rad/s
    torque: float  # N m
    temperature: float  # deg C
    error: int  # 0 = no fault


def float_to_uint(x: float, lo: float, hi: float, bits: int) -> int:
    """Clamped and rounded to the nearest code (the manual truncates; rounding halves the error)."""
    top = (1 << bits) - 1
    x = min(max(x, lo), hi)
    return int(round((x - lo) * top / (hi - lo)))


def uint_to_float(code: int, lo: float, hi: float, bits: int) -> float:
    return code * (hi - lo) / ((1 << bits) - 1) + lo


def pack_command(position: float, velocity: float, kp: float, kd: float, torque: float) -> bytes:
    p = float_to_uint(position, P_MIN, P_MAX, 16)
    v = float_to_uint(velocity, V_MIN, V_MAX, 12)
    kp_code = float_to_uint(kp, KP_MIN, KP_MAX, 12)
    kd_code = float_to_uint(kd, KD_MIN, KD_MAX, 12)
    t = float_to_uint(torque, T_MIN, T_MAX, 12)
    return bytes([
        p >> 8, p & 0xFF,
        v >> 4, ((v & 0xF) << 4) | (kp_code >> 8),
        kp_code & 0xFF,
        kd_code >> 4, ((kd_code & 0xF) << 4) | (t >> 8),
        t & 0xFF,
    ])  # fmt: skip


def unpack_command(data: bytes) -> tuple[float, float, float, float, float]:
    """The motor's side of ``pack_command``; for the fake bus and tests."""
    p = (data[0] << 8) | data[1]
    v = (data[2] << 4) | (data[3] >> 4)
    kp = ((data[3] & 0xF) << 8) | data[4]
    kd = (data[5] << 4) | (data[6] >> 4)
    t = ((data[6] & 0xF) << 8) | data[7]
    return (
        uint_to_float(p, P_MIN, P_MAX, 16),
        uint_to_float(v, V_MIN, V_MAX, 12),
        uint_to_float(kp, KP_MIN, KP_MAX, 12),
        uint_to_float(kd, KD_MIN, KD_MAX, 12),
        uint_to_float(t, T_MIN, T_MAX, 12),
    )


def is_special(data: bytes) -> bool:
    return len(data) == 8 and data[:7] == b"\xff" * 7 and data[7] in (0xFC, 0xFD, 0xFE)


def unpack_reply(data: bytes, temperature_offset: float = TEMPERATURE_OFFSET_C) -> MotorReply | None:
    """None for anything that is not a reply (wrong length, or a command echoed on the bus)."""
    if len(data) < 6:
        return None
    p = (data[1] << 8) | data[2]
    v = (data[3] << 4) | (data[4] >> 4)
    t = ((data[4] & 0xF) << 8) | data[5]
    return MotorReply(
        motor_id=data[0],
        position=uint_to_float(p, P_MIN, P_MAX, 16),
        velocity=uint_to_float(v, V_MIN, V_MAX, 12),
        torque=uint_to_float(t, T_MIN, T_MAX, 12),
        temperature=data[6] + temperature_offset if len(data) > 6 else float("nan"),
        error=data[7] if len(data) > 7 else 0,
    )


def pack_reply(motor_id: int, position: float, velocity: float, torque: float, temperature: float,
               error: int = 0, temperature_offset: float = TEMPERATURE_OFFSET_C) -> bytes:
    """The motor's side of ``unpack_reply``; for the fake bus and tests."""
    p = float_to_uint(position, P_MIN, P_MAX, 16)
    v = float_to_uint(velocity, V_MIN, V_MAX, 12)
    t = float_to_uint(torque, T_MIN, T_MAX, 12)
    temp = min(max(int(round(temperature - temperature_offset)), 0), 255)
    return bytes([motor_id, p >> 8, p & 0xFF, v >> 4, ((v & 0xF) << 4) | (t >> 8), t & 0xFF, temp, error])
