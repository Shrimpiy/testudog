import numpy as np
import pytest

from testudog.onboard import ak60


@pytest.mark.parametrize("cmd", [(0, 0, 0, 0, 0), (1.234, -3.2, 60, 0.5, 0), (-12.5, 45, 500, 5, -15), (12.5, -45, 0, 0, 15)])
def test_command_round_trip(cmd):
    data = ak60.pack_command(*cmd)
    assert len(data) == 8 and not ak60.is_special(data)
    steps = (25 / 65535, 90 / 4095, 500 / 4095, 5 / 4095, 30 / 4095)
    for got, want, step in zip(ak60.unpack_command(data), cmd, steps):
        assert abs(got - want) <= step / 2 + 1e-12


def test_command_clamps_out_of_range():
    p, v, kp, kd, t = ak60.unpack_command(ak60.pack_command(100, -100, 1000, -1, 99))
    assert (p, v, kp, kd, t) == pytest.approx((12.5, -45, 500, 0, 15))


def test_manual_bit_layout():
    # Position 16 bits in bytes 0-1; velocity high 8 in byte 2, low 4 in the top of byte 3; kp low 8 in byte 4.
    data = ak60.pack_command(12.5, 45, 0, 5, -15)
    assert data[0:2] == b"\xff\xff" and data[2] == 0xFF and data[3] == 0xF0 and data[4] == 0
    assert data[5] == 0xFF and data[6] == 0xF0 and data[7] == 0


def test_reply_round_trip_and_temperature():
    data = ak60.pack_reply(7, -1.5, 2.0, -3.0, 31.0, error=0)
    reply = ak60.unpack_reply(data)
    assert reply.motor_id == 7 and data[6] == 71
    assert reply.position == pytest.approx(-1.5, abs=25 / 65535)
    assert reply.velocity == pytest.approx(2.0, abs=90 / 4095)
    assert reply.torque == pytest.approx(-3.0, abs=30 / 4095)
    assert reply.temperature == 31.0 and reply.error == 0
    assert ak60.unpack_reply(data, temperature_offset=0.0).temperature == 71.0


def test_special_frames():
    for frame in (ak60.ENTER_MOTOR_MODE, ak60.EXIT_MOTOR_MODE, ak60.SET_ZERO):
        assert ak60.is_special(frame)
    assert ak60.unpack_reply(b"\x01\x02") is None
