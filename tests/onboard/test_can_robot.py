import numpy as np
import pytest

from testudog.control_law import JOINT_ORDER
from testudog.onboard import ak60
from testudog.onboard.can_robot import COMMAND_TIMEOUT_S, LIMP_KD, CanRobot, MotorError
from testudog.onboard.controller import Controller, Mode
from testudog.onboard.fake_can import fake_buses
from testudog.onboard.robot_io import FixedFlatMap, ImuSample, MotorCommand

from .conftest import TickClock, set_joint


def test_enable_reports_missing_motor(hardware):
    buses = fake_buses(hardware)
    joint = hardware.joints[4]
    buses[joint.bus].motors[joint.motor_id].silent = True
    robot = CanRobot(hardware, buses=buses, clock=TickClock())
    with pytest.raises(MotorError, match=joint.joint):
        robot.enable(start_thread=False)
    assert not any(m.enabled for b in buses.values() for m in b.motors.values() if not m.silent)


def test_direction_and_offset_both_ways(rig, hardware):
    robot, motors, _ = rig
    hardware.joints[1].direction = -1
    hardware.joints[1].offset = 0.3
    robot = CanRobot(hardware, buses=robot.buses, clock=TickClock())
    motors[JOINT_ORDER[1]].position = 0.5
    robot.enable(start_thread=False)
    q = robot.read().joint_pos
    assert q[1] == pytest.approx(-0.5 + 0.3, abs=1e-3)

    target = np.zeros(12)
    target[1] = -0.2
    robot.write(MotorCommand(target, 60.0, 0.5))
    robot.io_cycle()
    p, v, kp, kd, t = motors[JOINT_ORDER[1]].last_command
    assert p == pytest.approx(-(-0.2 - 0.3), abs=1e-3)  # direction * (q - offset)
    assert (kp, kd) == pytest.approx((60.0, 0.5), abs=0.07)
    assert v == pytest.approx(0, abs=0.02) and t == pytest.approx(0, abs=0.004)


def test_every_motor_gets_its_own_target_on_both_buses(rig):
    robot, motors, _ = rig
    robot.enable(start_thread=False)
    target = np.linspace(-0.5, 0.5, 12)
    robot.write(MotorCommand(target, 60.0, 0.5))
    robot.io_cycle()
    for name, want in zip(JOINT_ORDER, target):
        assert motors[name].last_command[0] == pytest.approx(want, abs=1e-3)
    sensors = robot.read()
    assert np.isfinite(sensors.joint_pos).all() and sensors.age < 0.01
    assert sensors.motor_temp == pytest.approx(np.full(12, 25.0))


def test_target_clamped_to_joint_limits(rig, hardware):
    robot, motors, _ = rig
    robot.enable(start_thread=False)
    robot.write(MotorCommand(np.full(12, 5.0), 60.0, 0.5))
    robot.io_cycle()
    sent = np.array([motors[n].last_command[0] for n in JOINT_ORDER])
    assert sent == pytest.approx(hardware.upper, abs=1e-3)


def test_non_finite_command_goes_limp(rig):
    robot, motors, _ = rig
    robot.enable(start_thread=False)
    target = np.zeros(12)
    target[3] = np.nan
    robot.write(MotorCommand(target, 60.0, 0.5))
    robot.io_cycle()
    assert all(m.last_command[2] == 0.0 for m in motors.values())


def test_command_timeout_goes_limp(rig):
    robot, motors, clock = rig
    robot.enable(start_thread=False)
    robot.write(MotorCommand(np.zeros(12), 60.0, 0.5))
    robot.io_cycle()
    assert motors[JOINT_ORDER[0]].last_command[2] == pytest.approx(60, abs=0.1)
    clock.t += COMMAND_TIMEOUT_S + 0.01
    robot.io_cycle()
    assert robot.command_timed_out
    assert motors[JOINT_ORDER[0]].last_command[2] == 0.0
    assert motors[JOINT_ORDER[0]].last_command[3] == pytest.approx(LIMP_KD, abs=0.002)


def test_stale_replies_and_motor_error_fault_the_controller(rig):
    robot, motors, clock = rig
    robot.enable(start_thread=False)
    controller = Controller.__new__(Controller)  # only the fault logic, no policy bundle needed
    controller.mode, controller.fault = Mode.STAND, None
    from testudog.onboard.attitude import TiltFilter

    controller.tilt = TiltFilter()
    sensors = robot.read()
    sensors.imu = [ImuSample(np.array([0, 0, 9.81]), np.zeros(3), 0.005)]
    assert controller._check_faults(sensors, FixedFlatMap().latest()) is None

    motors[JOINT_ORDER[5]].error = 3
    robot.io_cycle()
    sensors = robot.read()
    sensors.imu = [ImuSample(np.array([0, 0, 9.81]), np.zeros(3), 0.005)]
    assert "frontrightknee reports error 3" in controller._check_faults(sensors, FixedFlatMap().latest())

    motors[JOINT_ORDER[5]].error = 0
    robot.io_cycle()
    clock.t += 0.2
    sensors = robot.read()
    sensors.imu = [ImuSample(np.array([0, 0, 9.81]), np.zeros(3), 0.005)]
    assert "ms old" in controller._check_faults(sensors, FixedFlatMap().latest())


def test_close_sends_exit_motor_mode(rig):
    robot, motors, _ = rig
    robot.enable(start_thread=False)
    robot.close()
    assert not any(m.enabled for m in motors.values())
    for bus in robot.buses.values():
        assert bus.closed and bus.sent[-1].data == ak60.EXIT_MOTOR_MODE


def test_background_thread_runs_at_rate(hardware):
    robot = CanRobot(hardware, buses=fake_buses(hardware))
    robot.enable()
    import time

    for _ in range(10):
        robot.write(MotorCommand(np.zeros(12), 0.0, 1.0))
        time.sleep(0.02)
    report = robot.latency_report()
    robot.close()
    assert report["cycle_period"]["n"] > 20
    assert report["cycle_period"]["p50_ms"] == pytest.approx(5.0, abs=1.5)
    assert all(rt["n"] > 20 for rt in report["round_trip"].values())
