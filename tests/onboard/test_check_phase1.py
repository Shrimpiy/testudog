import numpy as np
import pytest

from testudog.control_law import JOINT_ORDER
from testudog.onboard import check_phase1 as p1
from testudog.onboard.attitude import GRAVITY
from testudog.onboard.robot_io import ImuSample

from .conftest import set_joint


class ScriptedPerson:
    """Answers each prompt by doing what it says to the fake motors (or deliberately not)."""

    def __init__(self, hardware, motors, robot, wrong=None, reversed_=(), imu=None):
        self.hardware, self.motors, self.robot = hardware, motors, robot
        self.wrong = wrong or {}  # joint asked -> joint actually moved (a swapped ID)
        self.reversed = set(reversed_)  # joints whose motor is mounted the other way
        self.imu = imu

    def ask(self, text):
        name = text.split(":")[0].strip()
        if name in JOINT_ORDER:
            for other in JOINT_ORDER:
                self.motors[other].position = 0.0
            if "zero pose" not in text:
                moved = self.wrong.get(name, name)
                self.motors[moved].position = -0.35 if moved in self.reversed else 0.35
        elif self.imu is not None:
            self.imu.respond(text)

    def sleep(self, _):
        self.robot.io_cycle()


def test_sign_passes_wired_right(rig, hardware):
    robot, motors, _ = rig
    robot.enable(start_thread=False)
    person = ScriptedPerson(hardware, motors, robot)
    result = p1.Bench(robot, hardware, person.ask, person.sleep, say=lambda _: None).sign()
    assert result["pass"], result


def test_sign_finds_reversed_and_swapped_and_writes_flip(rig, hardware):
    robot, motors, _ = rig
    robot.enable(start_thread=False)
    person = ScriptedPerson(hardware, motors, robot, wrong={"backrighthip": "backlefthip"}, reversed_={"frontleftknee"})
    result = p1.Bench(robot, hardware, person.ask, person.sleep, say=lambda _: None).sign(write=True)
    joints = result["joints"]
    assert not result["pass"]
    assert joints["frontleftknee"]["why"] == "sign is reversed"
    assert "backlefthip moved instead" in joints["backrighthip"]["why"]
    assert result["flipped"] == ["frontleftknee"]
    assert next(j for j in hardware.joints if j.joint == "frontleftknee").direction == -1


def test_zero_writes_offsets_that_then_pass(rig, hardware, tmp_path):
    robot, motors, _ = rig
    rng = np.random.default_rng(0)
    for m in motors.values():
        m.position = rng.uniform(-0.3, 0.3)
    robot.enable(start_thread=False)
    say = lambda _: None
    bench = p1.Bench(robot, hardware, lambda _: None, lambda _: robot.io_cycle(), say)
    first = bench.zero(write=True)
    assert not first["pass"] and first["temperature"]["pass"]
    path = tmp_path / "hw.json"
    hardware.save(path)

    from testudog.onboard.can_robot import CanRobot
    from testudog.onboard.hardware import Hardware

    reloaded = Hardware.load(path)
    robot2 = CanRobot(reloaded, buses=robot.buses, clock=robot.clock)
    robot2.enable(start_thread=False)
    second = p1.Bench(robot2, reloaded, lambda _: None, lambda _: robot2.io_cycle(), say).zero()
    assert second["pass"], second["worst_rad"]


def test_zero_names_rotor_turn_slip():
    q = np.zeros(12)
    q[2] = p1.ROTOR_TURN_RAD + 0.004
    result = p1.check_zero(q)
    assert not result["pass"] and "rotor turn" in result["joints"][JOINT_ORDER[2]]["why"]


def test_temperature_offset_wrong_is_caught():
    assert not p1.check_temperatures(np.full(12, -15.0))["pass"]
    assert p1.check_temperatures(np.full(12, 24.0))["pass"]


class FakeImu:
    """Plays the body being held in each pose. ``mount`` maps body axes to what the IMU reports."""

    def __init__(self, mount=np.eye(3)):
        self.mount, self.samples, self.mode = mount, [], ("still", np.array([0, 0, 1.0]), np.zeros(3))

    def respond(self, text):
        up = {"level": [0, 0, 1], "nose up": [0.5, 0, 0.866], "left side up": [0, 0.5, 0.866]}
        name = text.split(":")[0].replace("IMU, ", "").strip()
        if name in up:
            self.mode = ("still", np.array(up[name], float), np.zeros(3))
        else:
            rate = {"roll": [0.4, 0, 0], "pitch": [0, -0.4, 0], "yaw": [0, 0, 0.4]}[name]
            self.mode = ("turn", np.array([0, 0, 1.0]), np.array(rate, float))

    def tick(self):
        _, up, rate = self.mode
        for _ in range(4):  # 200 Hz under a 50 Hz reader
            self.samples.append(ImuSample(self.mount @ (GRAVITY * up), self.mount @ rate, 0.005))

    def drain(self):
        samples, self.samples = self.samples, []
        return samples


def _imu_bench(rig, hardware, imu):
    robot, motors, _ = rig
    robot.imu = imu
    robot.enable(start_thread=False)
    person = ScriptedPerson(hardware, motors, robot, imu=imu)

    def sleep(_):
        imu.tick()
        robot.io_cycle()

    return p1.Bench(robot, hardware, person.ask, sleep, say=lambda _: None)


def test_imu_passes_with_right_axes(rig, hardware):
    result = _imu_bench(rig, hardware, FakeImu()).imu()
    assert result["pass"], result


def test_imu_catches_swapped_and_flipped_axes(rig, hardware):
    swap_xy = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])  # x and y swapped, z flipped: a proper rotation
    result = _imu_bench(rig, hardware, FakeImu(swap_xy)).imu()
    checks = result["checks"]
    assert not result["pass"]
    assert not checks["level"]["pass"] and "-z" in checks["level"]["why"]
    assert not checks["roll"]["pass"] and not checks["pitch"]["pass"]


def test_latency_check(rig, hardware):
    robot, motors, _ = rig
    robot.enable(start_thread=False)
    bench = p1.Bench(robot, hardware, lambda _: None, lambda _: robot.io_cycle(), say=lambda _: None)
    robot.cycle_period.extend([0.005] * 50)
    result = bench.latency(0.2)
    assert result["pass"] and result["sensor_to_command_bound_ms"] < 20


def test_positive_motion_descriptions_match_the_model():
    mujoco = pytest.importorskip("mujoco")
    from testudog.rl.control import MJLAB_SCENE_XML

    model = mujoco.MjModel.from_xml_path(str(MJLAB_SCENE_XML))
    data = mujoco.MjData(model)

    def foot(name, angle):
        data.qpos[:] = 0
        data.qpos[3] = 1
        data.qpos[model.joint(name).qposadr[0]] = angle
        mujoco.mj_kinematics(model, data)
        leg = next(l for l in ("frontleft", "frontright", "backright", "backleft") if name.startswith(l))
        return data.site(f"{leg}_foot").xpos.copy()

    words = {"forward": (0, 1), "backward": (0, -1), "robot's left": (1, 1), "robot's right": (1, -1)}
    for name, text in p1.POSITIVE_MOTION.items():
        move = foot(name, 0.1) - foot(name, 0.0)
        axis, sign = next(v for k, v in words.items() if k in text)
        assert np.sign(move[axis]) == sign and abs(move[axis]) > 0.01, (name, move)
