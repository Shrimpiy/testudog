"""Phase 1 of docs/onboard_program_plan.md: bench bring-up, robot on a stand, no policy.

    python -m testudog.onboard.check_phase1 sign  [--write]   # one joint at a time, by hand
    python -m testudog.onboard.check_phase1 zero  [--write]   # all legs in the zero pose
    python -m testudog.onboard.check_phase1 imu   --imu my_imu:make_source
    python -m testudog.onboard.check_phase1 latency [--seconds 20]
    python -m testudog.onboard.check_phase1 all   --imu ... --out docs/phase1_results.json

Every check keeps the motors limp (kp 0, kd 1): the person moves the legs, nothing is driven.
Run ``sign`` before ``zero``: a flipped direction changes the offset. ``--write`` puts what was
measured into hardware.json (``--hardware``); run the check again afterwards and it must pass
without ``--write``. Passes when, as the plan says, every joint's sign and zero match within
0.01 rad, the IMU axes are right, and the latency is measured.

The zero pose is legs hanging straight down with the hips vertical (control_law.py). 0.01 rad is
0.6 deg, so use a jig or a level, not the eye. A zero error near a multiple of 60 deg (one turn
of the rotor through the 6:1 gear) means the motor's power-up position is ambiguous: power it up
with the leg in the zero pose, or calibrate with the CubeMars tool, and check again.

``--imu module:function`` names a function returning an ``ImuSource`` (can_robot.py), whose
samples are already in body axes at the base origin (x forward, y left, z up). Which IMU feeds the
policy is still open, so there is no built-in one.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
import time
from typing import Callable

import numpy as np

from testudog.control_law import JOINT_ORDER
from testudog.onboard.attitude import GRAVITY
from testudog.onboard.hardware import DEFAULT_HARDWARE, Hardware
from testudog.onboard.robot_io import ImuSample, Sensors

ZERO_TOLERANCE_RAD = 0.01
SIGN_MIN_MOVE_RAD = 0.15  # ask for about 20 deg (0.35 rad); accept from 9 deg
SIGN_CROSSTALK = 0.3  # every other joint must move less than this fraction of the one asked for
ROTOR_TURN_RAD = 2 * np.pi / 6  # one rotor turn at the output of the 6:1 gear
CYCLE_TIME_LIMIT_S = 0.005  # one 200 Hz period
CYCLE_PERIOD_LIMIT_S = 0.0075  # 1.5 periods
PLAUSIBLE_TEMP_C = (5.0, 60.0)  # at power-up on a bench

# Which way the foot goes for a positive joint angle, from the leg hanging at zero. Taken from
# robot_mjlab.xml (tests/onboard/test_check_phase1.py checks these against the model): +x is
# forward, +y left. Hips: front axes point forward, back axes point backward.
POSITIVE_MOTION = {
    "frontlefthip": "swing the foot out to the robot's left (away from the body)",
    "frontleftleg": "swing the foot forward",
    "frontleftknee": "fold the shin so the foot goes forward",
    "frontrighthip": "swing the foot in toward the robot's left (under the body)",
    "frontrightleg": "swing the foot backward",
    "frontrightknee": "fold the shin so the foot goes forward",
    "backrighthip": "swing the foot out to the robot's right (away from the body)",
    "backrightleg": "swing the foot backward",
    "backrightknee": "fold the shin so the foot goes forward",
    "backlefthip": "swing the foot in toward the robot's right (under the body)",
    "backleftleg": "swing the foot forward",
    "backleftknee": "fold the shin so the foot goes forward",
}

# Static IMU poses: name, instruction, expected direction of the specific force (body axes).
IMU_POSES = (
    ("level", "Hold the body level.", np.array([0.0, 0.0, 1.0])),
    ("nose up", "Raise the nose about 30 deg and hold it there.", np.array([0.5, 0.0, 0.87])),
    ("left side up", "Raise the left side about 30 deg and hold it there.", np.array([0.0, 0.5, 0.87])),
)
# Rotations: name, instruction, body axis, expected sign of the gyro integral.
IMU_TURNS = (
    ("roll", "Starting level, raise the left side about 30 deg, during the capture.", 0, +1),
    ("pitch", "Starting level, raise the nose about 30 deg, during the capture.", 1, -1),
    ("yaw", "Starting level, turn the nose about 30 deg to the left, during the capture.", 2, +1),
)
LEVEL_TOLERANCE_DEG = 5.0
POSE_TOLERANCE_DEG = 15.0  # the person holds the pose by eye
TURN_MIN_RAD = 0.25  # about 15 deg
TURN_DOMINANCE = 0.5  # the other axes together must turn less than this fraction


# ---------------------------------------------------------------------- pure checks
def check_sign(before: np.ndarray, after: np.ndarray, joint: int) -> dict:
    delta = after - before
    moved = int(np.argmax(np.abs(delta)))
    others = np.delete(np.abs(delta), joint)
    result = {"joint": JOINT_ORDER[joint], "delta_rad": float(delta[joint]),
              "largest_other": float(others.max()), "pass": False}
    if moved != joint:
        result["why"] = f"{JOINT_ORDER[moved]} moved instead: wrong motor ID or bus in hardware.json"
    elif abs(delta[joint]) < SIGN_MIN_MOVE_RAD:
        result["why"] = f"moved only {np.degrees(abs(delta[joint])):.0f} deg"
    elif others.max() > SIGN_CROSSTALK * abs(delta[joint]):
        result["why"] = "another joint moved too: move one joint only"
    elif delta[joint] < 0:
        result["why"] = "sign is reversed"
        result["flip"] = True
    else:
        result["pass"] = True
    return result


def check_zero(joint_pos: np.ndarray) -> dict:
    errors = {}
    for name, q in zip(JOINT_ORDER, joint_pos):
        entry = {"error_rad": float(q), "pass": bool(abs(q) <= ZERO_TOLERANCE_RAD)}
        turns = round(q / ROTOR_TURN_RAD)
        if turns and abs(q - turns * ROTOR_TURN_RAD) < 0.1:
            entry["why"] = f"off by {turns} rotor turn(s): power-up position ambiguity"
        errors[name] = entry
    return {"joints": errors, "worst_rad": float(np.abs(joint_pos).max()),
            "pass": all(e["pass"] for e in errors.values())}


def zero_offsets(hardware: Hardware, motor_pos: np.ndarray) -> list[float]:
    """Offsets that make the current motor positions read as joint angle 0."""
    return [-j.direction * float(m) for j, m in zip(hardware.joints, motor_pos)]


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def check_imu_pose(samples: list[ImuSample], expected: np.ndarray, tolerance_deg: float) -> dict:
    accel = np.mean([s.accel for s in samples], axis=0)
    gyro = np.mean([s.gyro for s in samples], axis=0)
    angle = _angle_deg(accel, expected)
    result = {"accel_mean": accel.tolist(), "gyro_mean": gyro.tolist(), "angle_to_expected_deg": angle,
              "norm_g": float(np.linalg.norm(accel) / GRAVITY), "samples": len(samples)}
    result["pass"] = bool(angle <= tolerance_deg and abs(result["norm_g"] - 1.0) < 0.1)
    if not result["pass"]:
        axis = int(np.argmax(np.abs(accel)))
        result["why"] = (f"specific force is mostly along {'-+'[int(accel[axis] > 0)]}{'xyz'[axis]}; "
                         "the IMU axes or the mount rotation are wrong" if angle > 45 else "pose not held or IMU off")
    return result


def check_imu_turn(samples: list[ImuSample], axis: int, sign: int) -> dict:
    turned = np.sum([s.gyro * s.dt for s in samples], axis=0)
    others = np.linalg.norm(np.delete(turned, axis))
    result = {"turned_rad": turned.tolist(), "samples": len(samples), "pass": False}
    if abs(turned[axis]) < TURN_MIN_RAD:
        result["why"] = f"turned only {np.degrees(abs(turned[axis])):.0f} deg about {'xyz'[axis]}"
        if others > TURN_MIN_RAD:
            result["why"] += f", but {np.degrees(others):.0f} deg about the others: axes swapped?"
    elif others > TURN_DOMINANCE * abs(turned[axis]):
        result["why"] = "turned about other axes too: axes mixed, or the motion was not clean"
    elif np.sign(turned[axis]) != sign:
        result["why"] = f"gyro {'xyz'[axis]} has the wrong sign"
    else:
        result["pass"] = True
    return result


def check_temperatures(temps: np.ndarray | None) -> dict:
    if temps is None or not np.isfinite(temps).any():
        return {"pass": False, "why": "no temperature in the replies"}
    lo, hi = PLAUSIBLE_TEMP_C
    result = {"deg_c": dict(zip(JOINT_ORDER, map(float, temps))), "pass": bool(((temps >= lo) & (temps <= hi)).all())}
    if not result["pass"]:
        result["why"] = "implausible at power-up: check temperature_offset_c in hardware.json (-40 or 0)"
    return result


def check_latency(report: dict) -> dict:
    cycle, period = report["cycle_time"], report["cycle_period"]
    result = dict(report)
    ok = cycle.get("n", 0) > 0 and cycle["p99_ms"] / 1000 <= CYCLE_TIME_LIMIT_S
    ok = ok and period.get("n", 0) > 0 and period["p99_ms"] / 1000 <= CYCLE_PERIOD_LIMIT_S
    ok = ok and all(rt.get("n", 0) > 0 for rt in report["round_trip"].values())
    result["pass"] = bool(ok)
    # Worst case from a sensor reply to the motor acting on a command computed from it: the reply's
    # age at read() (up to one I/O period), the policy step, and the wait for the next I/O cycle.
    if ok:
        result["sensor_to_command_bound_ms"] = 2 * period["p99_ms"] + cycle["p99_ms"]
    return result


# ---------------------------------------------------------------------- capture
def capture(read: Callable[[], Sensors], seconds: float, sleep: Callable[[float], None] = time.sleep,
            period: float = 0.02) -> tuple[np.ndarray, list[ImuSample], Sensors]:
    """Read at 50 Hz for ``seconds``: mean joint angles, every IMU sample, the last reading."""
    positions, samples, last = [], [], None
    for _ in range(max(1, round(seconds / period))):
        last = read()
        positions.append(last.joint_pos)
        samples.extend(last.imu)
        sleep(period)
    return np.mean(positions, axis=0), samples, last


# ---------------------------------------------------------------------- interactive steps
class Bench:
    """The person at the bench: ``ask`` shows an instruction and waits for them to be ready."""

    def __init__(self, robot, hardware: Hardware, ask: Callable[[str], object] = input,
                 sleep: Callable[[float], None] = time.sleep, say: Callable[[str], None] = print):
        self.robot, self.hardware, self.ask, self.sleep, self.say = robot, hardware, ask, sleep, say

    def _capture(self, seconds: float):
        return capture(self.robot.read, seconds, self.sleep)

    def sign(self, write: bool = False) -> dict:
        self.say("Sign check: one joint at a time, from the zero pose. Motors are limp.")
        results = {}
        for i, name in enumerate(JOINT_ORDER):
            self.ask(f"\n{name}: put this leg in the zero pose (hanging straight down), then press Enter.")
            before, _, _ = self._capture(0.3)
            self.ask(f"{name}: {POSITIVE_MOTION[name]}, about 20 deg, hold it, then press Enter.")
            after, _, _ = self._capture(0.3)
            result = check_sign(before, after, i)
            results[name] = result
            self.say(f"  {'PASS' if result['pass'] else 'FAIL'} {np.degrees(result['delta_rad']):+.0f} deg"
                     + (f": {result['why']}" if not result["pass"] else ""))
        flips = [name for name, r in results.items() if r.get("flip")]
        if write and flips:
            for joint in self.hardware.joints:
                if joint.joint in flips:
                    joint.direction = -joint.direction
            self.hardware.measured = False
            self.say(f"Flipped {', '.join(flips)} in hardware.json. Run sign again, then zero.")
        return {"joints": results, "pass": all(r["pass"] for r in results.values()), "flipped": flips if write else []}

    def zero(self, write: bool = False) -> dict:
        self.ask("\nZero check: put every leg in the zero pose (hips vertical, legs hanging straight down), "
                 "use the jig, then press Enter.")
        q, _, last = self._capture(1.0)
        result = check_zero(q)
        result["temperature"] = check_temperatures(last.motor_temp)
        for name, entry in result["joints"].items():
            if not entry["pass"]:
                self.say(f"  FAIL {name}: {np.degrees(entry['error_rad']):+.2f} deg" + (f" ({entry['why']})" if "why" in entry else ""))
        self.say(f"  worst {np.degrees(result['worst_rad']):.2f} deg: {'PASS' if result['pass'] else 'FAIL'}")
        if not result["temperature"]["pass"]:
            self.say(f"  temperature: {result['temperature']['why']}")
        if write:
            motor = np.mean([self.robot.motor_position for _ in range(10)], axis=0)
            for joint, offset in zip(self.hardware.joints, zero_offsets(self.hardware, motor)):
                joint.offset = offset
            self.hardware.measured = False
            result["written_offsets"] = {j.joint: j.offset for j in self.hardware.joints}
            self.say("Wrote the offsets to hardware.json. Restart and run zero again: it must pass without --write.")
        return result

    def imu(self) -> dict:
        results = {}
        for name, text, expected in IMU_POSES:
            self.ask(f"\nIMU, {name}: {text} Press Enter, and keep still for 2 s.")
            _, samples, _ = self._capture(2.0)
            if not samples:
                return {"pass": False, "why": "no IMU samples"}
            tolerance = LEVEL_TOLERANCE_DEG if name == "level" else POSE_TOLERANCE_DEG
            results[name] = check_imu_pose(samples, expected, tolerance)
            self._report(name, results[name])
        for name, text, axis, sign in IMU_TURNS:
            self.ask(f"\nIMU, {name}: {text} Press Enter, then move within 3 s.")
            _, samples, _ = self._capture(3.0)
            results[name] = check_imu_turn(samples, axis, sign)
            self._report(name, results[name])
        if "level" in results:
            results["gyro_bias_at_rest"] = results["level"]["gyro_mean"]
        return {"checks": results, "pass": all(r["pass"] for r in results.values() if isinstance(r, dict))}

    def latency(self, seconds: float) -> dict:
        from testudog.onboard.robot_io import MotorCommand

        self.say(f"\nLatency: {seconds:.0f} s of limp commands at the policy rate.")
        for _ in range(round(seconds / 0.02)):
            sensors = self.robot.read()
            self.robot.write(MotorCommand(np.nan_to_num(sensors.joint_pos), 0.0, 1.0))
            self.sleep(0.02)
        result = check_latency(self.robot.latency_report())
        c, p = result["cycle_time"], result["cycle_period"]
        if c.get("n"):
            self.say(f"  I/O cycle p99 {c['p99_ms']:.2f} ms, period p99 {p['p99_ms']:.2f} ms: "
                     f"{'PASS' if result['pass'] else 'FAIL'}")
        return result

    def _report(self, name: str, result: dict) -> None:
        self.say(f"  {'PASS' if result['pass'] else 'FAIL'} {name}" + (f": {result['why']}" if not result["pass"] else ""))


def load_imu(spec: str):
    module, _, function = spec.partition(":")
    return getattr(importlib.import_module(module), function or "make_source")()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=["sign", "zero", "imu", "latency", "all"])
    parser.add_argument("--hardware", default=str(DEFAULT_HARDWARE))
    parser.add_argument("--imu", help="module:function returning an ImuSource")
    parser.add_argument("--write", action="store_true", help="save measured directions or offsets")
    parser.add_argument("--seconds", type=float, default=20.0, help="latency capture length")
    parser.add_argument("--out", help="write the results here as JSON")
    args = parser.parse_args()

    from testudog.onboard.can_robot import CanRobot

    hardware = Hardware.load(args.hardware)
    imu = load_imu(args.imu) if args.imu else None
    if args.check == "imu" and imu is None:
        parser.error("imu needs --imu")
    robot = CanRobot(hardware, imu=imu)
    bench = Bench(robot, hardware)
    results: dict = {"hardware": args.hardware, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        robot.enable()
        if args.check in ("sign", "all"):
            results["sign"] = bench.sign(args.write)
        if args.check == "all" and results["sign"]["flipped"]:
            print("\nDirections changed: run the checks again before zero.")
        elif args.check in ("zero", "all"):
            results["zero"] = bench.zero(args.write)
        if args.check == "imu" or (args.check == "all" and imu is not None):
            results["imu"] = bench.imu()
        if args.check in ("latency", "all"):
            results["latency"] = bench.latency(args.seconds)
    finally:
        robot.close()
    checks = [v for k, v in results.items() if isinstance(v, dict)]
    results["pass"] = bool(checks) and all(c["pass"] for c in checks)
    if args.check == "all" and imu is None:
        results["pass"] = False
        results["missing"] = "imu: no --imu given"
    if args.write:
        hardware.save(args.hardware)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, default=lambda o: dataclasses.asdict(o) if dataclasses.is_dataclass(o) else str(o))
    print("\nPHASE 1", "PASS" if results["pass"] else "FAIL")
    sys.exit(0 if results["pass"] else 1)


if __name__ == "__main__":
    main()
