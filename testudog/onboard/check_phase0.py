"""Phase 0 of docs/onboard_program_plan.md: does the program match training, before any hardware?

    python -m testudog.onboard.check_phase0

1. Replays the recorded simulator trace through the program: every input block and the action
   must match to 1e-5.
2. Injects each fault: the robot must go limp and stay limp.
3. Runs the whole program, stand up to lying down, on plain MuJoCo with a fixed flat map.
4. Stops straight from a trot at points across a stride.
5. Holds a zero command on the stand frame, then starts and stops walking from it.

Exits non-zero if anything fails. Takes a few minutes on a laptop.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

import numpy as np

from testudog.onboard import contract
from testudog.onboard.attitude import quat_inv, quat_mul, up_in_body, yaw_quat
from testudog.onboard.controller import TWIST_RATE, Controller, Mode, Request
from testudog.onboard.observation import ObservationBuilder
from testudog.onboard.policy import DEFAULT_TRACE, PolicyBundle
from testudog.onboard.robot_io import FixedFlatMap, ImuSample, MapFrame, Sensors
from testudog.onboard.sim_robot import SimRobot

TOLERANCE = 1e-5
BLOCKS = {
    "clip joint angles": contract.CLIP_Q,
    "clip joint velocities": contract.CLIP_QD,
    "roll/pitch error": contract.ANCHOR,
    "angular velocity": contract.ANG_VEL,
    "joint angles": contract.JOINT_POS,
    "joint velocities": contract.JOINT_VEL,
    "last action": contract.LAST_ACTION,
    "twist": contract.TWIST,
    "height map": contract.SCAN,
}


def check_trace(bundle: PolicyBundle, path) -> bool:
    trace = np.load(path)
    errors = dict.fromkeys(BLOCKS, 0.0)
    action_error = 0.0
    wraps = 0
    for robot in range(trace["obs"].shape[0]):
        builder = ObservationBuilder(bundle)
        builder.reset(int(trace["frame"][robot, 0]), trace["first_last_action"][robot])
        for t in range(trace["obs"].shape[1]):
            quat = trace["quat"][robot, t].astype(np.float64)
            tilt_only = quat_mul(quat_inv(yaw_quat(quat)), quat)  # all an IMU can give
            obs = builder.build(
                tilt_only,
                trace["gyro"][robot, t],
                trace["joint_pos"][robot, t],
                trace["joint_vel"][robot, t],
                trace["twist"][robot, t],
                contract.scan_from_heights(trace["base_z"][robot, t], trace["terrain_z"][robot, t]),
            )
            for name, block in BLOCKS.items():
                errors[name] = max(errors[name], float(np.abs(obs[block] - trace["obs"][robot, t, block]).max()))
            action = bundle.act(obs)
            action_error = max(action_error, float(np.abs(action - trace["action"][robot, t]).max()))
            frame = builder.frame
            builder.advance(action)
            wraps += builder.frame < frame
    print(f"\n1. Trace replay: {trace['obs'].shape[0]} robots x {trace['obs'].shape[1]} steps, {wraps} clip wraps")
    for name, error in {**errors, "ACTION": action_error}.items():
        print(f"   {name:24s} {error:.2e}  {'ok' if error <= TOLERANCE else 'FAIL'}")
    return wraps > 0 and max(*errors.values(), action_error) <= TOLERANCE


def check_faults(bundle: PolicyBundle) -> bool:
    level = ImuSample(np.array([0.0, 0.0, 9.81]), np.zeros(3), 0.004)
    tipped = ImuSample(np.array([9.81, 0.0, 0.0]), np.zeros(3), 0.004)
    good = Sensors(contract.HOME.copy(), np.zeros(12), [level])
    flat = FixedFlatMap().latest()
    nan_q = contract.HOME.copy()
    nan_q[3] = np.nan
    cases = {
        "non-finite encoder": (dataclasses.replace(good, joint_pos=nan_q), flat),
        "IMU stops": (dataclasses.replace(good, imu=[]), flat),
        "motor replies stop": (dataclasses.replace(good, age=0.2), flat),
        "motor too hot": (dataclasses.replace(good, motor_temp=np.full(12, 95.0)), flat),
        "height map stale": (good, MapFrame(flat.scan, 0.8)),
        "height map non-finite": (good, MapFrame(np.full(493, np.nan), 0.0)),
    }
    print("\n2. Faults, injected while walking")
    passed = True

    def walking() -> Controller:
        controller = Controller(bundle)
        controller.request(Request.STAND)
        while controller.mode is not Mode.STAND:
            controller.step(good, flat)
        controller.request(Request.WALK)
        controller.step(good, flat)
        assert controller.mode is Mode.WALK
        return controller

    def report(name: str, controller: Controller, command) -> None:
        nonlocal passed
        controller.request(Request.STAND)  # must be refused until the fault is cleared
        limp = controller.step(good, flat)
        ok = command.kp == 0 and np.isfinite(command.position).all() and limp.kp == 0 and controller.fault is not None
        passed &= ok
        print(f"   {name:24s} {'ok' if ok else 'FAIL'}  ({controller.fault})")

    for name, (sensors, frame) in cases.items():
        controller = walking()
        report(name, controller, controller.step(sensors, frame))
    controller = walking()
    command = None
    for _ in range(2000):  # tilt comes through the filter, so give it time to move
        command = controller.step(dataclasses.replace(good, imu=[tipped]), flat)
        if controller.fault:
            break
    report("tipped over", controller, command)
    return passed


def run_scenario(bundle: PolicyBundle, latency_ms: float, noise: bool) -> dict:
    robot = SimRobot(latency_ms / 1000, noise)
    controller = Controller(bundle)
    world = FixedFlatMap()
    # Seconds from walk start: (vx, vy, yaw rate).
    plan = [(0.0, (0.4, 0.0, 0.0)), (12.0, (0.8, 0.0, 0.0)), (18.0, (0.4, 0.0, 0.5)), (24.0, (0.0, 0.0, 0.0))]
    walk_seconds = 27.0
    log = {"modes": [], "tilt_error": [], "compute": []}
    walk_start = stop_time = None
    straight = None
    speed = None
    max_tilt = 0.0
    t = 0.0

    def tick() -> None:
        nonlocal t, max_tilt
        sensors = robot.read()
        started = time.perf_counter()
        command = controller.step(sensors, world.latest())
        log["compute"].append(time.perf_counter() - started)
        robot.write(command)
        robot.advance(contract.POLICY_DT)
        t += contract.POLICY_DT
        if not log["modes"] or log["modes"][-1][1] != controller.mode.name:
            log["modes"].append((round(t, 2), controller.mode.name))
        truth = robot.up_in_body
        max_tilt = max(max_tilt, float(np.degrees(np.arccos(np.clip(truth[2], -1, 1)))))
        if controller.tilt.quat is not None and controller.mode is Mode.WALK:
            estimate = up_in_body(controller.tilt.quat)
            log["tilt_error"].append(float(np.degrees(np.arccos(np.clip(truth @ estimate, -1, 1)))))

    def wait(seconds: float) -> None:
        for _ in range(round(seconds * contract.POLICY_HZ)):
            tick()

    # Only the feet collide in this model, so a limp robot would sink through the floor.
    controller.request(Request.STAND)
    wait(3.5)
    stand_height = float(robot.base_position[2])
    controller.request(Request.WALK)
    walk_start = t
    robot.torque_sq[:] = 0
    robot.torque_samples = 0
    for begin, end, twist in zip(
        [p[0] for p in plan], [*[p[0] for p in plan[1:]], walk_seconds], [p[1] for p in plan], strict=True
    ):
        controller.set_twist(*twist)
        if begin == 0.0:
            wait(2.0)  # leave out the start-up transient
            start_xy, start_t = robot.base_position[:2], t
            wait(end - begin - 2.0)
            straight = float(np.linalg.norm(robot.base_position[:2] - start_xy))
            speed = straight / (t - start_t)
        else:
            wait(end - begin)
        if controller.mode is not Mode.WALK:
            break
    walked_ok = controller.mode is Mode.WALK
    rms = np.sqrt(robot.torque_sq / max(robot.torque_samples, 1))
    controller.request(Request.STOP)
    stop_time = t
    wait(3.0)
    stood_ok = controller.mode is Mode.STAND and robot.base_position[2] > 0.25
    tilt_after_stop = float(np.degrees(np.arccos(np.clip(robot.up_in_body[2], -1, 1))))
    controller.request(Request.LIE_DOWN)
    wait(3.0)
    return {
        "walked": bool(walked_ok),
        "stopped_upright": bool(stood_ok),
        "ended_limp": controller.mode is Mode.DAMP,
        "fault": controller.fault,
        "stand_height_m": round(stand_height, 3),
        "speed_at_0.4": round(speed or 0.0, 2),
        "max_tilt_deg": round(max_tilt, 1),
        "tilt_after_stop_deg": round(tilt_after_stop, 1),
        "filter_error_deg_rms": round(float(np.sqrt(np.mean(np.square(log["tilt_error"])))), 2),
        "filter_error_deg_max": round(float(np.max(log["tilt_error"])), 2),
        "torque_rms_hip_leg_knee": [round(float(rms[i::3].mean()), 2) for i in range(3)],
        "compute_ms_p99": round(float(np.percentile(log["compute"], 99) * 1000), 3),
        "modes": log["modes"],
        "walk_start_s": walk_start,
        "stop_s": stop_time,
    }


def check_walk(bundle: PolicyBundle, out: str | None) -> bool:
    print("\n3. Whole program on plain MuJoCo, fixed flat map")
    passed = True
    results = {}
    for name, latency, noise in (
        ("clean", 0.0, False),
        ("sensor noise", 0.0, True),
        ("8 ms latency", 8.0, False),
        ("16 ms latency + noise", 16.0, True),
    ):
        result = results[name] = run_scenario(bundle, latency, noise)
        ok = result["walked"] and result["stopped_upright"] and result["ended_limp"] and 0.25 <= result["speed_at_0.4"]
        passed &= ok
        print(f"   {name:24s} {'ok' if ok else 'FAIL'}  {json.dumps({k: v for k, v in result.items() if k != 'modes'})}")
    if out:
        with open(out, "w") as f:
            json.dump(results, f, indent=1)
    return passed


def check_stops(bundle: PolicyBundle, speed: float, count: int = 20) -> bool:
    """Stop straight from a trot, at ``count`` different points of the gait."""
    upright = 0
    for i in range(count):
        robot, controller, world = SimRobot(), Controller(bundle), FixedFlatMap()

        def run(seconds: float) -> None:
            for _ in range(round(seconds * contract.POLICY_HZ)):
                robot.write(controller.step(robot.read(), world.latest()))
                robot.advance(contract.POLICY_DT)

        controller.request(Request.STAND)
        run(3.5)
        controller.set_twist(speed, 0.0, 0.0)
        controller.request(Request.WALK)
        run(4.0 + i * 0.037)  # 0.74 s spread, about a stride
        controller.request(Request.STOP)
        run(4.0)
        upright += controller.mode is Mode.STAND and controller.fault is None and robot.up_in_body[2] > 0.98
    print(f"   stop from {speed} m/s          {'ok' if upright == count else 'FAIL'}  {upright}/{count} upright")
    return upright == count


def check_stand(bundle: PolicyBundle) -> bool:
    """Zero command while the policy runs: stay put, and go in and out of walking cleanly."""
    if bundle.stand_frame is None:
        print("   this policy has no stand frame")
        return True
    robot, controller, world = SimRobot(), Controller(bundle), FixedFlatMap()
    frames = []
    biggest_change = 0.0

    def run(seconds: float) -> None:
        nonlocal biggest_change
        for _ in range(round(seconds * contract.POLICY_HZ)):
            before = controller.twist
            robot.write(controller.step(robot.read(), world.latest()))
            robot.advance(contract.POLICY_DT)
            frames.append(controller.builder.frame)
            biggest_change = max(biggest_change, float(np.abs(controller.twist - before).max()))

    controller.request(Request.STAND)
    run(3.5)
    controller.set_twist(0.0, 0.0, 0.0)
    controller.request(Request.WALK)
    run(1.0)
    start_xy = robot.base_position[:2].copy()
    run(10.0)
    drift = float(np.linalg.norm(robot.base_position[:2] - start_xy))
    held = set(frames) == {bundle.start_frame, bundle.stand_frame} or set(frames) == {bundle.stand_frame}
    for _ in range(3):
        frames.clear()
        controller.set_twist(0.8, 0.0, 0.0)
        run(4.0)
        reached = bool(np.isclose(controller.twist[0], 0.8))
        walked = reached and bundle.stand_frame not in frames and frames[0] == bundle.start_frame + 1
        controller.set_twist(0.0, 0.0, 0.0)
        run(4.0)
        held &= walked and frames[-1] == bundle.stand_frame
    ok = held and drift < 0.2 and controller.mode is Mode.WALK and controller.fault is None
    ok &= bool(robot.up_in_body[2] > 0.98) and biggest_change <= TWIST_RATE * contract.POLICY_DT + 1e-9
    print(f"   zero command, 3 restarts  {'ok' if ok else 'FAIL'}  drift {drift:.3f} m in 10 s, fault {controller.fault}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", default=str(DEFAULT_TRACE))
    parser.add_argument("--out", help="write the walking results here as JSON")
    args = parser.parse_args()
    bundle = PolicyBundle()
    results = [check_trace(bundle, args.trace), check_faults(bundle), check_walk(bundle, args.out)]
    print("\n4. Stopping mid-trot")
    results += [check_stops(bundle, 0.4), check_stops(bundle, 0.8)]
    print("\n5. Standing on the policy")
    results.append(check_stand(bundle))
    print("\nPHASE 0", "PASSED" if all(results) else "FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
