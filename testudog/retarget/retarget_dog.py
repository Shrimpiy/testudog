"""Retarget one dog mocap clip to a robot (Go1 or Testudog) and write a tracking motion file.

    python -m testudog.retarget.retarget_dog data/dog_mocap/dog_trot_joint_pos.txt --robot testudog \
        --loop 24 --time-scale 0.65 --out data/motions/testudog_dog_trot.npz --video docs/media/testudog_dog_trot.mp4

Steps: load the 10 keypoints and put them z-up (keypoints.load_mocap), scale them to
the robot with the trunk and leg ratios (keypoints.scale_to_robot), pin stance feet to
the floor (ik.clean_contacts), solve the IK frame by frame (ik.WholeBodyIk), resample to
50 fps and save the mjlab .npz (export.write_motion_npz).

Check the printed IK errors: feet within ~1 cm of their targets is a clean retarget;
several cm means the scaled targets are out of the robot's reach (try --leg-scale).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from testudog.retarget import export, ik, keypoints
from testudog.retarget.robots import ROBOTS, RobotSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mocap", help="a motion_imitation *_joint_pos.txt clip")
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="go1")
    parser.add_argument("--out", required=True, help="output .npz for the tracking task")
    parser.add_argument("--fps", type=float, default=60.0, help="mocap frame rate")
    parser.add_argument("--frames", type=int, nargs=2, metavar=("START", "STOP"), help="use only these frames")
    parser.add_argument("--pelvis", type=int, default=keypoints.DEFAULT_PELVIS)
    parser.add_argument("--neck", type=int, default=keypoints.DEFAULT_NECK)
    parser.add_argument("--hips", type=int, nargs=4, default=keypoints.DEFAULT_HIPS)
    parser.add_argument("--toes", type=int, nargs=4, default=keypoints.DEFAULT_TOES)
    parser.add_argument("--leg-scale", type=float, help="override the leg ratio s_leg")
    parser.add_argument(
        "--time-scale", type=float, default=1.0, help="play the clip this much faster (0.65 = slower, same stride)"
    )
    parser.add_argument("--loop", type=int, metavar="N", help="repeat a one-cycle clip N times (trot, pace)")
    parser.add_argument("--video", help="also render the retargeted clip to this .mp4")
    args = parser.parse_args()

    kp = keypoints.load_mocap(args.mocap, args.fps * args.time_scale, args.pelvis, args.neck, tuple(args.hips), tuple(args.toes))
    if args.frames:
        a, b = args.frames
        kp = keypoints.Keypoints(kp.pelvis[a:b], kp.neck[a:b], kp.hips[a:b], kp.toes[a:b], kp.fps)
    if args.loop:
        kp = keypoints.loop(kp, args.loop)

    robot = ROBOTS[args.robot]
    model = ik.load_model(robot)
    dims = ik.robot_dims(robot, model)
    dog_trunk, dog_leg = keypoints.dog_dims(kp)
    if args.leg_scale:  # s_leg = robot leg / dog leg, so set the "robot leg" to get the wanted ratio
        dims = keypoints.RobotDims(dims.hip_offsets, dims.foot_offsets, args.leg_scale * dog_leg, dims.stand_height)
    targets = keypoints.scale_to_robot(kp, dims)
    print(f"{kp.num_frames} frames at {kp.fps:g} fps")
    print(f"dog trunk {dog_trunk:.3f} m, leg {dog_leg:.3f} m; {robot.name} leg {dims.leg_length:.3f} m")
    print(f"s_body {targets.s_body:.3f}, s_leg {targets.s_leg:.3f}, ratio {targets.s_body / targets.s_leg:.2f}")

    stance = keypoints.stance_mask(kp)
    targets = ik.clean_contacts(targets, robot.foot_radius, stance)
    print("stance fraction per leg " + ", ".join(f"{l} {s:.2f}" for l, s in zip(keypoints.LEGS, stance.mean(0))))

    result = ik.WholeBodyIk(robot, model).solve(targets)
    fe = result.foot_error
    print(f"IK foot error: mean {fe.mean() * 100:.2f} cm, 95th pct {np.percentile(fe, 95) * 100:.2f} cm, max {fe.max() * 100:.2f} cm")
    print(f"IK trunk error: mean {result.trunk_error.mean() * 100:.2f} cm")

    qpos = export.resample(result.qpos, kp.fps)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    export.write_motion_npz(robot, model, qpos, export.MOTION_FPS, args.out)
    print(f"wrote {args.out} ({qpos.shape[0]} frames at {export.MOTION_FPS:g} fps)")

    if args.video:
        render(robot, qpos, export.MOTION_FPS, args.video)
        print(f"wrote {args.video}")


def render(robot: RobotSpec, qpos: np.ndarray, fps: float, path: str) -> None:
    """Side view of the retargeted robot, camera following the trunk."""
    import mediapy
    import mujoco

    spec = mujoco.MjSpec.from_file(robot.xml())
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.8, 0.8, 0.8, 1])
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    vis_model = spec.compile()
    data = mujoco.MjData(vis_model)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 1.3, -10.0, 90.0
    frames = []
    with mujoco.Renderer(vis_model, 360, 640) as renderer:
        for q in qpos:
            data.qpos[:] = q
            mujoco.mj_kinematics(vis_model, data)
            cam.lookat[:] = (q[0], q[1], 0.2)
            renderer.update_scene(data, cam)
            frames.append(renderer.render())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mediapy.write_video(path, frames, fps=fps)


if __name__ == "__main__":
    main()
