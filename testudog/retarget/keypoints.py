"""Load dog mocap keypoints, put them in a z-up robot frame, and scale them to a robot.

The mocap files are the ``*_joint_pos.txt`` clips of google-research/motion_imitation
(dog mocap from Zhang et al. 2018, "Mode-Adaptive Neural Networks"): one line per
frame, every joint's x, y, z, comma separated. Ten of those joints are used:

    pelvis, neck            the spine line: trunk pitch and heading
    4 hips                  trunk roll, and where each leg starts
    4 toes                  the foot targets for the IK

Nothing here trusts the file's axes or leg order. The up axis is the one along which
the pelvis sits furthest above the toes, forward is pelvis -> neck, and each hip/toe
pair is labelled FR/FL/RR/RL from where it sits on the body. So a wrong index list
fails loudly (see ``label_legs``) instead of silently swapping legs.

Scaling ("by the ratio") uses two ratios, because a dog and a Go1 are not the same
shape scaled up or down:

    s_body = robot front-hip to rear-hip distance / dog's       (trunk length)
    s_leg  = robot hip-to-foot length at stance / dog's          (leg length)

- the trunk is rigid on the robot, so trunk keypoints give only its orientation
  (pelvis -> neck is x, right hips -> left hips is y); the robot's own hip offsets
  replace the dog's, which is where s_body goes. s_body / s_leg is printed as a check:
  far from 1 means the dog is long-bodied or short-legged next to the robot, and its
  feet will land closer under the hips than the dog's did;
- each toe is placed relative to its own hip times s_leg, so foot placement under the
  hip, stride and step height all shrink with the leg;
- the root path (horizontal travel and height) is scaled by s_leg, since a shorter leg
  takes proportionally shorter steps at the same cadence (Froude-style scaling).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEGS = ("FR", "FL", "RR", "RL")  # Go1 / mjlab leg order

# Joint indices in the motion_imitation dog clips (retarget_config_*.py there).
# The hip/toe lists may be in any leg order: label_legs() sorts them out.
DEFAULT_PELVIS = 0
DEFAULT_NECK = 3
DEFAULT_HIPS = (6, 16, 11, 20)
DEFAULT_TOES = (10, 19, 15, 23)


@dataclass
class Keypoints:
    """Keypoint tracks in a z-up, x-forward world frame, metres. Shapes (T, 3) / (T, 4, 3)."""

    pelvis: np.ndarray
    neck: np.ndarray
    hips: np.ndarray  # legs in LEGS order
    toes: np.ndarray  # legs in LEGS order
    fps: float

    @property
    def num_frames(self) -> int:
        return self.pelvis.shape[0]

    def hip_centre(self) -> np.ndarray:
        return self.hips.mean(axis=1)


def load_mocap(
    path: str,
    fps: float = 60.0,
    pelvis: int = DEFAULT_PELVIS,
    neck: int = DEFAULT_NECK,
    hips: tuple[int, ...] = DEFAULT_HIPS,
    toes: tuple[int, ...] = DEFAULT_TOES,
) -> Keypoints:
    """Read a joint-position clip and return its 10 keypoints in a z-up frame."""
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    if data.shape[1] % 3:
        raise ValueError(f"{path}: {data.shape[1]} columns per frame, not a multiple of 3")
    joints = data.reshape(data.shape[0], -1, 3)
    needed = max(pelvis, neck, *hips, *toes)
    if needed >= joints.shape[1]:
        raise ValueError(f"{path}: has {joints.shape[1]} joints, index {needed} requested")

    p, n = joints[:, pelvis], joints[:, neck]
    h, t = joints[:, list(hips)], joints[:, list(toes)]

    rot = _to_z_up(p, n, t)
    p, n, h, t = (x @ rot.T for x in (p, n, h, t))
    if np.median(p[:, 2] - t[..., 2].min(axis=1)) > 5.0:  # pelvis > 5 units up: centimetres
        p, n, h, t = (x / 100.0 for x in (p, n, h, t))

    order = label_legs(p, n, h)
    kp = Keypoints(pelvis=p, neck=n, hips=h[:, order], toes=t[:, order], fps=fps)
    # Floor at the lowest toe height seen in the clip.
    floor = np.percentile(kp.toes[..., 2], 1)
    for x in (kp.pelvis, kp.neck, kp.hips, kp.toes):
        x[..., 2] -= floor
    return kp


def _to_z_up(pelvis: np.ndarray, neck: np.ndarray, toes: np.ndarray) -> np.ndarray:
    """Rotation taking the clip's axes to z-up with x along the dog's mean heading."""
    above = np.median(pelvis[:, None, :] - toes, axis=(0, 1))  # pelvis minus toes
    axis = int(np.argmax(np.abs(above)))
    up = np.zeros(3)
    up[axis] = np.sign(above[axis])
    fwd = np.median(neck - pelvis, axis=0)
    fwd -= fwd.dot(up) * up
    fwd /= np.linalg.norm(fwd)
    left = np.cross(up, fwd)
    return np.stack([fwd, left, up])  # rows: new x, y, z in old coordinates


def label_legs(pelvis: np.ndarray, neck: np.ndarray, hips: np.ndarray) -> list[int]:
    """Indices that put the 4 hips in FR, FL, RR, RL order, from their place on the body."""
    fwd = neck - pelvis
    fwd[:, 2] = 0.0
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    left = np.cross(np.array([0.0, 0.0, 1.0]), fwd)
    rel = hips - hips.mean(axis=1, keepdims=True)
    along = np.median(np.einsum("tlk,tk->tl", rel, fwd), axis=0)
    side = np.median(np.einsum("tlk,tk->tl", rel, left), axis=0)

    order = []
    for front, is_left in ((True, False), (True, True), (False, False), (False, True)):
        hits = [i for i in range(4) if (along[i] > 0) == front and (side[i] > 0) == is_left]
        if len(hits) != 1:
            raise ValueError(
                f"cannot label legs from hip positions (along={along.round(3)}, side={side.round(3)}); "
                "check the --hips/--toes indices"
            )
        order.append(hits[0])
    return order


def loop(kp: Keypoints, cycles: int) -> Keypoints:
    """Repeat a one-cycle clip whose last frame is the first frame one stride later.

    The tracking task resets the robot whenever its clip ends, so a 0.5 s gait cycle
    has to become a clip longer than an episode. Each copy is shifted forward by the
    stride (last minus first frame, horizontal). Whatever the last frame still differs
    from "first frame + stride" (the closure error) is spread linearly over the cycle,
    so the copies join without a jump.
    """
    tracks = (kp.pelvis, kp.neck, kp.hips, kp.toes)
    stride = kp.pelvis[-1] - kp.pelvis[0]
    stride[2] = 0.0
    n = kp.num_frames - 1  # the last frame is the next cycle's first
    ramp = np.arange(n) / n
    out = []
    for x in tracks:
        closure = x[-1] - (x[0] + stride)
        one = x[:n] - ramp.reshape(-1, *([1] * (x.ndim - 1))) * closure
        out.append(np.concatenate([one + c * stride for c in range(cycles)]))
    return Keypoints(*out, fps=kp.fps)


def stance_mask(kp: Keypoints, height: float = 0.02, speed: float = 0.6) -> np.ndarray:
    """(T, 4) True where a dog toe is planted: within ``height`` of that toe's lowest point
    and moving slower than ``speed`` horizontally.

    Judged on the dog itself, before scaling, so it does not depend on the robot. Per-toe
    floors because the markers sit at different heights above the paw (front ~2 cm, rear
    ~0 in the trot clip). The speed limit is loose because a toe marker rolls over the
    paw while planted (up to ~0.6 m/s) while a swinging toe moves at 2-5 m/s.
    """
    floor = kp.toes[..., 2].min(axis=0)
    vel = np.gradient(kp.toes, 1.0 / kp.fps, axis=0)
    return (kp.toes[..., 2] < floor + height) & (np.linalg.norm(vel[..., :2], axis=-1) < speed)


@dataclass
class RobotDims:
    """The robot measurements the scaling needs (see ``testudog.retarget.ik.robot_dims``)."""

    hip_offsets: np.ndarray  # (4, 3) hip positions in the trunk frame, LEGS order
    foot_offsets: np.ndarray  # (4, 3) foot positions in the trunk frame at the standing pose
    leg_length: float  # hip-to-foot distance at the standing pose
    stand_height: float  # trunk height at the standing pose


@dataclass
class ScaledTargets:
    """Per-frame IK targets in the robot's world frame."""

    trunk_pos: np.ndarray  # (T, 3) where the trunk origin should be
    trunk_rot: np.ndarray  # (T, 3, 3) trunk orientation (columns: x fwd, y left, z up)
    toes: np.ndarray  # (T, 4, 3) foot targets, LEGS order
    s_body: float
    s_leg: float
    fps: float


def dog_dims(kp: Keypoints) -> tuple[float, float]:
    """Dog trunk length (front-hip mid to rear-hip mid) and hip-to-toe leg length (medians)."""
    front = kp.hips[:, :2].mean(axis=1)
    rear = kp.hips[:, 2:].mean(axis=1)
    trunk = float(np.median(np.linalg.norm(front - rear, axis=1)))
    leg = float(np.median(np.linalg.norm(kp.toes - kp.hips, axis=2)))
    return trunk, leg


def trunk_frames(kp: Keypoints) -> np.ndarray:
    """Trunk orientation per frame: x along pelvis -> neck, y from right hips to left hips."""
    x = kp.neck - kp.pelvis
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = kp.hips[:, [1, 3]].mean(axis=1) - kp.hips[:, [0, 2]].mean(axis=1)
    y -= np.einsum("tk,tk->t", y, x)[:, None] * x
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=2)


def scale_to_robot(kp: Keypoints, robot: RobotDims) -> ScaledTargets:
    """Apply the two scale ratios and return trunk pose and foot targets for the IK."""
    robot_trunk = float(np.linalg.norm(robot.hip_offsets[:2].mean(0) - robot.hip_offsets[2:].mean(0)))
    dog_trunk, dog_leg = dog_dims(kp)
    s_body = robot_trunk / dog_trunk
    s_leg = robot.leg_length / dog_leg

    rot = trunk_frames(kp)
    centre = kp.hip_centre()
    # Root path: horizontal travel and height both follow the leg ratio.
    start = centre[0].copy()
    start[2] = 0.0
    hip_centre = (centre - start) * s_leg
    # The trunk origin need not sit at the hip centre (Testudog's is 11 mm above it).
    trunk_pos = hip_centre - np.einsum("tij,j->ti", rot, robot.hip_offsets.mean(axis=0))

    # Each scaled toe goes under its robot hip, in the trunk frame. Sideways, the robot
    # keeps its own stance width: the anchor is its standing foot's lateral position
    # (Testudog's shin sits 67 mm outboard of the thigh joint), and of the dog's lateral
    # toe offset only the swing around its per-leg mean is kept (dogs plant their feet
    # near the midline, which would tilt a robot's legs inward at the hip).
    rel = np.einsum("tji,tlj->tli", rot, kp.toes - kp.hips) * s_leg
    rel[..., 1] -= rel[..., 1].mean(axis=0)
    anchors = robot.hip_offsets.copy()
    anchors[:, 1] = robot.foot_offsets[:, 1]
    toes = trunk_pos[:, None, :] + np.einsum("tij,tlj->tli", rot, anchors[None] + rel)

    return ScaledTargets(trunk_pos=trunk_pos, trunk_rot=rot, toes=toes, s_body=s_body, s_leg=s_leg, fps=kp.fps)
