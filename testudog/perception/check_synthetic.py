"""Run the pipeline over a simulated L2 and compare its scan with training's exact one.

    python -m testudog.perception.check_synthetic --out docs/perception_synthetic.json

For each terrain the robot stands for 1 s (map seeded under the body, then filled by
scans), then walks at 0.4 m/s across it. At every policy step (50 Hz) the scan is
sampled from the map and compared with the exact ray-cast scan at the same pose.
Reported per terrain: the error spread, the share of cells inside the training noise
model's per-cell spread, the share off by a step's worth, the cells never filled, and
the time each stage takes on this machine.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from testudog.onboard import contract
from testudog.perception.elevation_map import ElevationMap
from testudog.perception.sampler import CELLS, sample
from testudog.perception.synthetic import TERRAINS, L2Sim, exact_scan, walk_pose

POLICY_HZ = 50
# Training's per-cell noise (env_cfg_student.L2_MAP_NOISE["cell_std"]); copied, as that
# module needs mjlab.
TRAINING_CELL_STD = 0.02
TRAINING_MAX_SHIFT_M = 0.03
TRAINING_MAX_YAW_DEG = 3.0
TRAINING_OUTLIER_PROB = 0.01
TRAINING_OUTLIER_M = 0.20
STEP_ERROR_M = 0.10  # an error this large looks like a step that is not there
STAND_S = 1.0
BASE_HEIGHT = 0.337  # base over flat ground in the recorded trace: 0.35 + FixedFlatMap's -0.013


def training_model_scan(terrain, pose, shift, yaw, rng) -> np.ndarray:
    """Training's noisy scan at this pose for one episode's misregistration draw."""
    heading = np.arctan2(pose.rotation[1, 0], pose.rotation[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    cells = CELLS @ np.array([[c, -s], [s, c]]).T + shift  # misregistered, base frame
    c, s = np.cos(heading), np.sin(heading)
    xy = cells @ np.array([[c, -s], [s, c]]).T + pose.position[:2]
    scan = pose.position[2] - terrain(xy[:, 0], xy[:, 1]) - contract.policy_contract.HEIGHT_SCAN_OFFSET_M
    scan = scan + rng.normal(scale=TRAINING_CELL_STD, size=scan.shape)
    spikes = rng.random(scan.shape) < TRAINING_OUTLIER_PROB
    scan = np.where(spikes, scan + rng.uniform(-TRAINING_OUTLIER_M, TRAINING_OUTLIER_M, scan.shape), scan)
    return np.clip(scan, -contract.policy_contract.HEIGHT_SCAN_CLIP_M, contract.policy_contract.HEIGHT_SCAN_CLIP_M)


def shares(err: np.ndarray) -> dict:
    return {
        "within_2_training_std": round(float((err <= 2 * TRAINING_CELL_STD).mean()), 4),
        "off_by_a_step": round(float((err > STEP_ERROR_M).mean()), 5),
    }


def run(name: str, walk_s: float, seed: int, wobble: bool) -> dict:
    terrain = TERRAINS[name]
    lidar = L2Sim(terrain, seed=seed)
    emap = ElevationMap()
    rng = np.random.default_rng(seed + 1)
    episodes = [(rng.uniform(-1, 1, 2) * TRAINING_MAX_SHIFT_M, np.radians(rng.uniform(-1, 1) * TRAINING_MAX_YAW_DEG)) for _ in range(8)]
    model_errors = []
    errors, coverage, t_scan, t_map, t_sample = [], [], [], [], []
    scan_every = POLICY_HZ // int(lidar.rate_hz)
    total = int((STAND_S + walk_s) * POLICY_HZ)
    for k in range(total):
        t = k / POLICY_HZ
        moving = max(t - STAND_S, 0.0)
        pose = walk_pose(terrain, moving, wobble=wobble and t > STAND_S)
        if k == 0:
            emap.seed_ground(pose, BASE_HEIGHT)
        if k % scan_every == 0:
            t0 = time.perf_counter()
            points, origin = lidar.scan(pose)
            t1 = time.perf_counter()
            emap.integrate(points, origin, pose, stamp=t)
            t2 = time.perf_counter()
            t_scan.append(t1 - t0)
            t_map.append(t2 - t1)
        t0 = time.perf_counter()
        got = sample(emap, pose)
        t_sample.append(time.perf_counter() - t0)
        if t >= STAND_S:
            exact = exact_scan(terrain, pose)
            errors.append(got.scan - exact)
            shift, yaw = episodes[k % len(episodes)]
            model_errors.append(training_model_scan(terrain, pose, shift, yaw, rng) - exact)
            coverage.append(got.coverage)
    err = np.abs(np.concatenate(errors))
    model_err = np.abs(np.concatenate(model_errors))
    return {
        "terrain": name,
        "policy_steps": len(errors),
        "abs_error_m": {p: round(float(np.percentile(err, q)), 4) for p, q in (("p50", 50), ("p95", 95), ("p99", 99))},
        "mean_abs_error_m": round(float(err.mean()), 4),
        **shares(err),
        "training_noise_model": shares(model_err),
        "min_coverage": round(float(np.min(coverage)), 4),
        "ms": {
            "integrate": round(1000 * float(np.mean(t_map)), 2),
            "sample": round(1000 * float(np.mean(t_sample)), 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--terrains", nargs="+", default=list(TERRAINS))
    parser.add_argument("--walk-s", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-wobble", action="store_true", help="level, straight walking")
    parser.add_argument("--out", help="write the results here as JSON")
    args = parser.parse_args()

    results = [run(name, args.walk_s, args.seed, not args.no_wobble) for name in args.terrains]
    for r in results:
        print(
            f"{r['terrain']:7s} |err| p50 {r['abs_error_m']['p50'] * 100:4.1f} cm  p95 {r['abs_error_m']['p95'] * 100:4.1f} cm"
            f"  within 4 cm {r['within_2_training_std'] * 100:5.1f} %  off >10 cm {r['off_by_a_step'] * 100:5.2f} %"
            f"  (training model {r['training_noise_model']['within_2_training_std'] * 100:5.1f} % / {r['training_noise_model']['off_by_a_step'] * 100:5.2f} %)"
            f"  min coverage {r['min_coverage'] * 100:5.1f} %  integrate {r['ms']['integrate']:.1f} ms  sample {r['ms']['sample']:.2f} ms"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
