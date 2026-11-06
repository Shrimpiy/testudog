"""Record what the simulator feeds the policy, as the reference for ``check_phase0``. Development only.

Runs in the ``dog`` task, which has the noisy-map task's inputs with an exact, undelayed map, so
each scan cell can be compared with its formula. One robot per terrain type; half start late in
the clip so the trace crosses the loop point.

    python -m testudog.onboard.record_trace runs/testudog_dog_ready_2026-11-04/model_11997.pt
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import torch

from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from testudog.control_law import JOINT_ORDER
from testudog.onboard.policy import DEFAULT_TRACE
from testudog.rl.mjlab import evaluate
from testudog.rl.mjlab.env_cfg_rough import TERRAIN_SCAN
from testudog.rl.mjlab.tracking_go1 import go1_dog_ppo_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--row", type=int, default=5, help="terrain difficulty row")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--out", default=str(DEFAULT_TRACE))
    args = parser.parse_args()

    types = list(evaluate.TASKS["dog"](play=False).scene.terrain.terrain_generator.sub_terrains)
    cells = [(0 if name == "flat" else args.row, col) for col, name in enumerate(types)]
    env = evaluate.build_env("dog", cells, 1, 0.4, args.steps * 0.02, "cpu")
    agent = go1_dog_ppo_cfg(experiment_name="trace", max_iterations=1)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device="cpu")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")

    robot, motion = env.scene["robot"], env.command_manager.get_term("motion")
    sensor = env.scene[TERRAIN_SCAN]
    ids = [list(robot.joint_names).index(name) for name in JOINT_ORDER]
    evaluate.place_on_tiles(env, cells, 1, 0)
    motion.time_steps[::2] = motion.motion.time_step_total - args.steps // 2
    obs = wrapped.get_observations()
    with torch.no_grad():  # Let the sim settle so sensors and observations are in step.
        for _ in range(3):
            obs, *_ = wrapped.step(policy(obs))

    keys = ("obs", "action", "frame", "quat", "gyro", "joint_pos", "joint_vel", "twist", "base_z", "terrain_z")
    log = {key: [] for key in keys}
    previous = obs["actor"][:, 57:69].clone()
    for _ in range(args.steps):
        with torch.no_grad():
            action = policy(obs)
        data = robot.data
        terrain_z = sensor.data.hit_pos_w[..., 2].clone()
        terrain_z[sensor.data.distances < 0] = float("nan")
        for key, value in zip(keys, (
            obs["actor"], action, motion.time_steps, data.root_link_quat_w, data.root_link_ang_vel_b,
            data.joint_pos_biased[:, ids], data.joint_vel[:, ids], env.command_manager.get_term("twist").command,
            data.root_link_pos_w[:, 2], terrain_z,
        ), strict=True):  # fmt: skip
            log[key].append(value.clone().numpy())
        with torch.no_grad():
            obs, *_ = wrapped.step(action)
    arrays = {key: np.stack(value, axis=1) for key, value in log.items()}  # (robot, step, ...)
    np.savez_compressed(args.out, **arrays, first_last_action=previous.numpy(), terrains=np.array(types))
    print("wrote", args.out, {key: value.shape for key, value in arrays.items()})


if __name__ == "__main__":
    main()
