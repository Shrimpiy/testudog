"""Warm start for Testudog-Velocity-Rough-Student-PPO: a PPO checkpoint whose actor
is the distilled student and whose critic is the teacher's.

    python -m testudog.rl.mjlab.student_to_ppo \
        runs/testudog_student/model_5998.pt runs/rough_teacher_ft4/model_23996.pt \
        logs/rsl_rl/testudog_student_ppo/warmstart/model_0.pt

The student's GRU actor (distill.py) and the PPO actor of the task are the same
network, and the task's critic sees the teacher's critic input, so both load
strictly. The optimizer is fresh and the iteration count starts at 0. Both
checkpoints are mapped to the CPU, so CUDA checkpoints convert on the Mac.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import testudog.rl.mjlab.tasks  # noqa: F401  (registers the task)
from testudog.rl.mjlab.tasks import STUDENT_PPO_TASK_ID


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("student", help="distilled student checkpoint (distill.py model_<N>.pt)")
    parser.add_argument("teacher", help="teacher PPO checkpoint whose critic to reuse")
    parser.add_argument("out", help="PPO checkpoint to write")
    args = parser.parse_args()

    env_cfg = load_env_cfg(STUDENT_PPO_TASK_ID)
    env_cfg.scene.num_envs = 2
    agent_cfg = load_rl_cfg(STUDENT_PPO_TASK_ID)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"), clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), str(Path(args.out).parent), "cpu")

    student = torch.load(args.student, map_location="cpu", weights_only=False)
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=False)
    runner.alg.load(
        {"actor_state_dict": student["student_state_dict"], "critic_state_dict": teacher["critic_state_dict"]},
        {"actor": True, "critic": True},
        strict=True,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    runner.current_learning_iteration = 0
    runner.save(args.out)
    print(f"[INFO] {args.student} (actor) + {args.teacher} (critic) -> {args.out}")


if __name__ == "__main__":
    main()
