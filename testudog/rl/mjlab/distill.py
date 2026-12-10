"""Stage 2: distil the rough-terrain teacher into a deployable student.

    python -m testudog.rl.mjlab.distill runs/rough_teacher_ft3/model_20999.pt \
        --num-envs 4096 --iterations 3000 --log-root runs

The teacher is the PPO actor in the checkpoint, frozen. The student is a GRU
policy that sees only what the robot will have (env_cfg_student.py). Each step the
student acts, the teacher labels the same state, and the student is trained on
the squared difference (rsl_rl Distillation, i.e. DAgger). Student checkpoints go
to <log root>/testudog_student/<date>/model_<iteration>.pt; ``--resume`` continues
one at full map noise (the noise ramp is for a fresh student only). mjlab's train
CLI is PPO-only, hence this script.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
import yaml

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.runners import DistillationRunner

from testudog.rl.mjlab.env_cfg_student import testudog_student_env_cfg

EXPERIMENT = "testudog_student"
HIDDEN_DIMS = [512, 256, 128]


def distillation_cfg(iterations: int) -> dict:
    """rsl_rl DistillationRunner settings. The teacher block must match the PPO
    actor that trained it (rl_cfg.testudog_velocity_ppo_cfg), or its weights won't load."""
    return {
        "class_name": "DistillationRunner",
        "seed": 42,
        "num_steps_per_env": 24,
        "max_iterations": iterations,
        "save_interval": 100,
        "experiment_name": EXPERIMENT,
        "run_name": "",
        "logger": "tensorboard",
        "wandb_project": "mjlab",
        "upload_model": False,
        "obs_groups": {"student": ["student"], "teacher": ["teacher"]},
        "student": {
            "class_name": "RNNModel",
            "hidden_dims": HIDDEN_DIMS,
            "activation": "elu",
            "obs_normalization": True,
            "rnn_type": "gru",
            "rnn_hidden_dim": 256,
            "rnn_num_layers": 1,
            # Only for the student's own exploration while it drives (not trained).
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.1, "std_type": "scalar"},
        },
        "teacher": {
            "class_name": "MLPModel",
            "hidden_dims": HIDDEN_DIMS,
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar", "std_range": (0.05, 1.0),
            },
        },
        "algorithm": {
            "class_name": "Distillation",
            "num_learning_epochs": 1,
            "gradient_length": 15,
            "learning_rate": 1.0e-3,
            "max_grad_norm": 1.0,
            "loss_type": "mse",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("teacher", help="PPO checkpoint of the teacher (model_<N>.pt)")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--log-root", default="runs")
    parser.add_argument("--resume", help="student checkpoint to continue")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    env_cfg = testudog_student_env_cfg(play=False)
    env_cfg.scene.num_envs = args.num_envs
    if args.resume:
        # rsl_rl's runner does not move the env step counter on resume, so the ramp
        # would start over at zero noise.
        env_cfg.curriculum.pop("map_noise")
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=args.device), clip_actions=1.0)
    if args.resume:
        env.unwrapped.observation_manager.get_term_cfg("student", "height_scan").func.strength = 1.0

    cfg = distillation_cfg(args.iterations)
    log_dir = Path(args.log_root) / EXPERIMENT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (log_dir / "params").mkdir(parents=True, exist_ok=True)
    with open(log_dir / "params" / "distill.yaml", "w") as f:
        yaml.safe_dump({"teacher": str(Path(args.teacher).resolve()), "resume": args.resume, **cfg}, f, sort_keys=False)

    runner = DistillationRunner(env, cfg, str(log_dir), args.device)
    runner.load(args.teacher, load_cfg={"teacher": True}, strict=True, map_location=args.device)
    if args.resume:
        runner.load(args.resume, map_location=args.device)
    print(f"[INFO] Teacher {args.teacher} -> student logs in {log_dir}")
    runner.learn(args.iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
