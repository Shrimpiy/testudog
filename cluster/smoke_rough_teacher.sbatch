#!/bin/bash
# Stage 1 smoke test on one GPU: the real 4096-robot config, 3 PPO iterations.
#   sbatch ~/testudog/jobs/smoke_rough_teacher.sbatch
#SBATCH --job-name=tdog-smoke
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/fs/nexus-scratch/%u/testudog_runs/slurm-%x-%j.out

set -euo pipefail
SCRATCH=/fs/nexus-scratch/$USER
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv

# Warm start: checkpoint copied to <log root>/testudog_rough_teacher_v2/warmstart/
# (run 1, model_1700: walks on flat ground, stalls at stairs). Remove the three
# --agent.resume/load-* flags to train from scratch.
python -m testudog.rl.mjlab.train Testudog-Velocity-Rough-Teacher \
    --env.scene.num-envs 4096 \
    --agent.max-iterations 3 \
    --agent.resume True --agent.load-run warmstart --agent.load-checkpoint model_1700.pt \
    --log-root "$SCRATCH/testudog_runs/smoke"
