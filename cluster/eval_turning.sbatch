#!/bin/bash
# Turning tests (spin in place, arc, 90 degree corner) of one checkpoint on every
# terrain type, rows 3/6/9 (testudog/rl/mjlab/eval_turning.py).
#   sbatch ~/testudog/jobs/eval_turning.sbatch <checkpoint.pt> [task]
# task as for eval_rough_teacher.sbatch; by default it is read from the path.
#SBATCH --job-name=tdog-eval-turn
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/nexus-scratch/%u/testudog_runs/slurm-%x-%j.out

set -euo pipefail
SCRATCH=/fs/nexus-scratch/$USER
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1
cd ~/testudog

CHECKPOINT=$1
TASK_ARGS=()
if [ $# -ge 2 ]; then TASK_ARGS=(--task "$2"); fi
mkdir -p "$SCRATCH/testudog_runs/eval"
python -m testudog.rl.mjlab.eval_turning "$CHECKPOINT" "${TASK_ARGS[@]}" --episodes 32 \
    --out "$SCRATCH/testudog_runs/eval/turning_$(basename "$CHECKPOINT" .pt)_$SLURM_JOB_ID.json"
