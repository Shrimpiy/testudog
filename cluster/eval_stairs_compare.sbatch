#!/bin/bash
# Stairs up/down at several speeds for a few checkpoints, in one GPU job
# (testudog/rl/mjlab/evaluate.py, no blind run). Rows 6-9 = 10.3, 11.6, 12.8, 14.0 cm steps.
# TASK=ft2_strong evaluates with the 1.5x-torque probe's motors (default ft2).
#   sbatch ~/testudog/jobs/eval_stairs_compare.sbatch <checkpoint.pt> [<checkpoint.pt> ...]
# All checkpoints must use the per-joint action scale (fine-tunes 2-4: task ft2).
# Results: /fs/nexus-scratch/$USER/testudog_runs/eval/stairs_<experiment>_<model>_<speed>_<job>.json
#SBATCH --job-name=tdog-eval-stairs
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
mkdir -p "$SCRATCH/testudog_runs/eval"

for CHECKPOINT in "$@"; do
  for SPEED in 0.3 0.5 0.8; do
    python -m testudog.rl.mjlab.evaluate "$CHECKPOINT" --task "${TASK:-ft2}" --no-blind \
        --terrains stairs_up stairs_down --rows 6 7 8 9 --episodes 32 --speed "$SPEED" \
        --out "$SCRATCH/testudog_runs/eval/stairs_$(basename "$(dirname "$(dirname "$CHECKPOINT")")")_$(basename "$CHECKPOINT" .pt)_${SPEED}_$SLURM_JOB_ID.json"
  done
done
