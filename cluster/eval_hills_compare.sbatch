#!/bin/bash
# Hills (fine-tune 5's wave terrain, rows 0-9, typical slope 7-28 degrees) at 0.5 and
# 0.8 m/s for a few checkpoints, in one GPU job (testudog/rl/mjlab/evaluate.py, task
# ft5, no blind run). For the hills probe beside fine-tune 4:
#   sbatch ~/testudog/jobs/eval_hills_compare.sbatch <checkpoint.pt> [<checkpoint.pt> ...]
# Results: /fs/nexus-scratch/$USER/testudog_runs/eval/hills_<experiment>_<model>_<speed>_<job>.json
#SBATCH --job-name=tdog-eval-hills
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
  for SPEED in 0.5 0.8; do
    python -m testudog.rl.mjlab.evaluate "$CHECKPOINT" --task ft5 --no-blind \
        --terrains hills --rows 0 1 2 3 4 5 6 7 8 9 --episodes 32 --speed "$SPEED" \
        --out "$SCRATCH/testudog_runs/eval/hills_$(basename "$(dirname "$(dirname "$CHECKPOINT")")")_$(basename "$CHECKPOINT" .pt)_${SPEED}_$SLURM_JOB_ID.json"
  done
done
