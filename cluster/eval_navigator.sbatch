#!/bin/bash
# Goals and crashes per terrain type for a navigator checkpoint, or "scripted" for the
# turn-toward-the-goal baseline (testudog/rl/mjlab/evaluate_navigator.py). 7 types x 3 rows x 32 robots.
#   sbatch ~/testudog/jobs/eval_navigator.sbatch <navigator model_N.pt | scripted>
# Another walker: --export=ALL,WALKER=<path to model_N.pt>
#SBATCH --job-name=tdog-eval-nav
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
WALKER=${WALKER:-$SCRATCH/testudog_runs/testudog_dog_ready/2026-11-04_20-19-00/model_11997.pt}
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1
cd ~/testudog
mkdir -p "$SCRATCH/testudog_runs/eval"
NAME=$(basename "$1" .pt)
python -m testudog.rl.mjlab.evaluate_navigator "$1" --walker "$WALKER" --episodes 32 --seconds 30 \
    --out "$SCRATCH/testudog_runs/eval/nav_${NAME}_$(basename "$WALKER" .pt)_$SLURM_JOB_ID.json"
