#!/bin/bash
# Success rate of one checkpoint on every terrain type and row, with and without
# the height map (testudog/rl/mjlab/evaluate.py). 8 types x 10 rows x 50 robots.
#   sbatch ~/testudog/jobs/eval_rough_teacher.sbatch <checkpoint.pt> [task]
# task is v2, ft, ft2 (FT2 and FT3 runs), student, dog, dog_noisy or dog_ready; by default it is read from the path.
# Forward command speed: --export=ALL,SPEED=0.8 (default 0.4 m/s).
# Map error for student and dog_noisy: --export=ALL,MAP_NOISE=0 (default 1, full).
#SBATCH --job-name=tdog-eval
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
python -m testudog.rl.mjlab.evaluate "$CHECKPOINT" "${TASK_ARGS[@]}" \
    --episodes 50 --speed "${SPEED:-0.4}" --map-noise "${MAP_NOISE:-1}" \
    --out "$SCRATCH/testudog_runs/eval/$(basename "$CHECKPOINT" .pt)_v${SPEED:-0.4}_n${MAP_NOISE:-1}_$SLURM_JOB_ID.json"
