#!/bin/bash
# Navigator on top of a frozen walker (testudog/rl/mjlab/navigate.py): reach goal points 1.5-4.5 m
# away and go around pillars, long walls and pits, on hills, slopes, rough ground and stairs. 2048 robots.
# By default a 6 m height map and memory (GRU); EXTRA="--no-memory --map-size 4 --no-walls" is the first navigator.
#   sbatch ~/testudog/jobs/train_navigator.sbatch
# Another walker: --export=ALL,WALKER=<path to model_N.pt>
# GPU smoke test: add ITERATIONS=3,RUNS=smoke to --export and --time=00:30:00.
#SBATCH --job-name=tdog-navigator
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/fs/nexus-scratch/%u/testudog_runs/slurm-%x-%j.out

set -euo pipefail
SCRATCH=/fs/nexus-scratch/$USER
WALKER=${WALKER:-$SCRATCH/testudog_runs/testudog_dog_ready/2026-11-04_20-19-00/model_11997.pt}
ITERATIONS=${ITERATIONS:-1000}
NUM_ENVS=${NUM_ENVS:-2048}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~/testudog

python -m testudog.rl.mjlab.navigate "$WALKER" \
    --num-envs "$NUM_ENVS" --iterations "$ITERATIONS" --log-root "$LOG_ROOT" ${RESUME:+--resume "$RESUME"} ${EXTRA:-}
