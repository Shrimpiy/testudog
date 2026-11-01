#!/bin/bash
# Stage 2: distil the teacher into the deployable student (testudog.rl.mjlab.distill).
# The student sees the 56 body values and an L2-style noisy, delayed height map;
# the map noise ramps in over the first 1000 iterations.
#
#   sbatch --export=ALL,TEACHER=/fs/nexus-scratch/$USER/testudog_runs/<run>/model_<N>.pt \
#       ~/testudog/jobs/distill_student.sbatch
# Continue a student (full map noise from the start): add RESUME=<student model_<N>.pt>.
# GPU smoke test first:
#   sbatch --job-name=tdog-student-smoke --time=00:45:00 \
#       --export=ALL,TEACHER=...,ITERATIONS=3,RUNS=smoke ~/testudog/jobs/distill_student.sbatch
#SBATCH --job-name=tdog-student
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/fs/nexus-scratch/%u/testudog_runs/slurm-%x-%j.out

set -euo pipefail
SCRATCH=/fs/nexus-scratch/$USER
: "${TEACHER:?set TEACHER to the teacher checkpoint with --export}"
ITERATIONS=${ITERATIONS:-3000}
RESUME_ARGS=()
if [ -n "${RESUME:-}" ]; then RESUME_ARGS=(--resume "$RESUME"); fi
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv

python -m testudog.rl.mjlab.distill "$TEACHER" \
    --num-envs 4096 \
    --iterations "$ITERATIONS" \
    --log-root "$LOG_ROOT" "${RESUME_ARGS[@]}"
