#!/bin/bash
# Dog motion on Testudog, stage 5b: the hardware-ready policy on tall stairs
# (Testudog-DogReady-TallStairs, testudog/rl/mjlab/tracking_testudog.py), 4096 robots.
# DogReady with half its torque penalty and the stairs-up probe's 10-15 cm stairs as one
# extra terrain column beside the full mix. Same inputs and network, so DogReady's
# model_11997 resumes as is: it is copied to testudog_dog_tall_stairs/warmstart/ and
# trained from. 1,000 iterations, as long as the teacher's stairs-up probe.
#   sbatch ~/testudog/jobs/finetune_testudog_dog_tall_stairs.sbatch
# Another checkpoint: --export=ALL,START=<path to model_N.pt>
# Use the same MOTION as the earlier runs (default testudog_dog_trot.npz).
# GPU smoke test: add ITERATIONS=3,RUNS=smoke to --export and --time=00:30:00.
# Afterwards, compare with model_11997 on the same tiles (DogReady's stairs, rows 6-9 =
# 10.3-14 cm) and re-check the motor load with docs/dog_ready_probe.py:
#   TASK=dog_ready sbatch ~/testudog/jobs/eval_stairs_compare.sbatch <model_11997.pt> <new model_N.pt>
#SBATCH --job-name=tdog-dog-tall-stairs
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/nexus-scratch/%u/testudog_runs/slurm-%x-%j.out

set -euo pipefail
SCRATCH=/fs/nexus-scratch/$USER
START_CKPT=${START:-$SCRATCH/testudog_runs/testudog_dog_ready/2026-11-04_20-19-00/model_11997.pt}
MOTION=${MOTION:-testudog_dog_trot.npz}
ITERATIONS=${ITERATIONS:-1000}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~/testudog

WARMSTART="$LOG_ROOT/testudog_dog_tall_stairs/warmstart"
mkdir -p "$WARMSTART"
cp "$START_CKPT" "$WARMSTART/$(basename "$START_CKPT")"

python -m testudog.rl.mjlab.train Testudog-DogReady-TallStairs \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$ITERATIONS" \
    --agent.resume True --agent.load-run warmstart --agent.load-checkpoint "$(basename "$START_CKPT")" \
    --env.commands.motion.motion-file "$HOME/testudog/data/motions/$MOTION" \
    --log-root "$LOG_ROOT"
