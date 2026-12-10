#!/bin/bash
# Dog motion on Testudog, stage 4: the noisy-map policy made ready for hardware
# (Testudog-DogReady), 4096 robots: 0-40 ms motor-command delay, a torque penalty, and a
# home-pose clip frame so a zero command means stand still.
#
# The task keeps the network shapes, so the checkpoint resumes as is: it is copied to
# testudog_dog_ready/warmstart/ and trained from.
#   sbatch ~/testudog/jobs/finetune_testudog_dog_ready.sbatch
# Another checkpoint: --export=ALL,START=<path to model_N.pt>
# Use the same MOTION as the earlier runs (default testudog_dog_trot.npz).
# GPU smoke test: add ITERATIONS=3,RUNS=smoke to --export and --time=00:30:00.
#SBATCH --job-name=tdog-dog-ready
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
START_CKPT=${START:-$SCRATCH/testudog_runs/testudog_dog_noisy_map/2026-11-03_15-37-20/model_8998.pt}
MOTION=${MOTION:-testudog_dog_trot.npz}
ITERATIONS=${ITERATIONS:-3000}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~/testudog

WARMSTART="$LOG_ROOT/testudog_dog_ready/warmstart"
mkdir -p "$WARMSTART"
cp "$START_CKPT" "$WARMSTART/$(basename "$START_CKPT")"

python -m testudog.rl.mjlab.train Testudog-DogReady \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$ITERATIONS" \
    --agent.resume True --agent.load-run warmstart --agent.load-checkpoint "$(basename "$START_CKPT")" \
    --env.commands.motion.motion-file "$HOME/testudog/data/motions/$MOTION" \
    --log-root "$LOG_ROOT"
