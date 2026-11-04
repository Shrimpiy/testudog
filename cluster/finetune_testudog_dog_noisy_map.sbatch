#!/bin/bash
# Dog motion on Testudog, stage 3: the rough-terrain policy fine-tuned with an L2-style
# noisy, delayed height map (Testudog-DogWarmStart-Rough-NoisyMap), 4096 robots.
#
# The task keeps the rough task's network shapes, so the rough checkpoint resumes as
# is: it is copied to testudog_dog_noisy_map/warmstart/ and trained from. The map
# noise ramps from none to full over the first 1000 iterations.
#   sbatch ~/testudog/jobs/finetune_testudog_dog_noisy_map.sbatch
# Another rough checkpoint: --export=ALL,ROUGH=<path to model_N.pt>
# Use the same MOTION as the rough run (default testudog_dog_trot.npz).
# GPU smoke test: add ITERATIONS=3,RUNS=smoke to --export and --time=00:30:00.
#SBATCH --job-name=tdog-dog-noisy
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
ROUGH=${ROUGH:-$SCRATCH/testudog_runs/testudog_dog_warm_start_rough/2026-11-01_15-17-19/model_5999.pt}
MOTION=${MOTION:-testudog_dog_trot.npz}
ITERATIONS=${ITERATIONS:-3000}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~/testudog

START="$LOG_ROOT/testudog_dog_noisy_map/warmstart"
mkdir -p "$START"
cp "$ROUGH" "$START/$(basename "$ROUGH")"

python -m testudog.rl.mjlab.train Testudog-DogWarmStart-Rough-NoisyMap \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$ITERATIONS" \
    --agent.resume True --agent.load-run warmstart --agent.load-checkpoint "$(basename "$ROUGH")" \
    --env.commands.motion.motion-file "$HOME/testudog/data/motions/$MOTION" \
    --log-root "$LOG_ROOT"
