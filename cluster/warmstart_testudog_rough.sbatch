#!/bin/bash
# Dog motion on Testudog, stage 2: rough-terrain velocity following warm-started from
# the dog tracking checkpoint (Testudog-DogWarmStart-Rough), 4096 robots, 6000 iterations.
#
# The job widens the tracking checkpoint itself (testudog.rl.mjlab.warm_start: zero
# weights for the new inputs: actor 3 command + 493 height scan, critic those plus 30
# privileged values) into testudog_dog_warm_start_rough/warmstart/ and trains from it.
#   sbatch ~/testudog/jobs/warmstart_testudog_rough.sbatch
# Another tracking checkpoint: --export=ALL,TRACKING=<path to model_N.pt>
# Use the same MOTION as the tracking run (default testudog_dog_trot.npz).
# GPU smoke test: add ITERATIONS=3,RUNS=smoke to --export and --time=00:30:00.
#SBATCH --job-name=tdog-dog-rough
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-12:00:00
#SBATCH --output=/fs/nexus-scratch/%u/testudog_runs/slurm-%x-%j.out

set -euo pipefail
SCRATCH=/fs/nexus-scratch/$USER
TRACKING=${TRACKING:-$SCRATCH/testudog_runs/testudog_dog_tracking/2026-11-01_01-50-26/model_2999.pt}
MOTION=${MOTION:-testudog_dog_trot.npz}
ITERATIONS=${ITERATIONS:-6000}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~/testudog

python -m testudog.rl.mjlab.warm_start "$TRACKING" "$LOG_ROOT/testudog_dog_warm_start_rough/warmstart/model_0.pt" \
    --extra 496 --critic-extra 526

python -m testudog.rl.mjlab.train Testudog-DogWarmStart-Rough \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$ITERATIONS" \
    --agent.resume True --agent.load-run warmstart --agent.load-checkpoint model_0.pt \
    --env.commands.motion.motion-file "$HOME/testudog/data/motions/$MOTION" \
    --log-root "$LOG_ROOT"
