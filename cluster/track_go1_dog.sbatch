#!/bin/bash
# Dog motion stage 1: Unitree Go1 tracks a retargeted dog clip (Testudog-Go1-DogTracking),
# 4096 robots, 10000 iterations.
#
# The clip is made on the Mac (testudog.retarget.retarget_dog) and copied over with
# the package:
#   rsync -av testudog cluster data/motions <user>@nexusgroup.umiacs.umd.edu:~/testudog/
#   (cluster/ lands in ~/testudog/cluster; copy it to ~/testudog/jobs as before)
# Then:
#   sbatch ~/testudog/jobs/track_go1_dog.sbatch
# Another clip: --export=ALL,MOTION=go1_dog_pace.npz
# GPU smoke test first (3 iterations, separate log folder):
#   sbatch --job-name=tdog-dog-smoke --time=00:30:00 --export=ALL,ITERATIONS=3,RUNS=smoke \
#       ~/testudog/jobs/track_go1_dog.sbatch
# Checkpoints and TensorBoard logs go to
# /fs/nexus-scratch/$USER/testudog_runs/go1_dog_tracking/<date>/.
#SBATCH --job-name=tdog-dog-track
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
MOTION=${MOTION:-go1_dog_trot.npz}
ITERATIONS=${ITERATIONS:-10000}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~/testudog

python -m testudog.rl.mjlab.train Testudog-Go1-DogTracking \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$ITERATIONS" \
    --env.commands.motion.motion-file "$HOME/testudog/data/motions/$MOTION" \
    --log-root "$LOG_ROOT"
