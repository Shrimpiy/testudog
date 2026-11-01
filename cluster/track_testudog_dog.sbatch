#!/bin/bash
# Dog motion on Testudog: track the retargeted dog trot (Testudog-DogTracking), 4096
# robots, 3000 iterations (the Go1 version had flattened out by ~1000).
#
# The clip is made on the Mac and copied over with the package:
#   python -m testudog.retarget.retarget_dog data/dog_mocap/dog_trot_joint_pos.txt --robot testudog \
#       --loop 24 --time-scale 0.65 --out data/motions/testudog_dog_trot.npz
#   rsync -av testudog cluster data/motions <user>@nexuscfar.umiacs.umd.edu:~/testudog/
# Then:
#   sbatch ~/testudog/jobs/track_testudog_dog.sbatch
# Another clip: --export=ALL,MOTION=testudog_dog_pace.npz
# GPU smoke test: --job-name=tdog-tdtrack-smoke --time=00:30:00 --export=ALL,ITERATIONS=3,RUNS=smoke
# Checkpoints and TensorBoard logs go to
# /fs/nexus-scratch/$USER/testudog_runs/testudog_dog_tracking/<date>/.
#SBATCH --job-name=tdog-tdtrack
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
MOTION=${MOTION:-testudog_dog_trot.npz}
ITERATIONS=${ITERATIONS:-3000}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~/testudog

python -m testudog.rl.mjlab.train Testudog-DogTracking \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$ITERATIONS" \
    --env.commands.motion.motion-file "$HOME/testudog/data/motions/$MOTION" \
    --log-root "$LOG_ROOT"
