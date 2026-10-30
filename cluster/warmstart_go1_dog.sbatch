#!/bin/bash
# Dog motion stage 2: velocity following on the Go1, warm-started from a stage-1
# tracking checkpoint (Testudog-Go1-DogWarmStart-Velocity), 4096 robots, 5000 iterations.
#
# The job widens the tracking checkpoint itself (testudog.rl.mjlab.warm_start: zero
# weights for the 3 velocity-command inputs) into go1_dog_warm_start_velocity/warmstart/
# and trains from it. Point TRACKING at the stage-1 checkpoint, e.g.
#   sbatch --export=ALL,TRACKING=/fs/nexus-scratch/$USER/testudog_runs/go1_dog_tracking/<date>/model_9999.pt \
#       ~/testudog/jobs/warmstart_go1_dog.sbatch
# Use the same MOTION as the tracking run (default go1_dog_trot.npz).
# GPU smoke test: add ITERATIONS=3,RUNS=smoke to --export and --time=00:30:00.
#SBATCH --job-name=tdog-dog-warm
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
: "${TRACKING:?set TRACKING to the stage-1 checkpoint (--export=ALL,TRACKING=...)}"
MOTION=${MOTION:-go1_dog_trot.npz}
ITERATIONS=${ITERATIONS:-5000}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~/testudog

python -m testudog.rl.mjlab.warm_start "$TRACKING" "$LOG_ROOT/go1_dog_warm_start_velocity/warmstart/model_0.pt"

python -m testudog.rl.mjlab.train Testudog-Go1-DogWarmStart-Velocity \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$ITERATIONS" \
    --agent.resume True --agent.load-run warmstart --agent.load-checkpoint model_0.pt \
    --env.commands.motion.motion-file "$HOME/testudog/data/motions/$MOTION" \
    --log-root "$LOG_ROOT"
