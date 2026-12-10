#!/bin/bash
# Stage 1 training, run 2: privileged rough-terrain teacher, 4096 robots,
# warm-started at iteration 1700 and continuing to 12001 (max-iterations counts
# the iterations added after the checkpoint when resuming).
#   sbatch ~/testudog/jobs/train_rough_teacher.sbatch
# Checkpoints (every 100 iterations) and TensorBoard logs go to
# /fs/nexus-scratch/$USER/testudog_runs/testudog_rough_teacher_v2/<date>/.
#SBATCH --job-name=tdog-rough
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=/fs/nexus-scratch/%u/testudog_runs/slurm-%x-%j.out

set -euo pipefail
SCRATCH=/fs/nexus-scratch/$USER
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv

# Warm start: checkpoint copied to <log root>/testudog_rough_teacher_v2/warmstart/
# (run 1, model_1700: walks on flat ground, stalls at stairs). Remove the three
# --agent.resume/load-* flags to train from scratch.
python -m testudog.rl.mjlab.train Testudog-Velocity-Rough-Teacher \
    --env.scene.num-envs 4096 \
    --agent.max-iterations 10301 \
    --agent.resume True --agent.load-run warmstart --agent.load-checkpoint model_1700.pt \
    --log-root "$SCRATCH/testudog_runs"
