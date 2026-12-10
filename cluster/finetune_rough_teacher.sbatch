#!/bin/bash
# Stage 1 fine-tune (run 3): run 2's final checkpoint, plus a step-aware foot lift
# and scattered boxes in place of the box grid (Testudog-Velocity-Rough-Teacher-FT).
# 3000 iterations after the checkpoint, about 9 hours on an RTX A5000.
#
# Before submitting, copy run 2's last checkpoint into the warm-start folder, e.g.
#   R=/fs/nexus-scratch/$USER/testudog_runs
#   mkdir -p $R/testudog_rough_teacher_ft/warmstart
#   cp $R/testudog_rough_teacher_v2/2026-10-21_00-21-19/model_12000.pt $R/testudog_rough_teacher_ft/warmstart/
# and set WARMSTART below to its file name. Then:
#   sbatch ~/testudog/jobs/finetune_rough_teacher.sbatch
# GPU smoke test first (3 iterations, separate log folder, same warm start copied
# to $R/smoke/testudog_rough_teacher_ft/warmstart/):
#   sbatch --job-name=tdog-ft-smoke --time=00:45:00 --export=ALL,ITERATIONS=3,RUNS=smoke \
#       ~/testudog/jobs/finetune_rough_teacher.sbatch
#
# Fine-tune 2 (run 4, wider joint range): same script with
#   --export=ALL,TASK=Testudog-Velocity-Rough-Teacher-FT2,WARMSTART=model_14999_ft2.pt
# The warm start is model_14999 converted by testudog.rl.mjlab.rescale_actions,
# placed in testudog_rough_teacher_ft2/warmstart/.
#
# Student PPO (Stage 2b): --export=ALL,TASK=Testudog-Velocity-Rough-Student-PPO,WARMSTART=model_0.pt
# The warm start is made by testudog.rl.mjlab.student_to_ppo (student actor + teacher
# critic), placed in testudog_student_ppo/warmstart/.
#
# Stairs-up probes (real motors / 1.5x torque), 1000 iterations from model_23996:
#   --export=ALL,TASK=Testudog-Velocity-Rough-Teacher-Probe[-Strong],WARMSTART=model_23996.pt,ITERATIONS=1000
# The warm start goes in testudog_rough_teacher_probe[_strong]/warmstart/.
# Hills probe: same, with TASK=Testudog-Velocity-Rough-Teacher-Probe-Hills (warm start in
# testudog_rough_teacher_probe_hills/warmstart/).
#SBATCH --job-name=tdog-rough-ft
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
TASK=${TASK:-Testudog-Velocity-Rough-Teacher-FT}
WARMSTART=${WARMSTART:-model_12000.pt}
ITERATIONS=${ITERATIONS:-3000}
LOG_ROOT="$SCRATCH/testudog_runs${RUNS:+/$RUNS}"
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1  # progress shows in the SLURM log as it happens
nvidia-smi --query-gpu=name,memory.total --format=csv

python -m testudog.rl.mjlab.train "$TASK" \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$ITERATIONS" \
    --agent.resume True --agent.load-run warmstart --agent.load-checkpoint "$WARMSTART" \
    --log-root "$LOG_ROOT"
