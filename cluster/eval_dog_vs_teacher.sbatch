#!/bin/bash
# Dog-motion warm-start policy (Testudog-DogWarmStart-Rough) against the rough teacher:
# success per terrain type and row, 32 robots per tile, rows 0 3 6 8 9, at 0.5 m/s
# (the speed of the teacher_all_0.5_* results) and 1.0 m/s (the dog clip's own pace).
#   sbatch ~/testudog/jobs/eval_dog_vs_teacher.sbatch
# Other checkpoints: --export=ALL,DOG=<model.pt>,TEACHER=<model.pt>
#SBATCH --job-name=tdog-eval-dog
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/nexus-scratch/%u/testudog_runs/slurm-%x-%j.out

set -euo pipefail
SCRATCH=/fs/nexus-scratch/$USER
RUNS=$SCRATCH/testudog_runs
DOG=${DOG:-$RUNS/testudog_dog_warm_start_rough/2026-11-01_15-17-19/model_5999.pt}
TEACHER=${TEACHER:-$RUNS/testudog_rough_teacher_ft4/2026-10-28_12-48-12/model_23996.pt}
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1
cd ~/testudog
mkdir -p "$RUNS/eval"

for SPEED in 0.5 1.0; do
    python -m testudog.rl.mjlab.evaluate "$DOG" --task dog --rows 0 3 6 8 9 --episodes 32 --speed "$SPEED" \
        --no-blind --out "$RUNS/eval/dog_all_${SPEED}_$SLURM_JOB_ID.json"
done
python -m testudog.rl.mjlab.evaluate "$TEACHER" --task ft2 --rows 0 3 6 8 9 --episodes 32 --speed 1.0 \
    --no-blind --out "$RUNS/eval/teacher_all_1.0_$SLURM_JOB_ID.json"
