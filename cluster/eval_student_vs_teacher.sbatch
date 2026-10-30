#!/bin/bash
# Stage 2 check: the student against its teacher, in one GPU job (evaluate.py).
#   sbatch ~/testudog/jobs/eval_student_vs_teacher.sbatch <student model.pt> <teacher model.pt>
# 1. teacher, all terrains, rows 0 3 6 8 9, 0.5 m/s (task ft2: per-joint action scale)
# 2. student, same tiles, full L2 map noise, plus the blanked-map run
# 3. student, same tiles, clean map (map noise 0)
# 4. student, stairs up/down rows 6 8 9 at 0.3 and 0.8 m/s, full noise
# Results: /fs/nexus-scratch/$USER/testudog_runs/eval/<name>_<job>.json
#SBATCH --job-name=tdog-eval-student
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
source "$SCRATCH/venvs/mjlab/bin/activate"
export WARP_CACHE_PATH="$SCRATCH/warp-cache"
export PYTHONUNBUFFERED=1
cd ~/testudog
OUT="$SCRATCH/testudog_runs/eval"
mkdir -p "$OUT"
STUDENT=$1
TEACHER=$2
TILES=(--rows 0 3 6 8 9 --episodes 32 --speed 0.5)

python -m testudog.rl.mjlab.evaluate "$TEACHER" --task ft2 --no-blind "${TILES[@]}" \
    --out "$OUT/teacher_all_0.5_$SLURM_JOB_ID.json"
python -m testudog.rl.mjlab.evaluate "$STUDENT" --task student --map-noise 1.0 "${TILES[@]}" \
    --out "$OUT/student_all_0.5_noise1_$SLURM_JOB_ID.json"
python -m testudog.rl.mjlab.evaluate "$STUDENT" --task student --map-noise 0.0 --no-blind "${TILES[@]}" \
    --out "$OUT/student_all_0.5_noise0_$SLURM_JOB_ID.json"
for SPEED in 0.3 0.8; do
  python -m testudog.rl.mjlab.evaluate "$STUDENT" --task student --map-noise 1.0 --no-blind \
      --terrains stairs_up stairs_down --rows 6 8 9 --episodes 32 --speed "$SPEED" \
      --out "$OUT/student_stairs_${SPEED}_$SLURM_JOB_ID.json"
done
