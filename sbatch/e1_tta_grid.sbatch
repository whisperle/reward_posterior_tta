#!/bin/bash
# E1 (EXPERIMENT_PLAN_v2 §2) pre-decode adaptation bake-off: 5 methods x 8 users = 40 tasks.
# Each task adapts the frozen model label-free on a user's own sessions, then reports greedy CER on
# that user's TEST sessions. CPU (small model; avoids GPU contention). Resumable: skip if json exists.
#   sbatch sbatch/e1_tta_grid.sbatch
#SBATCH --job-name=rptta-e1
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --array=0-39
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
module purge
module load anaconda3/2025.06

REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
OUT=${DATA}/e1_results

METHODS=(none adabn tent suta memo)
USERS=(user0 user1 user2 user3 user4 user5 user6 user7)
M=${METHODS[$(( SLURM_ARRAY_TASK_ID / 8 ))]}
U=${USERS[$(( SLURM_ARRAY_TASK_ID % 8 ))]}

if [ -f "${OUT}/${M}_${U}.json" ]; then echo "SKIP ${M}_${U} (cached)"; exit 0; fi
echo "=== E1 method=${M} user=${U} ==="

cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e1/pretdecode_tta.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" \
  --data_root       "${DATA}/data" \
  --checkpoint      "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --user "${U}" --method "${M}" --steps 200 --lr 1e-3 \
  --out "${OUT}" --device cpu
