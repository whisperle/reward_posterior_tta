#!/bin/bash
# E2 (EXPERIMENT_PLAN_v2 §2) R_bio-driven label-free pre-decode adaptation; one array task per user.
# Needs the Phase 0.6 teacher head (datasets/emg2qwerty/hand_head.pt). CPU (small model). Resumable.
#   sbatch --array=0   sbatch/e2_rbio.sbatch     # user0 smoke
#   sbatch --array=0-7 sbatch/e2_rbio.sbatch     # full grid
#SBATCH --job-name=rptta-e2
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
module purge; module load anaconda3/2025.06
REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
OUT=${DATA}/e2_results
USERS=(user0 user1 user2 user3 user4 user5 user6 user7)
U=${USERS[$SLURM_ARRAY_TASK_ID]}
if [ -f "${OUT}/rbio_${U}.json" ]; then echo "SKIP rbio_${U}"; exit 0; fi
echo "=== E2 R_bio adapt ${U} ==="

cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e2/rbio_adapt.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" --data_root "${DATA}/data" \
  --checkpoint "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --hand_head "${DATA}/hand_head.pt" \
  --user "${U}" --steps 100 --lr 1e-4 --lam 1.0 --conf 0.9 \
  --out "${OUT}" --device cpu
