#!/bin/bash
# E2 HP sweep on dev user0: the first config (conf0.9,lam1.0) used only ~2% of frames and hurt CER.
# Give R_bio adaptation a fair shot: include more frames (lower conf) and let consistency act (lower
# anchor lam), more steps. Each task = one (conf,lam,steps) config.  sbatch sbatch/e2_sweep_user0.sbatch
#SBATCH --job-name=rptta-e2sw
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module purge; module load anaconda3/2025.06
REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
OUT=${DATA}/e2_sweep

CONF=(0.5 0.5 0.7 0.6 0.5 0.7)
LAM=( 0.3 0.1 0.3 0.3 0.0 1.0)
STEP=(150 150 150 300 150 150)
i=$SLURM_ARRAY_TASK_ID
C=${CONF[$i]}; L=${LAM[$i]}; S=${STEP[$i]}
TAG="rbio_c${C}_l${L}_s${S}"
if [ -f "${OUT}/${TAG}_user0.json" ]; then echo "SKIP ${TAG}"; exit 0; fi
echo "=== E2 sweep ${TAG} ==="
cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e2/rbio_adapt.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" --data_root "${DATA}/data" \
  --checkpoint "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --hand_head "${DATA}/hand_head.pt" \
  --user user0 --steps "${S}" --lr 1e-4 --lam "${L}" --conf "${C}" \
  --tag "${TAG}" --out "${OUT}" --device cpu
