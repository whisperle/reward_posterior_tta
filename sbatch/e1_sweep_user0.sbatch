#!/bin/bash
# E1 HP sweep on the dev user (user0) to find a NON-DEGENERATE entropy-TTA config before the gate.
# CTC entropy-min collapses to all-blank; strong IM collapses to all-non-blank. Search the middle:
# gentle lr, few steps, small im_beta. Each array task = one (method,lr,steps,im_beta) config.
#   sbatch sbatch/e1_sweep_user0.sbatch
#SBATCH --job-name=rptta-e1sw
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --array=0-9
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
module purge
module load anaconda3/2025.06
REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
OUT=${DATA}/e1_sweep

# (method, lr, steps, im_beta) grid
METHOD=(tent tent tent tent suta suta suta memo tent suta)
LR=(    1e-4 1e-4 3e-5 1e-4 1e-4 3e-5 1e-4 1e-4 5e-5 5e-5)
STEPS=( 20   40   40   10   40   40   20   40   40   40)
IMB=(   0.0  0.1  0.1  0.0  0.1  0.1  0.0  0.1  0.05 0.05)
i=$SLURM_ARRAY_TASK_ID
M=${METHOD[$i]}; L=${LR[$i]}; S=${STEPS[$i]}; B=${IMB[$i]}
TAG="${M}_lr${L}_s${S}_b${B}"
if [ -f "${OUT}/${TAG}_user0.json" ]; then echo "SKIP ${TAG}"; exit 0; fi
echo "=== sweep ${TAG} ==="

cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e1/pretdecode_tta.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" \
  --data_root "${DATA}/data" \
  --checkpoint "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --user user0 --method "${M}" --lr "${L}" --steps "${S}" --im_beta "${B}" \
  --tag "${TAG}" --out "${OUT}" --device cpu
