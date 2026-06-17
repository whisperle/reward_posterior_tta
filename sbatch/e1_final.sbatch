#!/bin/bash
# E1 final table: the best non-degenerate configs (from the user0 sweep) across ALL 8 held-out users.
# Configs: none, adabn, suta_best (lr1e-4 s20 imb0), tent_best (lr1e-4 s10 imb0). 4 x 8 = 32 tasks.
# Resumable (skip-existing by tag).  sbatch sbatch/e1_final.sbatch
#SBATCH --job-name=rptta-e1f
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --array=0-31
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
module purge
module load anaconda3/2025.06
REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
OUT=${DATA}/e1_results

# config tables (index = TASK/8)
CFG_TAG=(none    adabn   suta_best tent_best)
CFG_M=(  none    adabn   suta      tent)
CFG_LR=( 1e-4    1e-4    1e-4      1e-4)
CFG_S=(  0       0       20        10)
CFG_B=(  0.0     0.0     0.0       0.0)
USERS=(user0 user1 user2 user3 user4 user5 user6 user7)

c=$(( SLURM_ARRAY_TASK_ID / 8 )); u=$(( SLURM_ARRAY_TASK_ID % 8 ))
TAG=${CFG_TAG[$c]}; M=${CFG_M[$c]}; L=${CFG_LR[$c]}; S=${CFG_S[$c]}; B=${CFG_B[$c]}; U=${USERS[$u]}
if [ -f "${OUT}/${TAG}_${U}.json" ]; then echo "SKIP ${TAG}_${U}"; exit 0; fi
echo "=== E1 final ${TAG} ${U} ==="

cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e1/pretdecode_tta.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" \
  --data_root "${DATA}/data" \
  --checkpoint "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --user "${U}" --method "${M}" --lr "${L}" --steps "${S}" --im_beta "${B}" \
  --tag "${TAG}" --out "${OUT}" --device cpu
