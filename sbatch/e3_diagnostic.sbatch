#!/bin/bash
# E3 headroom diagnostic: emission proxies on held-out users (test) vs source-val sessions.
# array 0 = held-out test (user0..7), array 1 = source val (generic). CPU.
#SBATCH --job-name=rptta-e3
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --array=0-1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module purge; module load anaconda3/2025.06
REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
CKPT="${REPO}/external/emg2qwerty/models/generic.ckpt"
cd "${REPO}/scripts"
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e3/headroom_diagnostic.py \
    --emg2qwerty_root "${REPO}/external/emg2qwerty" --data_root "${DATA}/data" --checkpoint "${CKPT}" \
    --users user0 user1 user2 user3 user4 user5 user6 user7 --split test \
    --tag heldout_test --out "${DATA}/e3_results" --device cpu
else
  # source-val: the generic split's val sessions (model works here). Cap for speed.
  PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e3/headroom_diagnostic.py \
    --emg2qwerty_root "${REPO}/external/emg2qwerty" --data_root "${DATA}/data" --checkpoint "${CKPT}" \
    --users generic --split val --limit_sessions 16 \
    --tag source_val --out "${DATA}/e3_results" --device cpu
fi
