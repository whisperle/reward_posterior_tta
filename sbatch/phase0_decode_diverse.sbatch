#!/bin/bash
# Phase 0.5 robustness check: re-decode a couple held-out sessions with a DIVERSE beam
# (no LM, wide per-step branching) to test whether the original near-zero oracle headroom was a
# beam-collapse artifact or a genuine no-headroom KILL. Writes a separate cache.
#   sbatch sbatch/phase0_decode_diverse.sbatch
#SBATCH --job-name=rptta-p0div
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --array=0-0
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
module purge
module load anaconda3/2025.06

REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV_PREFIX=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
CACHE=${DATA}/nbest_cache/generic_diverse

USERS=(user0 user1)
USER_ID=${USERS[$SLURM_ARRAY_TASK_ID]}
echo "=== diverse decode ${USER_ID} (no LM, max_labels=40) ==="

cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV_PREFIX}" python phase0/run_nbest_cache.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" \
  --data_root       "${DATA}/data" \
  --checkpoint      "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --users "${USER_ID}" \
  --cache_dir "${CACHE}" \
  --beam_size 200 --nbest 200 --max_labels 20 --lm_weight 0.0 \
  --limit_sessions 1 --device cpu
