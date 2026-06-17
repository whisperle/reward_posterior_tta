#!/bin/bash
# Phase 0/0.5 N-best decode, PARALLELIZED: one array task per held-out user (8 tasks), each decodes
# that user's TEST sessions on CPU (beam search is the CPU-bound bottleneck; GPU doesn't help and is
# preemptible under gpu48). cpu_short caps at 6h; ~1.5h/session => 2 sessions fit. Resumable via
# skip-existing in run_nbest_cache.py, so a preempted/timed-out task just continues on resubmit.
#   sbatch sbatch/phase0_decode_array.sbatch
#SBATCH --job-name=rptta-p0arr
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --array=0-7
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
module purge
module load anaconda3/2025.06

REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV_PREFIX=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
CACHE=${DATA}/nbest_cache/generic

USERS=(user0 user1 user2 user3 user4 user5 user6 user7)
USER_ID=${USERS[$SLURM_ARRAY_TASK_ID]}
echo "=== decoding ${USER_ID} (array task ${SLURM_ARRAY_TASK_ID}) ==="

cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV_PREFIX}" python phase0/run_nbest_cache.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" \
  --data_root       "${DATA}/data" \
  --checkpoint      "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --users "${USER_ID}" \
  --cache_dir "${CACHE}" \
  --beam_size 200 --nbest 200 --device cpu
