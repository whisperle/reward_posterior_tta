#!/bin/bash
# Phase 0 (anchors) + Phase 0.5 (oracle N-best gate): decode the frozen generic model's N-best
# over the 8 held-out users' TEST sessions, cache it, and run the oracle-CER gate.
# CPU is sufficient (matches the emg2qwerty README test recipe). Submit:
#   sbatch sbatch/phase0_decode.sbatch
#SBATCH --job-name=rptta-p0decode
#SBATCH --account=torch_pr_39_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --qos=gpu48
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
module purge
module load anaconda3/2025.06

REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV_PREFIX=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
CACHE=${DATA}/nbest_cache/generic

cd "${REPO}/scripts"
echo "=== Phase 0.5: N-best decode (generic.ckpt) -> ${CACHE} ==="
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV_PREFIX}" python phase0/run_nbest_cache.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" \
  --data_root       "${DATA}/data" \
  --checkpoint      "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --users user0 user1 user2 user3 user4 user5 user6 user7 \
  --cache_dir "${CACHE}" \
  --beam_size 200 --nbest 200 --device cuda

echo "=== Phase 0.5 GATE: oracle N-best CER ==="
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV_PREFIX}" python oracle_nbest_cer.py \
  --cache_dir "${CACHE}" --Ns 10,50,100,200 | tee "${REPO}/reports/phase0_5_oracle_gate.txt"
