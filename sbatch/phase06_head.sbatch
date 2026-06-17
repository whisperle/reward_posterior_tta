#!/bin/bash
# Phase 0.6 gate: train the source per-frame hand-evidence head and measure cross-user AUC.
# x86 GPU node (l40s/a100) so it shares the same conda env as the CPU decode. Submit:
#   sbatch sbatch/phase06_head.sbatch
#SBATCH --job-name=rptta-p06head
#SBATCH --account=torch_pr_39_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --qos=gpu48
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
module purge
module load anaconda3/2025.06

REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV_PREFIX=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty

cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV_PREFIX}" python phase06/train_hand_evidence_head.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" \
  --data_root       "${DATA}/data" \
  --checkpoint      "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --source_users generic \
  --heldout_users user0 user1 user2 user3 user4 user5 user6 user7 \
  --epochs 5 --device cuda \
  --save_head "${DATA}/hand_head.pt" | tee "${REPO}/reports/phase0_6_hand_gate.txt"
