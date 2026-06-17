#!/bin/bash
#SBATCH --job-name=rptta-e5
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module purge; module load anaconda3/2025.06
REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e5/ninapro_ladder.py \
  --data_root /scratch/cl6707/datasets/ninapro_db5 --device cpu --folds 10 \
  | tee "${REPO}/reports/e5_ninapro_ladder.txt"
