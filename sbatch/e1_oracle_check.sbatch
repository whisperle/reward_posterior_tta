#!/bin/bash
#SBATCH --job-name=rptta-e1oc
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module purge; module load anaconda3/2025.06
REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
cd "${REPO}/scripts"
# adapt user0 with the best config, then dump N-best on the ADAPTED model for 1 test session
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e1/pretdecode_tta.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" --data_root "${DATA}/data" \
  --checkpoint "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --user user0 --method tent --lr 1e-4 --steps 10 --im_beta 0.0 --tag tent_best_oc \
  --out "${DATA}/e1_results" --device cpu \
  --dump_nbest_dir "${DATA}/e1_nbest_adapted" --limit_eval 1 --beam_size 200 --nbest 200
# oracle on the adapted N-best
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python oracle_nbest_cer.py \
  --cache_dir "${DATA}/e1_nbest_adapted/tent_best_oc" --Ns 10,50,100,200 \
  | tee "${REPO}/reports/e1_oracle_adapted_user0.txt"
