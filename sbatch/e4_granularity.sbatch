#!/bin/bash
# E4 label-granularity ladder: one array task per granularity {hand,row,finger,key}. GPU (feature
# collection over many source sessions). Writes datasets/emg2qwerty/e4_results/ladder_<g>.json
#SBATCH --job-name=rptta-e4
#SBATCH --account=torch_pr_39_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --qos=gpu48
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module purge; module load anaconda3/2025.06
REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV=/scratch/cl6707/envs/emg2qwerty
DATA=/scratch/cl6707/datasets/emg2qwerty
G=(hand row finger key); GR=${G[$SLURM_ARRAY_TASK_ID]}
if [ -f "${DATA}/e4_results/ladder_${GR}.json" ]; then echo "SKIP ${GR}"; exit 0; fi
cd "${REPO}/scripts"
PYTHONPATH="${REPO}/scripts" conda run -p "${ENV}" python phase_e4/granularity_ladder.py \
  --emg2qwerty_root "${REPO}/external/emg2qwerty" --data_root "${DATA}/data" \
  --checkpoint "${REPO}/external/emg2qwerty/models/generic.ckpt" \
  --granularity "${GR}" --epochs 5 --device cuda --out "${DATA}/e4_results"
