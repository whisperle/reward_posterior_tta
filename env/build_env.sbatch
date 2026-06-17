#!/bin/bash
# Build the emg2qwerty conda env on $SCRATCH (one-time). x86_64 — works on CPU (cpu_short)
# and x86 GPU partitions (l40s/a100). Submit:  sbatch env/build_env.sbatch
#SBATCH --job-name=rptta-env
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
module purge
module load anaconda3/2025.06

# Accept Anaconda channel Terms of Service (non-interactive jobs fail otherwise).
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

# Keep conda's package cache off the tiny $HOME quota — put it on $SCRATCH.
export CONDA_PKGS_DIRS=/scratch/cl6707/.conda/pkgs
export PIP_CACHE_DIR=/scratch/cl6707/.cache/pip
export XDG_CACHE_HOME=/scratch/cl6707/.cache
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"

REPO=/scratch/cl6707/Projects/emg/reward_posterior_tta
ENV_PREFIX=/scratch/cl6707/envs/emg2qwerty

echo "Creating conda env at ${ENV_PREFIX} ..."
conda env create -p "${ENV_PREFIX}" -f "${REPO}/env/environment.yml" || \
  conda env update -p "${ENV_PREFIX}" -f "${REPO}/env/environment.yml"

echo "Installing emg2qwerty (editable) ..."
conda run -p "${ENV_PREFIX}" pip install -e "${REPO}/external/emg2qwerty"

echo "Smoke import check ..."
conda run -p "${ENV_PREFIX}" python -c "import torch, pytorch_lightning, hydra, kenlm, h5py; \
import emg2qwerty; from emg2qwerty.decoder import CTCBeamDecoder; \
print('env OK | torch', torch.__version__, '| cuda', torch.cuda.is_available())"
echo "DONE. Activate with:  conda activate ${ENV_PREFIX}"
