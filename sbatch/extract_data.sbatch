#!/bin/bash
# Extract the emg2qwerty dataset tarball (~287 GiB compressed -> HDF5 sessions) and symlink
# the expected `data/` dir. Submit AFTER the download finishes:  sbatch sbatch/extract_data.sbatch
#SBATCH --job-name=rptta-extract
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
DATA=/scratch/cl6707/datasets/emg2qwerty
TARBALL="${DATA}/emg2qwerty-data-2021-08.tar.gz"

cd "${DATA}"
echo "Extracting ${TARBALL} ..."
tar -xzf "${TARBALL}"
# The archive expands to emg2qwerty-data-2021-08/ containing the *.hdf5 + metadata.csv.
# Expose a stable `data/` dir of session files for run_nbest_cache.py --data_root.
EXTRACTED=$(find "${DATA}" -maxdepth 1 -type d -name 'emg2qwerty-data*' | head -1)
ln -sfn "${EXTRACTED}" "${DATA}/data"
echo "n hdf5 files:"; find "${DATA}/data" -name '*.hdf5' | wc -l
echo "data_root -> ${DATA}/data"
