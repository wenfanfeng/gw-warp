#!/usr/bin/env bash
#SBATCH --job-name=gw-native-mix
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/gw_warp_native_vertical_mixture_%j.out
#SBATCH --error=logs/gw_warp_native_vertical_mixture_%j.err

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

module purge || true
module load anaconda3/2024.10.1

cd "${PROJECT_DIR}"
mkdir -p logs
export PATH="${CONDA_ENV_PREFIX}/bin:${PATH}"
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "Running low-cost native vertical-component identifiability diagnostic"
srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main \
  --config "${CFG}" --stage native_vertical_mixture_diagnostic
