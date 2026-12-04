#!/usr/bin/env bash
#SBATCH --job-name=gw-noisy-m3-check
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/gw_warp_noisy_m3_analyze_%j.out
#SBATCH --error=logs/gw_warp_noisy_m3_analyze_%j.err

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

module purge || true
module load anaconda3/2024.10.1
cd "${PROJECT_DIR}"
mkdir -p logs
mkdir -p "${PROJECT_DIR}/.matplotlib_cache"
export PATH="${CONDA_ENV_PREFIX}/bin:${PATH}"
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${PROJECT_DIR}/.matplotlib_cache"
export PYTHONUNBUFFERED=1

srun "${PY}" -m gw_warp_nnods.noisy_m3_analysis \
  --config "${CFG}" --action analyze

srun "${PY}" -m gw_warp_nnods.noisy_m3_analysis \
  --config "${CFG}" --action require-ready
