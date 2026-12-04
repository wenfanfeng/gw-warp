#!/usr/bin/env bash
#SBATCH --job-name=gw-final-figs
#SBATCH --account=hpc1806187115
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/gw_warp_final_paperfigs_%j.out
#SBATCH --error=logs/gw_warp_final_paperfigs_%j.err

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
unset GW_WARP_CATALOGUE_SOURCE
export MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/gw-paperfigs-${SLURM_JOB_ID:-local}"
mkdir -p "${MPLCONFIGDIR}"

srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main \
  --config "${CFG}" --stage paperfigs
