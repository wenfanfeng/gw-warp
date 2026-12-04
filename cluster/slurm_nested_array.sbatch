#!/usr/bin/env bash
#SBATCH --job-name=gw-warp-nested
#SBATCH --partition=C064M1024G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --array=0-14
#SBATCH --output=logs/gw_warp_nested_%A_%a.out
#SBATCH --error=logs/gw_warp_nested_%A_%a.err

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

module purge || true
module load anaconda3/2024.10.1

cd "${PROJECT_DIR}"
export PATH="${CONDA_ENV_PREFIX}/bin:${PATH}"
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mapfile -t MODELS < <("${PY}" -m gw_warp_nnods.model_registry --config "${CFG}")
TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required; submit this file as an array job.}
if (( TASK_ID < 0 || TASK_ID >= ${#MODELS[@]} )); then
  echo "Array index ${TASK_ID} is outside the configured model range 0..$((${#MODELS[@]} - 1))." >&2
  exit 2
fi
MODEL=${MODELS[${TASK_ID}]}

"${PY}" - <<'PYTEST'
import dynesty
import numba
import numpy as np

if np.lib.NumpyVersion(np.__version__) >= np.lib.NumpyVersion("2.5.0"):
    raise RuntimeError(f"NumPy {np.__version__} is incompatible with the current Numba/GWSpace stack; require NumPy <2.5.")
print("NumPy:", np.__version__)
print("Numba:", numba.__version__)
print("dynesty:", dynesty.__version__)
PYTEST

echo "Nested model ${MODEL}: array ${SLURM_ARRAY_JOB_ID:-unknown}_${TASK_ID}, ${SLURM_CPUS_PER_TASK:-64} CPUs"
srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main \
  --config "${CFG}" --stage nested_model --model "${MODEL}"
