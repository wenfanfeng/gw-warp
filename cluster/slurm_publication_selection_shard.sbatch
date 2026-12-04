#!/usr/bin/env bash
#SBATCH --job-name=gw-pub-sel
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/gw_warp_publication_selection_shard_%A_%a.out
#SBATCH --error=logs/gw_warp_publication_selection_shard_%A_%a.err

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python
SHARD_ID=${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array}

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

CFG_PATH="${CFG}" SHARD_ID_VALUE="${SHARD_ID}" "${PY}" - <<'PYTEST'
import os
from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.selection_dataset import selection_dataset_config
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
storage = selection_dataset_config(cfg)
shard = int(os.environ["SHARD_ID_VALUE"])
if not storage["enabled"] or not 0 <= shard < storage["parent_shards"]:
    raise RuntimeError(f"Invalid publication selection shard {shard}: {storage}")
print(
    f"Publication selection shard {shard}/{storage['parent_shards'] - 1}; "
    f"array concurrency cap={storage['max_concurrent_shards']}"
)
PYTEST

srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main \
  --config "${CFG}" --stage selection_shard --shard-id "${SHARD_ID}"
