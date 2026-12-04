#!/usr/bin/env bash
#SBATCH --job-name=gw-native-pilot
#SBATCH --partition=C064M1024G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/gw_warp_native_selection_pilot_%j.out
#SBATCH --error=logs/gw_warp_native_selection_pilot_%j.err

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

CFG_PATH="${CFG}" "${PY}" - <<'PY'
import os

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.model_registry import NATIVE_RECOVERY_MODEL, requested_models
from gw_warp_nnods.selection_dataset import SelectionDataset
from gw_warp_nnods.selection_support import pilot_nested_dir
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
if requested_models(cfg) != [NATIVE_RECOVERY_MODEL]:
    raise RuntimeError("The native selection pilot requires only the native model.")
if not bool(validation.get("pilot_use_selection", False)):
    raise RuntimeError("Native pilot_use_selection must be true.")
SelectionDataset.from_config(cfg)
print("Native selection-aware pilot directory:", pilot_nested_dir(cfg))
print("Pilot sampler:", validation.get("pilot_sampler", {}))
PY

srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main \
  --config "${CFG}" --stage nested_pilot
