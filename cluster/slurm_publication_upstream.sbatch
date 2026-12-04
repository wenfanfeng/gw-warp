#!/usr/bin/env bash
#SBATCH --job-name=gw-warp-up
#SBATCH --partition=C064M1024G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/gw_warp_upstream_%j.out
#SBATCH --error=logs/gw_warp_upstream_%j.err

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

CFG_PATH="${CFG}" "${PY}" - <<'PYTEST'
import os
import sys
from pathlib import Path
import numba
import numpy as np
import tables
from gw_warp_nnods.catalogue import (
    _segmented_collection_files,
    resolve_catalogue_source,
)
from gw_warp_nnods.fisher import require_measurement_likelihood_fisher_config
from gw_warp_nnods.likelihood import SELECTION_CONTROL_VARIATE_VERSION
from gw_warp_nnods.selection import (
    SELECTION_POOL_VERSION,
    SELECTION_PROPOSAL,
    SELECTION_RQMC_METHOD,
)
from gw_warp_nnods.tdi_gwspace import GWSpaceTDIBackend
from gw_warp_nnods.utils import load_config

if np.lib.NumpyVersion(np.__version__) >= np.lib.NumpyVersion("2.5.0"):
    raise RuntimeError(f"NumPy {np.__version__} is incompatible with the current Numba/GWSpace stack; require NumPy <2.5.")
cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
if cfg["selection"]["proposal"] != SELECTION_PROPOSAL:
    raise RuntimeError("Configured selection proposal does not match the code.")
if cfg["selection"]["integration"]["method"] != SELECTION_RQMC_METHOD:
    raise RuntimeError("Configured selection RQMC method does not match the code.")
if not SELECTION_POOL_VERSION.endswith("-v14"):
    raise RuntimeError(f"Expected the v14 pool design, found {SELECTION_POOL_VERSION}.")
require_measurement_likelihood_fisher_config(cfg)
if not SELECTION_CONTROL_VARIATE_VERSION.endswith("-v4"):
    raise RuntimeError(
        "Expected the log-space v4 selection control variate, found "
        f"{SELECTION_CONTROL_VARIATE_VERSION}."
    )
catalogue = cfg["catalogue"]
if catalogue["format"] in {"pandas_hdf_collection", "segmented_hdf_collection"}:
    input_summary = f"{len(_segmented_collection_files(catalogue))} HDF segments"
else:
    input_path = Path(catalogue["input_hdf5"])
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    input_summary = str(input_path)
print("Python:", sys.executable)
print("NumPy:", np.__version__)
print("Numba:", numba.__version__)
print("PyTables:", tables.__version__)
print("GWSpace:", GWSpaceTDIBackend._import_gwspace(required=True).__name__)
print("Catalogue source:", catalogue.get("source_name", "default"))
print("Catalogue input:", input_summary)
print("Selection pool:", SELECTION_POOL_VERSION)
print("Selection RQMC:", SELECTION_RQMC_METHOD)
print("Selection control:", SELECTION_CONTROL_VARIATE_VERSION)
PYTEST

srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage embed
srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage snr
srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage fisher
PILOT_USES_SELECTION=$(CFG_PATH="${CFG}" "${PY}" - <<'PY'
import os

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
enabled = bool((cfg.get("selection", {}) or {}).get("enabled", True))
print("1" if enabled and validation.get("pilot_use_selection", False) else "0")
PY
)
if [[ "${PILOT_USES_SELECTION}" == "1" ]]; then
  echo "Deferring the selection-aware pilot until the finalized selection pool exists."
else
  srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main \
    --config "${CFG}" --stage nested_pilot
fi
