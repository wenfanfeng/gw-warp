#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
SOURCE=${2:-lisa_f3_native}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

cd "${PROJECT_DIR}"
mkdir -p logs
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1
export GW_WARP_CATALOGUE_SOURCE="${SOURCE}"

# This recovery path is intentionally read-only with respect to the expensive
# selection dataset. It starts a new, cheaper selection-aware pilot and then
# revalidates the existing 3072-node/24-scramble pool.
CFG_PATH="${CFG}" SOURCE_NAME="${SOURCE}" "${PY}" - <<'PY'
import os
from pathlib import Path

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.main import require_current_fisher_catalogue
from gw_warp_nnods.model_registry import NATIVE_RECOVERY_MODEL, requested_models
from gw_warp_nnods.selection_dataset import SelectionDataset
from gw_warp_nnods.selection_support import pilot_nested_dir
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(
    load_config(os.environ["CFG_PATH"]), os.environ["SOURCE_NAME"]
)
if requested_models(cfg) != [NATIVE_RECOVERY_MODEL]:
    raise RuntimeError("Native overlap recovery requires only the native model.")
validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
if not bool(validation.get("pilot_use_selection", False)):
    raise RuntimeError("Native pilot_use_selection must be true.")

dataset = SelectionDataset.from_config(cfg)
manifest = dataset.manifest
if int(manifest.get("nodes_per_parent", -1)) != 3072:
    raise RuntimeError("Finalized native selection pool is not the 3072-node pool.")
if int(manifest.get("scrambles", -1)) != 24:
    raise RuntimeError("Finalized native selection pool is not the 24-scramble pool.")
output = Path(cfg["output_dir"])
require_current_fisher_catalogue(output / "detected_with_errors.parquet", cfg)
print("Reusing finalized selection dataset:", dataset.root)
print("Writing selection-aware pilot to:", pilot_nested_dir(cfg))
print("Pilot sampler:", validation.get("pilot_sampler", {}))
PY

EXPORT="ALL,GW_WARP_CATALOGUE_SOURCE=${SOURCE}"

PILOT_RAW=$(sbatch --parsable --export="${EXPORT}" \
  cluster/slurm_native_selection_pilot.sbatch "${CFG}")
PILOT_JOB=${PILOT_RAW%%;*}
VALIDATE_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${PILOT_JOB}" \
  cluster/slurm_publication_selection_validate.sbatch "${CFG}")
VALIDATE_JOB=${VALIDATE_RAW%%;*}
NESTED_PREP_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${VALIDATE_JOB}" \
  cluster/slurm_nested_prepare.sbatch "${CFG}")
NESTED_PREP_JOB=${NESTED_PREP_RAW%%;*}
NESTED_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${NESTED_PREP_JOB}" --array="0-0%1" \
  cluster/slurm_nested_array.sbatch "${CFG}")
NESTED_JOB=${NESTED_RAW%%;*}
COMBINE_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${NESTED_JOB}" \
  cluster/slurm_nested_combine.sbatch "${CFG}")
COMBINE_JOB=${COMBINE_RAW%%;*}
ANALYSIS_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${COMBINE_JOB}" \
  cluster/slurm_native_analysis.sbatch "${CFG}")
ANALYSIS_JOB=${ANALYSIS_RAW%%;*}

echo "Submitted native overlap recovery: selection-aware-pilot=${PILOT_JOB}, selection-validate=${VALIDATE_JOB}, nested-prepare=${NESTED_PREP_JOB}, native-8D=${NESTED_JOB}[0], combine=${COMBINE_JOB}, analysis=${ANALYSIS_JOB}"
echo "The existing native selection shards/finalized dataset are reused; none are resubmitted."
