#!/usr/bin/env bash

set -euo pipefail

BASE_CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

cd "${PROJECT_DIR}"
mkdir -p logs
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1

# Refresh only the lightweight Asimov member config so its contract records
# the new validation threshold. This action does not run or submit upstream,
# pilot, selection-prepare, shard, or finalize work.
ASIMOV_CFG=$("${PY}" -m gw_warp_nnods.asimov_closure \
  --config "${BASE_CFG}" --action prepare)

# Fail before the first sbatch call unless the expensive immutable products
# already match the exact current 3072-node/24-scramble contract.
CFG_PATH="${ASIMOV_CFG}" "${PY}" - <<'PY'
import json
import os
from pathlib import Path

import numpy as np

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.main import require_current_fisher_catalogue
from gw_warp_nnods.model_registry import requested_models
from gw_warp_nnods.selection_dataset import SelectionDataset
from gw_warp_nnods.selection_support import load_pilot_support_points
from gw_warp_nnods.utils import load_config

cfg_path = Path(os.environ["CFG_PATH"])
cfg = resolve_catalogue_source(load_config(cfg_path))
selection = cfg.get("selection", {}) or {}
integration = selection.get("integration", {}) or {}
validation = selection.get("validation", {}) or {}

expected = {
    "nodes_per_parent": 3072,
    "scrambles": 24,
    "max_loglike_error": 0.2,
    "max_rqmc_loglike_error": 0.23,
}
actual = {
    "nodes_per_parent": int(integration.get("nodes_per_parent", -1)),
    "scrambles": int(integration.get("scrambles", -1)),
    "max_loglike_error": float(validation.get("max_loglike_error", np.nan)),
    "max_rqmc_loglike_error": float(
        validation.get("max_rqmc_loglike_error", np.nan)
    ),
}
for key, value in expected.items():
    observed = actual[key]
    matches = (
        np.isclose(observed, value)
        if isinstance(value, float)
        else observed == value
    )
    if not matches:
        raise RuntimeError(
            f"Refusing Asimov resume: {key}={observed!r}, expected {value!r}."
        )

dataset = SelectionDataset.from_config(cfg)
manifest = dataset.manifest
if int(manifest.get("nodes_per_parent", -1)) != 3072:
    raise RuntimeError("Finalized selection pool is not the required 3072-node pool.")
if int(manifest.get("scrambles", -1)) != 24:
    raise RuntimeError("Finalized selection pool is not the required 24-scramble pool.")

output_dir = Path(cfg["output_dir"])
fisher_path = output_dir / "detected_with_errors.parquet"
require_current_fisher_catalogue(fisher_path, cfg)

models = requested_models(cfg)
if models != ["matched_static_warp_flare"]:
    raise RuntimeError(
        "Asimov resume must contain only matched_static_warp_flare; "
        f"found {models}."
    )
for model in models:
    points = load_pilot_support_points(cfg, model)
    if len(points) != int(validation.get("parameter_points", -1)):
        raise RuntimeError(
            f"Pilot support for {model} has {len(points)} rows, expected "
            f"{validation.get('parameter_points')}."
        )

previous_path = output_dir / "selection" / "selection_convergence.json"
if previous_path.is_file():
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    print(
        "Previous selection audit: "
        f"node={previous.get('max_node_doubling_absolute_shift')}, "
        f"time={previous.get('max_time_grid_absolute_shift')}, "
        f"rqmc={previous.get('max_rqmc_95_halfwidth')}"
    )

print(
    "Preflight passed: reusing finalized 3072-node/24-scramble selection "
    f"pool at {dataset.root}; no shard jobs will be submitted."
)
PY

SELECTION_VALIDATE_RAW=$(sbatch --parsable \
  cluster/slurm_publication_selection_validate.sbatch "${ASIMOV_CFG}")
SELECTION_VALIDATE_JOB=${SELECTION_VALIDATE_RAW%%;*}
NESTED_PREP_RAW=$(sbatch --parsable \
  --dependency="afterok:${SELECTION_VALIDATE_JOB}" \
  cluster/slurm_nested_prepare.sbatch "${ASIMOV_CFG}")
NESTED_PREP_JOB=${NESTED_PREP_RAW%%;*}
NESTED_RAW=$(sbatch --parsable \
  --dependency="afterok:${NESTED_PREP_JOB}" \
  --array="0-0%1" cluster/slurm_nested_array.sbatch "${ASIMOV_CFG}")
NESTED_JOB=${NESTED_RAW%%;*}
NESTED_COMBINE_RAW=$(sbatch --parsable \
  --dependency="afterok:${NESTED_JOB}" \
  cluster/slurm_nested_combine.sbatch "${ASIMOV_CFG}")
NESTED_COMBINE_JOB=${NESTED_COMBINE_RAW%%;*}
ANALYZE_RAW=$(sbatch --parsable \
  --dependency="afterok:${NESTED_COMBINE_JOB}" \
  cluster/slurm_asimov_analyze.sbatch "${BASE_CFG}")
ANALYZE_JOB=${ANALYZE_RAW%%;*}

echo "Resumed Noiseless Asimov closure without upstream or selection shards: selection-validate=${SELECTION_VALIDATE_JOB}, nested-prepare=${NESTED_PREP_JOB}, M3=${NESTED_JOB}[0], nested-combine=${NESTED_COMBINE_JOB}, analyze=${ANALYZE_JOB}"
echo "The selection pool was reused read-only; inspect gw_warp_outputs/asimov_hierarchical_closure/asimov_closure_status.json after job ${ANALYZE_JOB}."
