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

# Budget guard: this continuation may read the finalized native selection
# dataset, but it must never submit prepare, shard, or finalize jobs.
CFG_PATH="${CFG}" SOURCE_NAME="${SOURCE}" "${PY}" - <<'PY'
import json
import os
from pathlib import Path

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.main import require_current_fisher_catalogue
from gw_warp_nnods.model_registry import NATIVE_RECOVERY_MODEL, requested_models
from gw_warp_nnods.selection_dataset import SelectionDataset
from gw_warp_nnods.selection_support import (
    EVIDENCE_QUADRATURE_ROLE,
    SHAPE_DIAGNOSTIC_ROLE,
    load_pilot_support_table,
)
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(
    load_config(os.environ["CFG_PATH"]),
    os.environ["SOURCE_NAME"],
)
if requested_models(cfg) != [NATIVE_RECOVERY_MODEL]:
    raise RuntimeError(
        "Native continuation requires only native_twisted_warp_flare."
    )

dataset = SelectionDataset.from_config(cfg)
manifest = dataset.manifest
if int(manifest.get("nodes_per_parent", -1)) != 3072:
    raise RuntimeError("Finalized native selection pool is not the 3072-node pool.")
if int(manifest.get("scrambles", -1)) != 24:
    raise RuntimeError("Finalized native selection pool is not the 24-scramble pool.")

output = Path(cfg["output_dir"])
require_current_fisher_catalogue(output / "detected_with_errors.parquet", cfg)
support = load_pilot_support_table(cfg, NATIVE_RECOVERY_MODEL)
if not bool(
    support.pilot_selection_used_in_likelihood.astype(bool).all()
):
    raise RuntimeError(
        "Native pilot support is still event-only. Run "
        "cluster/resume_native_after_selection_overlap.sh first."
    )
roles = support.support_role.astype(str)
evidence_count = int((roles == EVIDENCE_QUADRATURE_ROLE).sum())
tail_count = int((roles == SHAPE_DIAGNOSTIC_ROLE).sum())
expected = int(cfg["selection"]["validation"]["parameter_points"])
if evidence_count != expected:
    raise RuntimeError(
        f"Native pilot support has {evidence_count} evidence points; "
        f"expected {expected}."
    )

previous_path = output / "selection" / "selection_convergence.json"
if not previous_path.is_file():
    raise FileNotFoundError(
        f"Missing failed native selection receipt {previous_path}."
    )
previous = json.loads(previous_path.read_text(encoding="utf-8"))
print(
    "Previous native selection audit: "
    f"node={previous.get('max_node_doubling_absolute_shift')}, "
    f"time={previous.get('max_time_grid_absolute_shift')}, "
    f"rqmc={previous.get('max_rqmc_95_halfwidth')}."
)
print(
    "Preflight passed: reusing finalized native selection dataset at "
    f"{dataset.root}, with {evidence_count} binding posterior points and "
    f"{tail_count} non-binding tail diagnostics."
)
PY

EXPORT="ALL,GW_WARP_CATALOGUE_SOURCE=${SOURCE}"

VALIDATE_RAW=$(sbatch --parsable --export="${EXPORT}" \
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

echo "Resumed native recovery without upstream or selection shards: selection-validate=${VALIDATE_JOB}, nested-prepare=${NESTED_PREP_JOB}, native-8D=${NESTED_JOB}[0], combine=${COMBINE_JOB}, analysis=${ANALYSIS_JOB}"
echo "The existing 3072-node/24-scramble selection dataset is reused read-only."
echo "Selection validate previously required about 10 hours; downstream jobs start only if the native posterior-shape gate passes."
