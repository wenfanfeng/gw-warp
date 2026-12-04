#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
MAX_CONCURRENT=${2:-3}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

cd "${PROJECT_DIR}"
mkdir -p logs
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1

"${PY}" -m gw_warp_nnods.noisy_m3_analysis \
  --config "${CFG}" --action require-ready >/dev/null

INDEX_SPEC=$(CFG_PATH="${CFG}" "${PY}" - <<'PY'
import json
import os
from pathlib import Path

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.model_registry import requested_models
from gw_warp_nnods.nested import _require_selection_validation
from gw_warp_nnods.selection_support import SELECTION_EVIDENCE_GATE_VERSION
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
models = requested_models(cfg)
expected = [
    "flat",
    "matched_flare_only",
    "matched_warp_only",
    "matched_static_warp_flare",
]
if models != expected:
    raise RuntimeError(f"Expected the formal H0-H3 registry, found {models}.")
status_path = Path(cfg["output_dir"]) / "selection" / "selection_convergence.json"
if not status_path.is_file():
    raise FileNotFoundError(status_path)
current = json.loads(status_path.read_text(encoding="utf-8"))
if (
    current.get("selection_error_gate_scope")
    != "posterior_weighted_pairwise_log_evidence_differences"
    or current.get("selection_evidence_gate_version")
    != SELECTION_EVIDENCE_GATE_VERSION
    or not bool(current.get("cross_model_evidence_authorized", False))
    or not bool(
        current.get("absolute_precision_gate_pass", False)
        or current.get("model_selection_decision_gate_pass", False)
    )
):
    raise RuntimeError(
        "H0-H3 evidence remains blocked: obtain either the absolute-precision "
        "gate or the all-pair |logB|-Delta95>5 model-selection decision gate."
    )
_require_selection_validation(cfg)
print(",".join(str(index) for index, model in enumerate(models) if model != "matched_static_warp_flare"))
PY
)

if ! [[ ${MAX_CONCURRENT} =~ ^[1-3]$ ]]; then
  echo "MAX_CONCURRENT must be 1, 2, or 3." >&2
  exit 2
fi

NESTED_PREP_RAW=$(sbatch --parsable \
  cluster/slurm_nested_prepare.sbatch "${CFG}")
NESTED_PREP_JOB=${NESTED_PREP_RAW%%;*}
MODELS_RAW=$(sbatch --parsable \
  --dependency="afterok:${NESTED_PREP_JOB}" \
  --array="${INDEX_SPEC}%${MAX_CONCURRENT}" \
  cluster/slurm_nested_array.sbatch "${CFG}")
MODELS_JOB=${MODELS_RAW%%;*}
COMBINE_RAW=$(sbatch --parsable --dependency="afterok:${MODELS_JOB}" \
  cluster/slurm_nested_combine.sbatch "${CFG}")
COMBINE_JOB=${COMBINE_RAW%%;*}

echo "Submitted remaining formal H0-H2 models: nested-prepare=${NESTED_PREP_JOB}, models=${MODELS_JOB}[${INDEX_SPEC}], combine=${COMBINE_JOB}."
echo "The H0-H3 selection-evidence authorization passed before submission. Inspect absolute_precision_gate_pass and model_selection_decision_gate_pass to identify its basis. The accepted M3 result is reused; coordinate refinement, systematics, native, robustness, and paper assembly remain deferred."
