#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

cd "${PROJECT_DIR}"
mkdir -p logs
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1

# The two latest production runs each required about 35 hours.  Require an
# explicit cost acknowledgement so this continuation cannot be launched while
# the user intends to run only the lightweight decision audit.
if [[ ${CONFIRM_35H_SELECTION_VALIDATE:-no} != yes ]]; then
  echo "No job submitted: cross-model selection validate costs about 35 hours." >&2
  echo "Run the zero-cost decision audit first:" >&2
  echo "  bash cluster/audit_publication_selection_evidence_decision.sh ${CFG} 5.0" >&2
  echo "To deliberately submit validate later, prefix the command with:" >&2
  echo "  CONFIRM_35H_SELECTION_VALIDATE=yes" >&2
  exit 2
fi

# Budget guard: this continuation is allowed to reuse completed pilot samples
# and the immutable full/coarse selection dataset only. It must never rebuild
# the 64 expensive selection shards.
CFG_PATH="${CFG}" "${PY}" - <<'PY'
import json
import os
from pathlib import Path

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.model_registry import requested_models
from gw_warp_nnods.noisy_m3_analysis import require_noisy_m3_ready
from gw_warp_nnods.selection_dataset import SelectionDataset
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
expected = [
    "flat",
    "matched_flare_only",
    "matched_warp_only",
    "matched_static_warp_flare",
]
models = requested_models(cfg)
if models != expected:
    raise RuntimeError(f"Expected the formal H0-H3 registry, found {models}.")
require_noisy_m3_ready(cfg)
dataset = SelectionDataset.from_config(cfg)

pilot_dir = Path(cfg["output_dir"]) / "nested_pilot"
for model in models:
    sample = pilot_dir / f"nested_samples_{model}.csv"
    summary_path = pilot_dir / f"nested_summary_{model}.json"
    if not sample.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing completed event-only pilot products for {model}: "
            f"{sample}, {summary_path}."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("model") != model
        or not bool(summary.get("pilot_run", False))
        or bool(summary.get("scientific_valid", True))
    ):
        raise RuntimeError(f"Invalid pilot completion receipt: {summary_path}.")

print(
    "Preflight passed: the finalized selection dataset and all H0-H3 "
    f"event-only pilot samples will be reused from {dataset.root}."
)
PY

VALIDATE_RAW=$(sbatch --parsable \
  cluster/slurm_publication_selection_validate.sbatch "${CFG}")
VALIDATE_JOB=${VALIDATE_RAW%%;*}

echo "Submitted only posterior-weighted H0-H3 selection validation: ${VALIDATE_JOB}."
echo "Expected wall time is about 35 hours from the two latest production runs."
echo "No selection prepare/shard/finalize or nested model job was submitted."
echo "After it finishes, inspect gw_warp_outputs/selection/selection_evidence_convergence.json."
echo "Submit H0-H2 only after the new status passes:"
echo "  bash cluster/submit_publication_remaining_models.sh ${CFG} 3"
