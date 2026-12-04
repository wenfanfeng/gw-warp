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

"${PY}" -m gw_warp_nnods.asimov_closure \
  --config "${CFG}" --action require-pass >/dev/null

MODEL_COUNT=$(
  CFG_PATH="${CFG}" "${PY}" - <<'PY'
import os

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.model_registry import requested_models
from gw_warp_nnods.selection_dataset import SelectionDataset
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
    raise RuntimeError(
        "M3-first submission requires the unchanged formal H0-H3 model "
        f"registry; found {models}. Do not replace it with an M3-only config."
    )
if not bool((cfg.get("inference", {}) or {}).get("simulate_measurement_noise", False)):
    raise RuntimeError("M3-first submission requires simulate_measurement_noise: true.")

# Budget guard: the accepted Asimov run deliberately stored this immutable
# dataset at the formal root. Refuse to launch if it cannot be reused, rather
# than silently resubmitting 64 expensive selection shards.
dataset = SelectionDataset.from_config(cfg)
print(
    "Preflight passed: reusing finalized formal selection dataset at "
    f"{dataset.root}",
    file=os.sys.stderr,
)
print(len(models))
PY
)

"${PY}" -m gw_warp_nnods.noisy_m3_analysis \
  --config "${CFG}" --action prepare-m3-config >/dev/null
M3_CFG=$(CFG_PATH="${CFG}" "${PY}" - <<'PY'
import os

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.noisy_m3_analysis import noisy_m3_member_config_path
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
print(noisy_m3_member_config_path(cfg))
PY
)

UPSTREAM_RAW=$(sbatch --parsable \
  cluster/slurm_publication_upstream.sbatch "${M3_CFG}")
UPSTREAM_JOB=${UPSTREAM_RAW%%;*}
SELECTION_VALIDATE_RAW=$(sbatch --parsable \
  --dependency="afterok:${UPSTREAM_JOB}" \
  cluster/slurm_publication_selection_validate.sbatch "${M3_CFG}")
SELECTION_VALIDATE_JOB=${SELECTION_VALIDATE_RAW%%;*}
NESTED_PREP_RAW=$(sbatch --parsable \
  --dependency="afterok:${SELECTION_VALIDATE_JOB}" \
  cluster/slurm_nested_prepare.sbatch "${M3_CFG}")
NESTED_PREP_JOB=${NESTED_PREP_RAW%%;*}
M3_RAW=$(sbatch --parsable \
  --dependency="afterok:${NESTED_PREP_JOB}" \
  --array="0-0%1" \
  cluster/slurm_nested_array.sbatch "${M3_CFG}")
M3_JOB=${M3_RAW%%;*}
ANALYZE_RAW=$(sbatch --parsable \
  --dependency="afterok:${M3_JOB}" \
  cluster/slurm_noisy_m3_analyze.sbatch "${CFG}")
ANALYZE_JOB=${ANALYZE_RAW%%;*}

echo "Submitted budget-gated formal noisy M3 DAG: upstream=${UPSTREAM_JOB}, M3-only selection-validate=${SELECTION_VALIDATE_JOB}, nested-prepare=${NESTED_PREP_JOB}, M3=${M3_JOB}[0], analyze=${ANALYZE_JOB}"
echo "The base registry still contains ${MODEL_COUNT} H0-H3 models; this member validates and runs only M3 posterior recovery."
echo "No cross-model evidence or Bayes factor is authorized by the M3-only selection gate."
echo "No selection prepare/shard/finalize, H0-H2, coordinate refinement, systematics, native, robustness, or paper-assembly jobs were submitted."
echo "Inspect gw_warp_outputs/noisy_M3_analysis/noisy_M3_analysis_status.json after analysis job ${ANALYZE_JOB}."
