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

if ! "${PY}" -m gw_warp_nnods.asimov_closure \
  --config "${CFG}" --action require-pass >/dev/null; then
  echo "No job was submitted and no selection file was changed." >&2
  echo "Refresh only the inexpensive Asimov analysis receipt, wait for it to pass, then rerun this command:" >&2
  echo "  bash cluster/submit_asimov_analysis_only.sh ${CFG}" >&2
  exit 1
fi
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

# This is an analysis-only reuse of the already completed validation table.
# It archives the failed H0-H3 evidence audit and authorizes only the passing
# M3 within-model posterior-selection diagnostic.  No selection integral is
# recomputed here.
"${PY}" -m gw_warp_nnods.noisy_m3_analysis \
  --config "${CFG}" --action authorize-m3-selection >/dev/null

NESTED_PREP_RAW=$(sbatch --parsable \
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

echo "Reused the completed M3 selection audit without rerunning shards or validate."
echo "Submitted noisy M3 continuation: nested-prepare=${NESTED_PREP_JOB}, M3=${M3_JOB}[0], analyze=${ANALYZE_JOB}."
echo "The archived H0-H3 cross-model audit remains failed; no Bayes-factor calculation is authorized."
