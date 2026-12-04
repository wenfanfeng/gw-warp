#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
DECISION_THRESHOLD_LOGB=${2:-5.0}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1

"${PY}" -m gw_warp_nnods.selection_evidence_decision \
  --config "${CFG}" \
  --decision-threshold-logb "${DECISION_THRESHOLD_LOGB}"

echo "Wrote the diagnostic-only selection evidence decision audit."
echo "No SLURM job, selection shard, validation, or nested run was submitted."
echo "Inspect gw_warp_outputs/selection/selection_evidence_decision_audit.csv."
