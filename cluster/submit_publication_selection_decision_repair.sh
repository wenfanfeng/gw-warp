#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
DECISION_THRESHOLD_LOGB=${2:-5.0}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}

cd "${PROJECT_DIR}"
mkdir -p logs

RAW=$(sbatch --parsable \
  cluster/slurm_publication_selection_decision_repair.sbatch \
  "${CFG}" "${DECISION_THRESHOLD_LOGB}")
JOB=${RAW%%;*}

echo "Submitted low-cost analytic node-half repair and decision gate: ${JOB}."
echo "This does not rerun selection shards or the 35-hour validate calculation."
echo "After it succeeds, submit H0-H2 with:"
echo "  bash cluster/submit_publication_remaining_models.sh ${CFG} 3"
