#!/usr/bin/env bash

set -euo pipefail

BASE_CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}

cd "${PROJECT_DIR}"
mkdir -p logs

ANALYZE_RAW=$(sbatch --parsable \
  cluster/slurm_asimov_analyze.sbatch "${BASE_CFG}")
ANALYZE_JOB=${ANALYZE_RAW%%;*}

echo "Submitted Asimov analysis-only job ${ANALYZE_JOB}."
echo "This job reuses the existing Fisher, selection, and nested products; it does not submit any expensive upstream work."
echo "Inspect logs/gw_warp_asimov_analyze_${ANALYZE_JOB}.out and gw_warp_outputs/asimov_hierarchical_closure/asimov_closure_status.json."
