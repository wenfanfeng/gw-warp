#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
SOURCE=${2:-lisa_f3_native}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}

cd "${PROJECT_DIR}"
mkdir -p logs

EXPORT="ALL,GW_WARP_CATALOGUE_SOURCE=${SOURCE}"
JOB_RAW=$(sbatch --parsable --export="${EXPORT}" \
  cluster/slurm_native_vertical_mixture_diagnostic.sbatch "${CFG}")
JOB_ID=${JOB_RAW%%;*}

echo "Submitted native vertical-mixture diagnostic: ${JOB_ID}"
echo "Reuses existing catalogue and v5/v1 diagnostics; does not rerun selection, pilot, or nested sampling."
