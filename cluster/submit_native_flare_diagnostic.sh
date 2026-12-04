#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
SOURCE=${2:-lisa_f3_native}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}

cd "${PROJECT_DIR}"
mkdir -p logs

EXPORT="ALL,GW_WARP_CATALOGUE_SOURCE=${SOURCE}"
JOB_RAW=$(sbatch --parsable --export="${EXPORT}" \
  cluster/slurm_native_flare_diagnostic.sbatch "${CFG}")
JOB_ID=${JOB_RAW%%;*}

echo "Submitted analysis-only native flare diagnostic: ${JOB_ID}"
echo "Reuses intrinsic.parquet, detected_with_errors.parquet, the formal likelihood payload, and completed native nested samples."
echo "Does not submit Fisher, selection prepare/shards/finalize/validate, pilot, or nested sampling."
