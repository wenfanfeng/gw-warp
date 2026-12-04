#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}

cd "${PROJECT_DIR}"
mkdir -p logs
unset SBATCH_MEM_PER_NODE SBATCH_MEM_PER_CPU SBATCH_MEM_PER_GPU

RAW=$(sbatch --parsable cluster/slurm_final_paperfigs.sbatch "${CFG}")
JOB=${RAW%%;*}
echo "Submitted plot-only job ${JOB}: 3 Main, 8 Extended Data, 4 Supplementary figures, precision tables and Source Data. Completed scientific gates are required; missing inputs never trigger inference."
