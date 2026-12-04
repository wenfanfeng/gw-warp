#!/usr/bin/env bash
# Memory follows the partition/account policy. No explicit memory request.
set -euo pipefail
PY=${1:?Python executable required}
CFG=${2:?P0 configuration required}
STAGE=${3:?P0 stage required}
PROJECT_DIR=${4:?Project directory required; Slurm runs a spooled copy of this script}
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset GW_WARP_CATALOGUE_SOURCE
echo "Native P0 stage=${STAGE}; host=$(hostname); CPUs=${SLURM_CPUS_PER_TASK:-unset}; $(date -Is)"
exec "${PY}" -u -m gw_warp_nnods.native_p0 run --config "${CFG}" --stage "${STAGE}"
