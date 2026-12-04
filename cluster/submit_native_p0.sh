#!/usr/bin/env bash
set -euo pipefail
CFG=${1:?Usage: bash cluster/submit_native_p0.sh CONFIG [--from STAGE]}
shift
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
PY=${GW_WARP_PYTHON:-python}
unset SBATCH_MEM_PER_NODE SBATCH_MEM_PER_CPU SBATCH_MEM_PER_GPU
unset GW_WARP_MEM GW_WARP_ANALYSIS_MEM GW_WARP_CATALOGUE_SOURCE
exec "${PY}" -m gw_warp_nnods.native_p0 submit --config "${CFG}" "$@"
