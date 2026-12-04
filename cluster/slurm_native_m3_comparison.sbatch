#!/usr/bin/env bash
# Site-neutral worker. Resources, partition, account and Python come from the
# launcher/configuration, not the old cluster's module names or absolute paths.
# The partition supplies memory for every stage, including final analysis.
set -euo pipefail

CFG=${1:?Pass the generated native M3 configuration.}
STAGE=${2:?Pass pilot, validate, prepare, nested or analysis.}
PROJECT_DIR=${GW_WARP_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${GW_WARP_PYTHON:-python}
cd "${PROJECT_DIR}"
unset GW_WARP_CATALOGUE_SOURCE
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/gw-warp-mpl-${SLURM_JOB_ID:-local}"
mkdir -p "${MPLCONFIGDIR}"

"${PY}" -m gw_warp_nnods.native_reuse check --config "${CFG}"
case "${STAGE}" in
  pilot)
    srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage nested_pilot ;;
  validate)
    srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage selection_validate ;;
  prepare)
    srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage nested_prepare ;;
  nested)
    srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage nested_model --model matched_static_warp_flare
    "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage nested_combine ;;
  analysis)
    srun --cpu-bind=cores "${PY}" -m gw_warp_nnods.main --config "${CFG}" --stage native_analysis ;;
  *) echo "Unsupported stage ${STAGE}; upstream and shards are never allowed." >&2; exit 2 ;;
esac
