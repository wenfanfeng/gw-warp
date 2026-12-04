#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
SOURCE=${2:-lisa_f3_native}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

cd "${PROJECT_DIR}"
mkdir -p logs
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1
export GW_WARP_CATALOGUE_SOURCE="${SOURCE}"

mapfile -t MODELS < <(
  "${PY}" -m gw_warp_nnods.model_registry \
    --config "${CFG}" --catalogue-source "${SOURCE}"
)
if (( ${#MODELS[@]} != 1 )) || [[ ${MODELS[0]} != native_twisted_warp_flare ]]; then
  echo "Native run requires exactly native_twisted_warp_flare; found: ${MODELS[*]}" >&2
  exit 2
fi

read -r PARENT_SHARDS MAX_CONCURRENT_SHARDS < <(
  CFG_PATH="${CFG}" SOURCE_NAME="${SOURCE}" "${PY}" - <<'PY'
import os
from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.model_registry import inference_case
from gw_warp_nnods.selection_dataset import selection_dataset_config
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(
    load_config(os.environ["CFG_PATH"]), os.environ["SOURCE_NAME"]
)
if inference_case(cfg) != "native":
    raise RuntimeError("Selected catalogue is not configured as a native case.")
if cfg["catalogue"]["spatial_mode"] != "preserve_input":
    raise RuntimeError("Native source must use spatial_mode: preserve_input.")
storage = selection_dataset_config(cfg)
print(storage["parent_shards"], storage["max_concurrent_shards"])
PY
)
SELECTION_ARRAY_SPEC="0-$((PARENT_SHARDS - 1))%${MAX_CONCURRENT_SHARDS}"
EXPORT="ALL,GW_WARP_CATALOGUE_SOURCE=${SOURCE}"

UPSTREAM_RAW=$(sbatch --parsable --export="${EXPORT}" \
  cluster/slurm_publication_upstream.sbatch "${CFG}")
UPSTREAM_JOB=${UPSTREAM_RAW%%;*}
SELECTION_PREP_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${UPSTREAM_JOB}" \
  cluster/slurm_publication_selection_prepare.sbatch "${CFG}")
SELECTION_PREP_JOB=${SELECTION_PREP_RAW%%;*}
SELECTION_SHARDS_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${SELECTION_PREP_JOB}" \
  --array="${SELECTION_ARRAY_SPEC}" \
  cluster/slurm_publication_selection_shard.sbatch "${CFG}")
SELECTION_SHARDS_JOB=${SELECTION_SHARDS_RAW%%;*}
SELECTION_FINALIZE_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${SELECTION_SHARDS_JOB}" \
  cluster/slurm_publication_selection_finalize.sbatch "${CFG}")
SELECTION_FINALIZE_JOB=${SELECTION_FINALIZE_RAW%%;*}
PILOT_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${SELECTION_FINALIZE_JOB}" \
  cluster/slurm_native_selection_pilot.sbatch "${CFG}")
PILOT_JOB=${PILOT_RAW%%;*}
SELECTION_VALIDATE_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${PILOT_JOB}" \
  cluster/slurm_publication_selection_validate.sbatch "${CFG}")
SELECTION_VALIDATE_JOB=${SELECTION_VALIDATE_RAW%%;*}
PREP_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${SELECTION_VALIDATE_JOB}" \
  cluster/slurm_nested_prepare.sbatch "${CFG}")
PREP_JOB=${PREP_RAW%%;*}
NESTED_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${PREP_JOB}" --array="0-0" \
  cluster/slurm_nested_array.sbatch "${CFG}")
NESTED_JOB=${NESTED_RAW%%;*}
COMBINE_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${NESTED_JOB}" \
  cluster/slurm_nested_combine.sbatch "${CFG}")
COMBINE_JOB=${COMBINE_RAW%%;*}
ANALYSIS_RAW=$(sbatch --parsable --export="${EXPORT}" \
  --dependency="afterok:${COMBINE_JOB}" \
  cluster/slurm_native_analysis.sbatch "${CFG}")
ANALYSIS_JOB=${ANALYSIS_RAW%%;*}

echo "Submitted native recovery DAG: source=${SOURCE}, upstream=${UPSTREAM_JOB}, selection-prepare=${SELECTION_PREP_JOB}, selection-shards=${SELECTION_SHARDS_JOB}[${SELECTION_ARRAY_SPEC}], selection-finalize=${SELECTION_FINALIZE_JOB}, selection-aware-pilot=${PILOT_JOB}, selection-validate=${SELECTION_VALIDATE_JOB}, nested-prepare=${PREP_JOB}, native-8D=${NESTED_JOB}[0], combine=${COMBINE_JOB}, analysis=${ANALYSIS_JOB}"
echo "This standalone native stress test is not part of the H0--H3 model comparison."
