#!/usr/bin/env bash

set -euo pipefail

BASE_CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

cd "${PROJECT_DIR}"
mkdir -p logs
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1

ASIMOV_CFG=$("${PY}" -m gw_warp_nnods.asimov_closure \
  --config "${BASE_CFG}" --action prepare)
read -r PARENT_SHARDS MAX_CONCURRENT_SHARDS < <(
  CFG_PATH="${ASIMOV_CFG}" "${PY}" - <<'PY'
import os
from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.selection_dataset import selection_dataset_config
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
storage = selection_dataset_config(cfg)
if not storage["enabled"]:
    raise RuntimeError("Asimov closure requires partitioned selection storage.")
print(storage["parent_shards"], storage["max_concurrent_shards"])
PY
)
SELECTION_ARRAY_SPEC="0-$((PARENT_SHARDS - 1))%${MAX_CONCURRENT_SHARDS}"

UPSTREAM_RAW=$(sbatch --parsable cluster/slurm_asimov_upstream.sbatch "${ASIMOV_CFG}")
UPSTREAM_JOB=${UPSTREAM_RAW%%;*}
SELECTION_PREP_RAW=$(sbatch --parsable --dependency="afterok:${UPSTREAM_JOB}" \
  cluster/slurm_publication_selection_prepare.sbatch "${ASIMOV_CFG}")
SELECTION_PREP_JOB=${SELECTION_PREP_RAW%%;*}
SELECTION_SHARDS_RAW=$(sbatch --parsable \
  --dependency="afterok:${SELECTION_PREP_JOB}" \
  --array="${SELECTION_ARRAY_SPEC}" \
  cluster/slurm_publication_selection_shard.sbatch "${ASIMOV_CFG}")
SELECTION_SHARDS_JOB=${SELECTION_SHARDS_RAW%%;*}
SELECTION_FINALIZE_RAW=$(sbatch --parsable \
  --dependency="afterok:${SELECTION_SHARDS_JOB}" \
  cluster/slurm_publication_selection_finalize.sbatch "${ASIMOV_CFG}")
SELECTION_FINALIZE_JOB=${SELECTION_FINALIZE_RAW%%;*}
SELECTION_VALIDATE_RAW=$(sbatch --parsable \
  --dependency="afterok:${SELECTION_FINALIZE_JOB}" \
  cluster/slurm_publication_selection_validate.sbatch "${ASIMOV_CFG}")
SELECTION_VALIDATE_JOB=${SELECTION_VALIDATE_RAW%%;*}
NESTED_PREP_RAW=$(sbatch --parsable \
  --dependency="afterok:${SELECTION_VALIDATE_JOB}" \
  cluster/slurm_nested_prepare.sbatch "${ASIMOV_CFG}")
NESTED_PREP_JOB=${NESTED_PREP_RAW%%;*}
NESTED_RAW=$(sbatch --parsable --dependency="afterok:${NESTED_PREP_JOB}" \
  --array="0-0%1" cluster/slurm_nested_array.sbatch "${ASIMOV_CFG}")
NESTED_JOB=${NESTED_RAW%%;*}
NESTED_COMBINE_RAW=$(sbatch --parsable --dependency="afterok:${NESTED_JOB}" \
  cluster/slurm_nested_combine.sbatch "${ASIMOV_CFG}")
NESTED_COMBINE_JOB=${NESTED_COMBINE_RAW%%;*}
ANALYZE_RAW=$(sbatch --parsable --dependency="afterok:${NESTED_COMBINE_JOB}" \
  cluster/slurm_asimov_analyze.sbatch "${BASE_CFG}")
ANALYZE_JOB=${ANALYZE_RAW%%;*}

echo "Submitted one-time Noiseless Asimov hierarchical closure DAG: upstream=${UPSTREAM_JOB}, selection-prepare=${SELECTION_PREP_JOB}, selection-shards=${SELECTION_SHARDS_JOB}[${SELECTION_ARRAY_SPEC}], selection-finalize=${SELECTION_FINALIZE_JOB}, selection-validate=${SELECTION_VALIDATE_JOB}, nested-prepare=${NESTED_PREP_JOB}, M3=${NESTED_JOB}[0], analyze=${ANALYZE_JOB}"
echo "Inspect gw_warp_outputs/asimov_hierarchical_closure/asimov_closure_status.json before submitting the formal publication DAG."
