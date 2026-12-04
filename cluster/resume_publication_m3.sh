#!/usr/bin/env bash

set -euo pipefail

CFG=${1:-configs/publication_cluster.yaml}
PROJECT_DIR=${PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/path/to/pku-workspace/.conda/envs/gwspace_new}
PY=${CONDA_ENV_PREFIX}/bin/python

cd "${PROJECT_DIR}"
mkdir -p logs
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONNOUSERSITE=1

"${PY}" -m gw_warp_nnods.noisy_m3_analysis \
  --config "${CFG}" --action prepare-m3-config >/dev/null
M3_CFG=$(CFG_PATH="${CFG}" "${PY}" - <<'PY'
import os

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.noisy_m3_analysis import noisy_m3_member_config_path
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
print(noisy_m3_member_config_path(cfg))
PY
)

CFG_PATH="${M3_CFG}" "${PY}" - <<'PY'
import os
from pathlib import Path

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.main import require_prepared_nested_payload
from gw_warp_nnods.model_registry import requested_models
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(load_config(os.environ["CFG_PATH"]))
if requested_models(cfg) != ["matched_static_warp_flare"]:
    raise RuntimeError("The noisy M3 resume config is not M3-only.")
require_prepared_nested_payload(cfg, Path(cfg["output_dir"]) / "nested")
PY

M3_RAW=$(sbatch --parsable --array="0-0%1" \
  cluster/slurm_nested_array.sbatch "${M3_CFG}")
M3_JOB=${M3_RAW%%;*}
ANALYZE_RAW=$(sbatch --parsable --dependency="afterok:${M3_JOB}" \
  cluster/slurm_noisy_m3_analyze.sbatch "${CFG}")
ANALYZE_JOB=${ANALYZE_RAW%%;*}

echo "Resubmitted only formal noisy M3 from its compatible checkpoint: M3=${M3_JOB}[0], analyze=${ANALYZE_JOB}"
