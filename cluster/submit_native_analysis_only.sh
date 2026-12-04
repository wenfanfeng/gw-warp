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

CFG_PATH="${CFG}" SOURCE_NAME="${SOURCE}" "${PY}" - <<'PY'
import os
from pathlib import Path

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.utils import load_config

cfg = resolve_catalogue_source(
    load_config(os.environ["CFG_PATH"]), os.environ["SOURCE_NAME"]
)
root = Path(cfg["output_dir"])
required = [
    root / "nested" / "nested_samples_native_twisted_warp_flare.csv",
    root / "nested" / "nested_summary_native_twisted_warp_flare.json",
    root / "native_flare_diagnostic" / "native_flare_diagnostic_status.json",
    root / "native_flare_diagnostic" / "native_flare_population_layers.csv",
    root / "native_vertical_mixture_diagnostic" / "native_vertical_mixture_status.json",
    root / "native_age_provenance_diagnostic" / "native_age_provenance_status.json",
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError(
        "Native effective-morphology analysis is missing completed inputs:\n- "
        + "\n- ".join(missing)
    )
print(f"Validated analysis-only native inputs under {root}")
PY

EXPORT="ALL,GW_WARP_CATALOGUE_SOURCE=${SOURCE}"
JOB_RAW=$(sbatch --parsable --export="${EXPORT}" \
  cluster/slurm_native_analysis.sbatch "${CFG}")
JOB_ID=${JOB_RAW%%;*}

echo "Submitted native effective-morphology analysis-only job: ${JOB_ID}"
echo "Reuses completed nested, flare, mixture, and age-provenance products."
echo "Does not submit Fisher, selection, pilot, or nested sampling."
