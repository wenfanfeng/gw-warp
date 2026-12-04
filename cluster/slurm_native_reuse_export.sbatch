#!/usr/bin/env bash
# Old-cluster export only: validate and copy completed native products.
# Use partition-default memory; this site rejects explicit memory requests.
#SBATCH --job-name=gw-native-export
#SBATCH --account=hpc1806187115
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --chdir=/path/to/pku-workspace/gw_warp
#SBATCH --output=logs/native_export_%j.out
#SBATCH --error=logs/native_export_%j.err

set -euo pipefail
CFG=${1:-configs/publication_cluster.yaml}
BUNDLE=${2:-/path/to/pku-workspace/native_reuse_bundle}
PROJECT_DIR=${GW_WARP_PROJECT_DIR:-/path/to/pku-workspace/gw_warp}
PY=${GW_WARP_PYTHON:-/path/to/pku-workspace/.conda/envs/gwspace_new/bin/python}
OPTIONS=()
if [[ $# -gt 3 || ( $# -eq 3 && "$3" != --hardlink ) ]]; then
  echo "Usage: sbatch cluster/slurm_native_reuse_export.sbatch [CONFIG] [NEW_BUNDLE_DIR] [--hardlink]" >&2
  exit 2
fi
[[ $# -lt 3 ]] || OPTIONS+=(--hardlink)
cd "${PROJECT_DIR}"
if [[ -e "${BUNDLE}" || -L "${BUNDLE}" ]]; then
  echo "Keep the existing bundle intact; choose a new destination: ${BUNDLE}" >&2
  exit 2
fi
unset GW_WARP_CATALOGUE_SOURCE
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

srun --cpu-bind=cores "${PY}" -u -m gw_warp_nnods.native_reuse export \
  --config "${CFG}" --catalogue-source lisa_f3_native \
  --bundle "${BUNDLE}" "${OPTIONS[@]}"
echo "Native export and checksum verification finished. No numerical stages were run."
