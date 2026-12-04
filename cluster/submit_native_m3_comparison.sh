#!/usr/bin/env bash
# Submit only NEW native M3 work against a verified, immutable native8 bundle.
# Historical filename: "comparison" does not request a Bayes-factor analysis.
# Final analysis produces this 6D model's standalone native_analysis products.
# Memory is always assigned by the partition, never by an explicit job option.
set -euo pipefail
CFG=${1:?Usage: bash cluster/submit_native_m3_comparison.sh CONFIG [pilot|validate|prepare|nested|analysis]}
FIRST_STAGE=${2:-pilot}
case "${FIRST_STAGE}" in pilot|validate|prepare|nested|analysis) ;; *) echo "Invalid start stage: ${FIRST_STAGE}" >&2; exit 2 ;; esac
PROJECT_DIR=${GW_WARP_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "${PROJECT_DIR}"
unset GW_WARP_CATALOGUE_SOURCE
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
PY=${GW_WARP_PYTHON:-python}
CFG=$("${PY}" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "${CFG}")
# Capture the Python exit status before parsing; a failing process substitution
# would otherwise leave an empty settings array without stopping under set -e.
SETTINGS_TEXT=$("${PY}" - "${CFG}" <<'PY'
import sys
from gw_warp_nnods.native_reuse import native_m3_submission_settings
from gw_warp_nnods.utils import load_config

cfg = load_config(sys.argv[1])
settings = native_m3_submission_settings(cfg)
workers = cfg["nested_sampling"]["parallel"]["workers"]
if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
    raise ValueError("Native M3 nested workers must be a positive integer.")
output = cfg["output_dir"]
if not isinstance(output, str) or not output or "\n" in output or "\r" in output:
    raise ValueError("Native M3 output_dir must be a non-empty, single-line path.")
print(output)
print(workers)
for key in ("python", "partition", "account", "qos", "time", "analysis_time"):
    print(settings[key] or "")
PY
)
SETTINGS=()
while IFS= read -r setting; do SETTINGS+=("${setting}"); done <<< "${SETTINGS_TEXT}"
if [[ ${#SETTINGS[@]} -ne 8 ]]; then
  echo "Could not read native M3 output, workers and Slurm settings." >&2
  exit 2
fi
RUN_ROOT=${SETTINGS[0]}
CPUS=${GW_WARP_CPUS:-${SETTINGS[1]}}
if [[ "${CPUS}" != "${SETTINGS[1]}" ]]; then
  echo "GW_WARP_CPUS must match configured nested workers=${SETTINGS[1]}; configure --workers before starting." >&2
  exit 2
fi
PY=${GW_WARP_PYTHON:-${SETTINGS[2]:-${PY}}}
PY=$("${PY}" -c 'import sys; print(sys.executable)')
export GW_WARP_PROJECT_DIR="${PROJECT_DIR}" GW_WARP_PYTHON="${PY}"
M3_PARTITION=${GW_WARP_PARTITION:-${SETTINGS[3]}}
M3_ACCOUNT=${GW_WARP_ACCOUNT:-${SETTINGS[4]}}
M3_QOS=${GW_WARP_QOS:-${SETTINGS[5]}}
TIME_LIMIT=${GW_WARP_TIME:-${SETTINGS[6]}}
ANALYSIS_TIME_LIMIT=${GW_WARP_ANALYSIS_TIME:-${SETTINGS[7]}}
# Old shell exports must not silently reintroduce memory requests. These are
# submission inputs only; the scheduler still defines each new allocation.
unset GW_WARP_MEM GW_WARP_ANALYSIS_MEM
unset SBATCH_MEM_PER_NODE SBATCH_MEM_PER_CPU SBATCH_MEM_PER_GPU
echo "Native M3: ${CPUS} CPUs, partition=${M3_PARTITION:-site-default}, memory=partition-default."
"${PY}" -m gw_warp_nnods.native_reuse check --config "${CFG}"
STAGES=(pilot validate prepare nested analysis)
if [[ "${FIRST_STAGE}" == nested ]] && [[ ! -f "${RUN_ROOT}/nested/likelihood_payload.npz" || ! -f "${RUN_ROOT}/nested/nested_run_manifest.json" ]]; then
  echo "M3 payload/manifest missing. Start from prepare after its own selection validation." >&2
  exit 2
fi
mkdir -p "${RUN_ROOT}/logs"
LOCK="${RUN_ROOT}/.native_m3_submit_lock"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Another submission is in progress, or a stale submit lock needs inspection: ${LOCK}" >&2
  exit 2
fi
trap 'rmdir "${LOCK}"' EXIT
JOB_LOG="${RUN_ROOT}/native_M3_jobs.tsv"

# Do not duplicate an active M3 DAG. Only explicitly requested cancellation
# may remove pending jobs whose previous dependency can never succeed.
QUEUE=$(squeue --noheader --user "$(id -un)" --format='%A %T %r')
if [[ -f "${JOB_LOG}" ]]; then
  while IFS=$'\t' read -r old_stage old_job; do
    [[ "${old_job}" =~ ^[0-9]+$ ]] || continue
    row=$(awk -v jid="${old_job}" '$1==jid {print; exit}' <<< "${QUEUE}")
    [[ -n "${row}" ]] || continue
    if [[ "${row}" == *"PENDING DependencyNeverSatisfied"* ]] && [[ "${GW_WARP_CANCEL_STALE_DEPENDENCIES:-0}" == 1 ]]; then
      scancel "${old_job}"
      echo "Cancelled this M3 DAG's unrecoverable pending job ${old_job}; it will be resubmitted."
    else
      echo "This M3 run already has an active job: ${row}" >&2
      echo "For pending DependencyNeverSatisfied jobs only, resubmit with GW_WARP_CANCEL_STALE_DEPENDENCIES=1." >&2
      exit 2
    fi
  done < "${JOB_LOG}"
fi

COMMON=(--parsable --nodes=1 --ntasks=1 --cpus-per-task="${CPUS}" --time="${TIME_LIMIT}" --chdir="${PROJECT_DIR}" --export=ALL)
[[ -z "${M3_PARTITION}" ]] || COMMON+=(--partition="${M3_PARTITION}")
[[ -z "${M3_ACCOUNT}" ]] || COMMON+=(--account="${M3_ACCOUNT}")
[[ -z "${M3_QOS}" ]] || COMMON+=(--qos="${M3_QOS}")
started=0
previous=""
for stage in "${STAGES[@]}"; do
  [[ "${stage}" != "${FIRST_STAGE}" ]] || started=1
  (( started )) || continue
  args=("${COMMON[@]}" --job-name="gw-native-M3-${stage}" --output="${RUN_ROOT}/logs/native_M3_${stage}_%j.out" --error="${RUN_ROOT}/logs/native_M3_${stage}_%j.err")
  [[ -z "${previous}" ]] || args+=(--dependency="afterok:${previous}")
  if [[ "${stage}" == analysis ]]; then
    args+=(--cpus-per-task=1 --time="${ANALYSIS_TIME_LIMIT}")
  fi
  reply=$(sbatch "${args[@]}" cluster/slurm_native_m3_comparison.sbatch "${CFG}" "${stage}")
  job=${reply%%;*}
  if [[ ! "${job}" =~ ^[0-9]+$ ]]; then
    echo "Unrecognized sbatch response for ${stage}: ${reply}; inspect the queue before resubmitting." >&2
    exit 2
  fi
  printf '%s\t%s\n' "${stage}" "${job}" >> "${JOB_LOG}"
  echo "Submitted native M3 ${stage}: ${job}"
  previous=${job}
done
echo "Only native M3 was submitted. Native8, Fisher and selection shards remain unchanged."
echo "Job IDs: ${JOB_LOG}"
