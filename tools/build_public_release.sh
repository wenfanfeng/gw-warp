#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERSION=$(cd "${ROOT}" && python -c 'import tomllib, pathlib; print(tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"])')
OUTPUT=${1:-"${ROOT}/dist/gw_warp_public_v${VERSION}.zip"}
MANIFEST="${ROOT}/PUBLIC_RELEASE_FILES.txt"

mkdir -p "$(dirname "${OUTPUT}")"

missing=0
while IFS= read -r path; do
  [[ -z "${path}" || "${path}" == \#* ]] && continue
  if [[ ! -f "${ROOT}/${path}" ]]; then
    echo "Missing release file: ${path}" >&2
    missing=1
  fi
done < "${MANIFEST}"

if [[ "${missing}" -ne 0 ]]; then
  exit 1
fi

file_list=$(mktemp)
trap 'rm -f "${file_list}"' EXIT
sed -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' "${MANIFEST}" > "${file_list}"

rm -f "${OUTPUT}"
(
  cd "${ROOT}"
  zip -q "${OUTPUT}" -@ < "${file_list}"
)
unzip -tq "${OUTPUT}"

echo "Built ${OUTPUT}"
