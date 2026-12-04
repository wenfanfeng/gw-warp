"""Build and verify a portable code/full-data/delta-data upload set.

Uses only the Python standard library. The data ZIPs must first be exported
with python -m gw_warp_nnods.native_p0 export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tomllib
import zipfile


FROZEN = ("selection.py", "selection_dataset.py", "snr.py", "fisher.py", "quality.py", "tdi_gwspace.py", "likelihood.py")


def sha(path):
    with Path(path).open("rb") as stream:
        return stream_sha(stream)


def stream_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(8*1024**2), b""):
        digest.update(block)
    return digest.hexdigest()


def verify_shared(archive_path, manifest, *, full):
    expected = {"native_p0_shared/"+f["path"]: f for f in manifest["internal_files"]}
    if full:
        expected.update({"native_p0_shared/"+f["path"]: f for f in manifest["external_files"]})
    manifest_name = "native_p0_shared/data_manifest.json"
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate shared ZIP names")
        if set(archive.namelist()) != set(expected) | {manifest_name}:
            raise ValueError("Unexpected/missing shared ZIP members")
        if json.loads(archive.read(manifest_name)) != manifest:
            raise ValueError("Archived shared manifest differs")
        for i, (name, info) in enumerate(expected.items()):
            if archive.getinfo(name).file_size != info["bytes"]:
                raise ValueError(f"Archived size mismatch: {name}")
            with archive.open(name) as stream:
                if stream_sha(stream) != info["sha256"]:
                    raise ValueError(f"Archived checksum mismatch: {name}")
            if i % 100 == 0:
                print(f"[P0 release] verified {i+1}/{len(expected)} members in {archive_path.name}", flush=True)
    return {"pass": True, "sha256_members_verified": len(expected), "crc_checked_during_read": True}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--shared-dir", required=True)
    p.add_argument("--date", default="20261106")
    p.add_argument("--data-date", help="Date of the existing full and delta input ZIPs, if different")
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(args.shared_dir)/"data_manifest.json").read_text())
    fingerprint = hashlib.sha256()
    frozen_files = {}
    for name in FROZEN:
        raw = (root/"gw_warp_nnods"/name).read_bytes()
        fingerprint.update(name.encode())
        fingerprint.update(raw)
        frozen_files[name] = hashlib.sha256(raw).hexdigest()
    if fingerprint.hexdigest() != manifest["selection_implementation_fingerprint"]:
        raise ValueError("Frozen selection implementation changed")
    version = tomllib.loads((root/"pyproject.toml").read_text())["project"]["version"]
    public = [line.strip() for line in (root/"PUBLIC_RELEASE_FILES.txt").read_text().splitlines()
              if line.strip() and not line.startswith("#")]
    if len(public) != len(set(public)):
        raise ValueError("Duplicate public release paths")
    code = output/f"gw_warp_native_p0_code_v{version}_{args.date}.zip"
    if code.exists():
        raise FileExistsError(f"Do not overwrite a published code archive: {code}")
    data_date = args.data_date or args.date
    full = output/f"native_p0_shared_full_{data_date}.zip"
    delta = output/f"native_p0_shared_delta_{data_date}.zip"
    input_checks = {"full": verify_shared(full, manifest, full=True),
                    "delta": verify_shared(delta, manifest, full=False)}
    prefix = f"gw_warp_native_p0_v{version}/"
    with zipfile.ZipFile(code, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name in public:
            path = root/name
            if not path.is_file() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Invalid public path: {name}")
            archive.write(path, prefix+name)
    with zipfile.ZipFile(code) as archive:
        if archive.testzip() is not None:
            raise ValueError("Code ZIP CRC failed")
        for name in public:
            if hashlib.sha256(archive.read(prefix+name)).hexdigest() != sha(root/name):
                raise ValueError(f"Code ZIP content mismatch: {name}")
    checks = {"code": {"pass": True, "files_verified": len(public)}, **input_checks}
    artifacts = [{"file": path.name, "bytes": path.stat().st_size, "sha256": sha(path)}
                 for path in (code, full, delta)]
    receipt = {"version": version, "date": args.date, "shared_data_date": data_date, "artifacts": artifacts,
               "verification": checks, "selected_count": manifest["selected_count"],
               "parent_count": manifest["parent_count"], "code_top_level": prefix,
               "shared_top_level": "native_p0_shared/", "frozen_files_sha256": frozen_files,
               "selection_implementation_fingerprint": fingerprint.hexdigest(),
               "input_manifest_sha256": sha(Path(args.shared_dir)/"data_manifest.json"),
               "scope": "ready-to-upload code and verified shared inputs; no completed new P0 inference"}
    receipt_path = output/f"native_p0_upload_manifest_{args.date}.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    sums = [f"{x['sha256']}  {x['file']}" for x in artifacts]
    sums.append(f"{sha(receipt_path)}  {receipt_path.name}")
    sums_name = "SHA256SUMS.txt" if data_date == args.date else f"SHA256SUMS_{args.date}.txt"
    (output/sums_name).write_text("\n".join(sums)+"\n", encoding="utf-8")
    print(json.dumps({"artifacts": artifacts, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
