"""Content-verified transfer of completed native inputs, never a recompute tool.

The seven selection-fingerprinted sources match the frozen v0.26.2 snapshot.
Their implementation fingerprint and each Parquet checksum survive relocation.
Only fresh, isolated M3 configuration/links are created on the destination.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from importlib import metadata
from dataclasses import replace
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import zipfile

import pandas as pd
import yaml

from .catalogue import (
    EMBEDDING_SCHEMA_VERSION,
    __CATALOGUE_PATCH_VERSION__,
    _segmented_collection_files,
    catalogue_cache_is_current,
    catalogue_input_fingerprint,
    embedding_cache_is_current,
    embedding_config_fingerprint,
    resolve_catalogue_source,
)
from .fisher import fisher_config_fingerprint
from .model_registry import NATIVE_M3_MODEL, NATIVE_RECOVERY_MODEL, requested_models
from .selection import (
    selection_coarse_config_fingerprint,
    selection_full_config_fingerprint,
)
from .selection_dataset import SelectionDataset, _implementation_fingerprint
from .utils import load_config

BUNDLE_VERSION = "native-reuse-bundle-v1"
UPSTREAM_FILES = ("intrinsic.parquet", "embedded.parquet", "detected_with_errors.parquet")
REFERENCE_FILES = (
    "nested/nested_run_manifest.json",
    "nested/likelihood_payload.npz",
    f"nested/nested_summary_{NATIVE_RECOVERY_MODEL}.json",
    f"nested/nested_samples_{NATIVE_RECOVERY_MODEL}.csv",
    f"nested/posterior_summary_{NATIVE_RECOVERY_MODEL}.csv",
    "selection/selection_convergence.json",
)
NATIVE_WARP_EMBEDDING_LABEL = "native_input_nonparametric_midplane"
NATIVE_FLARE_EMBEDDING_LABEL = "native_input_nonparametric_scale"


def native_embedding_cache_is_current(frame, cfg):
    """Check the exact native labels written by ``embed_catalogue``.

    The producer replaces the configured controlled-injection labels when it
    preserves native XYZ. Passing no labels to the generic checker instead
    hashes Uppal defaults, incorrectly rejecting a genuine native cache. Keep
    this correction local to reuse: never restamp data or alter the frozen
    catalogue/selection implementation, science contract or bundle version.
    """
    mode = str((cfg.get("catalogue", {}) or {}).get("spatial_mode", "")).lower()
    if mode not in {"preserve_input", "native", "native_input"}:
        return False
    return embedding_cache_is_current(
        frame,
        cfg,
        warp_model_name=NATIVE_WARP_EMBEDDING_LABEL,
        flare_model_name=NATIVE_FLARE_EMBEDDING_LABEL,
    )


def require_native_input_caches(intrinsic, embedded, cfg):
    """Validate both caches without writes; retain useful failure diagnostics."""
    intrinsic_ok = catalogue_cache_is_current(intrinsic, cfg)
    embedded_ok = native_embedding_cache_is_current(embedded, cfg)
    if intrinsic_ok and embedded_ok:
        return

    columns = (
        "catalogue_loader_version", "catalogue_source_fingerprint",
        "embedding_schema_version", "embedding_config_fingerprint",
        "embedding_mode", "warp_model", "flare_model",
    )
    details = {
        "intrinsic_cache_current": intrinsic_ok,
        "embedded_cache_current": embedded_ok,
        "expected_catalogue_loader_version": __CATALOGUE_PATCH_VERSION__,
        "expected_catalogue_source_fingerprint": catalogue_input_fingerprint(cfg),
        "expected_embedding_schema_version": EMBEDDING_SCHEMA_VERSION,
        "expected_native_embedding_fingerprint": embedding_config_fingerprint(
            cfg, NATIVE_WARP_EMBEDDING_LABEL, NATIVE_FLARE_EMBEDDING_LABEL
        ),
    }
    for name, frame in (("intrinsic", intrinsic), ("embedded", embedded)):
        details[name] = {
            column: sorted(map(str, pd.unique(frame[column].dropna())))
            if column in frame else None
            for column in columns
        }
    raise ValueError(
        "Native input-cache provenance mismatch; no files were rewritten. "
        "Check the original native config/raw collection before retrying; "
        "do not rebuild or restamp caches automatically. Details: "
        + json.dumps(details, sort_keys=True)
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_member(root, name):
    relative = PurePosixPath(str(name))
    if relative.is_absolute() or ".." in relative.parts or "\\" in str(name):
        raise ValueError(f"Unsafe bundle path: {name!r}")
    path = Path(root).joinpath(*relative.parts)
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"Bundle path escapes its root: {name!r}")
    return path


def _native_contract(cfg):
    """Science-only contract: paths, model choice and worker counts may move."""
    catalogue = copy.deepcopy(cfg["catalogue"])
    for key in ("input_directory", "sources", "source_name", "active_source", "output_dir"):
        catalogue.pop(key, None)
    selection = copy.deepcopy(cfg.get("selection", {}))
    for key in ("injection_pool_path", "validation", "compute_pool_if_missing", "rebuild"):
        selection.pop(key, None)
    scientific = {
        "random_seed": cfg.get("random_seed"),
        "catalogue": catalogue,
        "spatial_model": cfg.get("spatial_model"),
        "observing": cfg.get("observing"),
        "fisher": cfg.get("fisher"),
        "inference": cfg.get("inference"),
        "selection": selection,
        "model_priors": cfg.get("nested_sampling", {}).get("model_priors"),
        "likelihood_cache": {
            key: value for key, value in cfg.get("nested_sampling", {}).get("likelihood_cache", {}).items()
            if key not in {"path", "enabled", "rebuild"}
        },
    }
    return {
        "science_sha256": hashlib.sha256(
            json.dumps(scientific, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "catalogue_input_fingerprint": catalogue_input_fingerprint(cfg),
        "embedding_config_fingerprint": embedding_config_fingerprint(cfg),
        "fisher_config_fingerprint": fisher_config_fingerprint(cfg),
        "selection_full_config_fingerprint": selection_full_config_fingerprint(cfg),
        "selection_coarse_config_fingerprint": selection_coarse_config_fingerprint(cfg),
        "selection_implementation_fingerprint": _implementation_fingerprint(),
    }


def _require_native8(cfg):
    if cfg.get("publication", {}).get("case") != "native" or requested_models(cfg) != [NATIVE_RECOVERY_MODEL]:
        raise ValueError("Export only the original native 8D case, never controlled M3.")
    if cfg["catalogue"].get("spatial_mode") != "preserve_input":
        raise ValueError("Native inputs must preserve the original XYZ coordinates.")
    if cfg["catalogue"].get("disk_selection", {}).get("abs_Z_max_kpc") is not None:
        raise ValueError("The native reuse catalogue must not apply an extra vertical cut.")
    if cfg["catalogue"].get("format") != "pandas_hdf_collection":
        raise ValueError("This transfer recipe requires the complete segmented HDF catalogue.")


def inventory(cfg):
    """Fail closed and list exactly what a minimally complete bundle needs."""
    from .main import require_current_fisher_catalogue
    from .nested import _completed_model_summary, _require_selection_validation

    _require_native8(cfg)
    root = Path(cfg["output_dir"])
    intrinsic = pd.read_parquet(root / "intrinsic.parquet")
    embedded = pd.read_parquet(root / "embedded.parquet")
    if not {"source_id", "R_original_kpc"}.issubset(intrinsic.columns):
        raise ValueError("Frozen native intrinsic data lack the already-prepared source IDs/radii.")
    require_native_input_caches(intrinsic, embedded, cfg)
    require_current_fisher_catalogue(root / "detected_with_errors.parquet", cfg)
    _require_selection_validation(cfg)
    manifest = json.loads((root / REFERENCE_FILES[0]).read_text())
    signature = manifest.get("model_run_signatures", {}).get(NATIVE_RECOVERY_MODEL)
    if not signature:
        raise ValueError("Native8 manifest lacks its completed model signature.")
    result = _completed_model_summary(root / "nested", NATIVE_RECOVERY_MODEL, signature)
    if not result or not result.get("scientific_valid") or not result.get("selection_used_in_likelihood"):
        raise ValueError("The reference native8 posterior is missing or not scientifically valid.")
    dataset = SelectionDataset.from_config(cfg)
    pairs = []
    for path in _segmented_collection_files(cfg["catalogue"]):
        pairs.append((path, f"raw/LISA_f3_fiducial/{path.name}"))
    for name in (*UPSTREAM_FILES, *REFERENCE_FILES):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        pairs.append((path, f"products/native8/{name}"))
    dataset_relative = f"products/native8/selection/injection_pool/{dataset.root.name}"
    for path in sorted(dataset.root.rglob("*")):
        if path.is_file():
            if path.is_symlink():
                raise ValueError(f"Selection transfer requires regular files, not symlinks: {path}")
            pairs.append((path, f"{dataset_relative}/{path.relative_to(dataset.root).as_posix()}"))
    for part in dataset.manifest["parts"]:
        for kind in ("summary", "audit"):
            meta = part[kind]
            path = _safe_member(dataset.root, meta["path"])
            if not path.is_file() or path.stat().st_size != int(meta["size_bytes"]):
                raise ValueError(f"Missing or truncated selection {kind}: {path}")
    destinations = [target for _, target in pairs]
    if len(destinations) != len(set(destinations)):
        raise ValueError("Transfer inventory contains duplicate destination names.")
    return pairs, dataset_relative


def export_bundle(cfg, destination, *, hardlink=False):
    pairs, dataset_relative = inventory(cfg)
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Keep existing data intact; choose a new bundle directory: {destination}")
    destination.mkdir(parents=True)
    records = []
    for source, name in pairs:
        target = _safe_member(destination, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if hardlink:
            os.link(source, target)
        else:
            shutil.copy2(source, target)
        records.append({"path": name, "size_bytes": target.stat().st_size, "sha256": sha256(target)})
    frozen = copy.deepcopy(cfg)
    frozen["catalogue"].pop("sources", None)
    frozen["catalogue"].pop("active_source", None)
    config_path = destination / "source_config.yaml"
    config_path.write_text(yaml.safe_dump(frozen, sort_keys=False), encoding="utf-8")
    records.append({"path": config_path.name, "size_bytes": config_path.stat().st_size, "sha256": sha256(config_path)})
    versions = {}
    for name in ("numpy", "scipy", "pandas", "pyarrow", "dynesty", "numba", "gwspace"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    receipt = {
        "version": BUNDLE_VERSION,
        "reference_model": NATIVE_RECOVERY_MODEL,
        "source_output_dir": str(Path(cfg["output_dir"]).resolve()),
        "selection_dataset_relative": dataset_relative,
        "native_contract": _native_contract(cfg),
        "python_version": sys.version,
        "source_dependency_versions": versions,
        "files": records,
        "total_bytes": sum(row["size_bytes"] for row in records),
        "checkpoints_included": False,
        "native8_recompute_authorized": False,
        "m3_selection_gate_inherited": False,
    }
    (destination / "transfer_manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    verify_bundle(destination, full=True)
    return receipt


def bundle_footprint(bundle):
    """Inspect transfer sizes/NPZ metadata without loading numerical arrays.

    This is resource planning only, not a substitute for checksum verification
    or a prediction of worker/validation peak RAM. File sizes are logical bytes;
    hardlinks and filesystem compression can change physical disk allocation.
    """
    bundle = Path(bundle).expanduser().resolve()
    receipt = json.loads((bundle / "transfer_manifest.json").read_text())
    if receipt.get("version") != BUNDLE_VERSION or receipt.get("reference_model") != NATIVE_RECOVERY_MODEL:
        raise ValueError("Wrong or obsolete native reuse bundle.")
    groups = {}
    seen = set()
    for row in receipt["files"]:
        name = row["path"]
        if name in seen:
            raise ValueError(f"Duplicate bundle inventory entry: {name}")
        seen.add(name)
        path = _safe_member(bundle, name)
        if not path.is_file() or path.is_symlink() or path.stat().st_size != row["size_bytes"]:
            raise ValueError(f"Missing, linked or truncated bundle file: {path}")
        if name.startswith("raw/"):
            group = "raw_catalogue"
        elif name.startswith("products/native8/selection/injection_pool/"):
            group = "selection_dataset"
        elif name == "products/native8/nested/likelihood_payload.npz":
            group = "likelihood_payload"
        else:
            group = "catalogues_and_reference_metadata"
        groups[group] = groups.get(group, 0) + path.stat().st_size
    # The receipt itself is intentionally not in its own file inventory.
    groups["transfer_receipt"] = (bundle / "transfer_manifest.json").stat().st_size
    payload_name = "products/native8/nested/likelihood_payload.npz"
    if payload_name not in seen:
        raise ValueError("Bundle inventory omits the likelihood payload.")
    payload_path = _safe_member(bundle, payload_name)
    with zipfile.ZipFile(payload_path) as archive:
        members = {}
        for entry in archive.infolist():
            if entry.filename.endswith(".npy"):
                if entry.filename in members:
                    raise ValueError(f"Duplicate payload array member: {entry.filename}")
                members[entry.filename] = entry.file_size
    return {
        "bundle": str(bundle),
        "file_count": len(seen) + 1,
        "logical_bytes": sum(groups.values()),
        "logical_GiB": round(sum(groups.values()) / 2**30, 3),
        "group_bytes": groups,
        "group_GiB": {name: round(size / 2**30, 3) for name, size in groups.items()},
        "payload_npz_uncompressed_member_bytes": sum(members.values()),
        "payload_npz_uncompressed_member_GiB": round(sum(members.values()) / 2**30, 3),
        "payload_npz_largest_members_GiB": {
            name: round(size / 2**30, 3)
            for name, size in sorted(members.items(), key=lambda item: item[1], reverse=True)[:10]
        },
        "numerical_arrays_loaded": False,
        "checksums_verified": False,
        "scientific_authorization_granted": False,
        "peak_RAM_estimated": False,
        "memory_note": "Uncompressed NPY sizes include small headers; worker temporaries, DataFrames and validation replicas are additional. Do not multiply compressed disk bytes by a fixed factor to request RAM.",
    }


def verify_bundle(bundle, *, full=True):
    bundle = Path(bundle).expanduser().resolve()
    path = bundle / "transfer_manifest.json"
    receipt = json.loads(path.read_text())
    if receipt.get("version") != BUNDLE_VERSION or receipt.get("reference_model") != NATIVE_RECOVERY_MODEL:
        raise ValueError("Wrong or obsolete native reuse bundle.")
    seen = set()
    indexed = {}
    for row in receipt["files"]:
        name = row["path"]
        if name in seen:
            raise ValueError(f"Duplicate bundle inventory entry: {name}")
        seen.add(name)
        indexed[name] = row
        target = _safe_member(bundle, name)
        if not target.is_file() or target.is_symlink() or target.stat().st_size != row["size_bytes"]:
            raise ValueError(f"Missing, linked or truncated bundle file: {target}")
        # Routine job preflight always checks all small metadata, raw HDFs and
        # reference tables. Configure/export additionally hash every Parquet.
        if full or target.suffix not in {".parquet", ".npz"}:
            if sha256(target) != row["sha256"]:
                raise ValueError(f"Transfer checksum failed: {target}")
    required = {"source_config.yaml", *(f"products/native8/{name}" for name in (*UPSTREAM_FILES, *REFERENCE_FILES))}
    if not required.issubset(seen) or not any(name.startswith("raw/LISA_f3_fiducial/") for name in seen):
        raise ValueError("Bundle inventory omits required raw or native reference products.")
    dataset_root = _safe_member(bundle, receipt["selection_dataset_relative"])
    final_manifest = dataset_root / "manifest.json"
    if (dataset_root / "_SUCCESS").read_text().strip() != sha256(final_manifest):
        raise ValueError("Selection _SUCCESS does not match its immutable manifest.")
    dataset = json.loads(final_manifest.read_text())
    for part in dataset["parts"]:
        for kind in ("summary", "audit"):
            record = part[kind]
            member = _safe_member(dataset_root, record["path"])
            relative = member.relative_to(bundle).as_posix()
            if relative not in seen:
                raise ValueError(f"Transfer omits a selection {kind} part: {relative}")
            row = indexed[relative]
            if row["sha256"] != record["sha256"] or row["size_bytes"] != record["size_bytes"]:
                raise ValueError(f"Selection manifest and transfer receipt disagree for {relative}")
    return receipt


def _relocated_native8_config(bundle):
    bundle = Path(bundle).resolve()
    cfg = load_config(bundle / "source_config.yaml")
    cfg["catalogue"].pop("sources", None)
    cfg["catalogue"].pop("active_source", None)
    cfg["catalogue"]["input_directory"] = str(bundle / "raw/LISA_f3_fiducial")
    cfg["output_dir"] = str(bundle / "products/native8")
    cfg["selection"]["injection_pool_path"] = str(bundle / "products/native8/selection/injection_pool.parquet")
    cfg["selection"]["compute_pool_if_missing"] = False
    return cfg


def native_m3_submission_settings(cfg):
    """Resolve site-only defaults, deliberately outside the science contract.

    Memory is assigned by the selected partition; there is no per-job memory
    option in this workflow. Keep this mapping small and fail before submission
    on misspelled settings or multiline values used by the shell launcher.
    Configurations generated before this section existed retain site defaults.
    """
    defaults = {
        "python": None,
        "partition": None,
        "account": None,
        "qos": None,
        "time": "5-00:00:00",
        "analysis_time": "02:00:00",
    }
    supplied = cfg.get("slurm")
    if supplied is None:
        supplied = {}
    if not isinstance(supplied, dict):
        raise ValueError("Native M3 slurm settings must be a mapping.")
    unknown = set(supplied).difference(defaults)
    if unknown:
        raise ValueError(
            "Unsupported native M3 slurm settings: "
            + ", ".join(sorted(map(str, unknown)))
            + ". Use python, partition, account, qos, time or analysis_time; "
            "memory is assigned by the partition, not requested explicitly."
        )
    resolved = {}
    for name, default in defaults.items():
        value = supplied.get(name, default)
        if default is None and (value is None or value == ""):
            resolved[name] = None
            continue
        if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
            raise ValueError(f"Native M3 slurm.{name} must be a non-empty, single-line string.")
        resolved[name] = value.strip()
    return resolved


def configure_m3(
    bundle, config_path, output_dir, *, workers=64,
    partition=None, account=None, qos=None, time_limit="5-00:00:00",
):
    submission = native_m3_submission_settings({"slurm": {
        "python": sys.executable,
        "partition": partition,
        "account": account,
        "qos": qos,
        "time": time_limit,
    }})
    bundle = Path(bundle).expanduser().resolve()
    receipt = verify_bundle(bundle, full=True)
    native8 = _relocated_native8_config(bundle)
    if _native_contract(native8) != receipt["native_contract"]:
        raise ValueError("Relocated inputs or scientific implementation changed; do not rebuild shards automatically.")
    SelectionDataset.from_config(native8)
    cfg = copy.deepcopy(native8)
    output_dir = Path(output_dir).expanduser().resolve()
    config_path = Path(config_path).expanduser().resolve()
    if output_dir.exists() or config_path.exists():
        raise FileExistsError("Choose new config/output paths; completed native8 and existing M3 runs are never overwritten.")
    if output_dir.is_relative_to(bundle) or bundle.is_relative_to(output_dir):
        raise ValueError("Place new M3 outputs outside the immutable reuse bundle.")
    if workers < 1:
        raise ValueError("workers must be positive.")
    cfg["output_dir"] = str(output_dir)
    cfg["nested_sampling"]["models"] = [NATIVE_M3_MODEL]
    cfg["parallel"]["workers"] = workers
    cfg["nested_sampling"].setdefault("parallel", {}).update(workers=workers, queue_size=workers)
    cfg["nested_sampling"].setdefault("likelihood_cache", {}).pop("path", None)
    cfg["slurm"] = submission
    validation = cfg["selection"]["validation"]
    validation["pilot_use_selection"] = True
    validation["pilot_nested_dir"] = str(output_dir / "nested_pilot_selection_aware")
    # Keep the established native support-pilot and production settings.
    validation["pilot_sampler"] = {"nlive": 400, "dlogz": 0.5, "maxcall": None, "maxbatch": 0}
    cfg["native_comparison"] = {
        "reuse_only": True,
        "reuse_bundle": str(bundle),
        "reference_output_dir": str(bundle / "products/native8"),
        "transfer_manifest_sha256": sha256(bundle / "transfer_manifest.json"),
        "evidence_comparison_authorized": False,
    }
    if _native_contract(cfg) != receipt["native_contract"]:
        raise ValueError("M3 setup changed data/selection science settings.")
    output_dir.mkdir(parents=True)
    for name in UPSTREAM_FILES:
        (output_dir / name).symlink_to(bundle / "products/native8" / name)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    check_m3_config(cfg)
    return cfg


def check_m3_config(cfg, *, full=False):
    from .main import require_current_fisher_catalogue

    comparison = cfg.get("native_comparison", {})
    if not comparison.get("reuse_only") or cfg.get("publication", {}).get("case") != "native" or requested_models(cfg) != [NATIVE_M3_MODEL]:
        raise ValueError("Use a generated reuse-only native M3 configuration.")
    bundle = Path(comparison["reuse_bundle"]).resolve()
    receipt = verify_bundle(bundle, full=full)
    if sha256(bundle / "transfer_manifest.json") != comparison["transfer_manifest_sha256"]:
        raise ValueError("The pinned transfer receipt changed after configuration.")
    if _native_contract(cfg) != receipt["native_contract"]:
        raise ValueError("Native M3 science settings differ from the frozen native8 data contract.")
    if cfg["selection"].get("compute_pool_if_missing", True):
        raise ValueError("Reuse-only M3 must set compute_pool_if_missing: false.")
    validation = cfg["selection"].get("validation", {})
    if not validation.get("pilot_use_selection") or not validation.get("strict", True):
        raise ValueError("Native M3 requires a strict, selection-aware independent pilot audit.")
    if cfg["catalogue"].get("disk_selection", {}).get("abs_Z_max_kpc") is not None or cfg["catalogue"].get("spatial_mode") != "preserve_input":
        raise ValueError("Native M3 must preserve original XYZ with no added vertical cut.")
    root = Path(cfg["output_dir"]).resolve()
    reference = Path(comparison["reference_output_dir"]).resolve()
    if reference != bundle / "products/native8" or root == reference or root.is_relative_to(bundle):
        raise ValueError("Native comparison output/reference roots are not isolated.")
    for name in UPSTREAM_FILES:
        if (root / name).resolve() != (reference / name).resolve():
            raise ValueError(f"Native M3 must use the exact frozen upstream file: {name}")
    intrinsic = pd.read_parquet(root / "intrinsic.parquet")
    embedded = pd.read_parquet(root / "embedded.parquet")
    if not {"source_id", "R_original_kpc"}.issubset(intrinsic.columns):
        raise ValueError("Frozen intrinsic data must already contain source IDs and original radii.")
    require_native_input_caches(intrinsic, embedded, cfg)
    require_current_fisher_catalogue(root / "detected_with_errors.parquet", cfg)
    dataset = SelectionDataset.from_config(cfg)
    if dataset.root.resolve() != _safe_member(bundle, receipt["selection_dataset_relative"]).resolve():
        raise ValueError("M3 selection data are not the frozen native8 dataset.")
    return {"reuse_preflight_pass": True, "model": NATIVE_M3_MODEL, "selection_dataset": str(dataset.root), "upstream_or_shards_submitted": False}


def frozen_native_payload(cfg):
    """Reuse identical numerical arrays, rebinding only path-dependent metadata.

    Called on a compute node, not during login-node configuration: the saved
    payload may be large. No selection gate is granted by this operation.
    """
    from .likelihood import likelihood_config_fingerprint, load_likelihood_payload
    from .nested import _payload_sha256

    check_m3_config(cfg)
    bundle = Path(cfg["native_comparison"]["reuse_bundle"])
    reference = Path(cfg["native_comparison"]["reference_output_dir"])
    manifest = json.loads((reference / "nested/nested_run_manifest.json").read_text())
    payload_path = reference / "nested/likelihood_payload.npz"
    payload = load_likelihood_payload(payload_path)
    original = load_config(bundle / "source_config.yaml")
    original_fingerprint = likelihood_config_fingerprint(original)
    if payload.config_fingerprint != original_fingerprint or manifest.get("likelihood_config_fingerprint") != original_fingerprint:
        raise ValueError("Frozen native payload does not match its source science configuration.")
    old_hash = _payload_sha256(payload)
    if not manifest.get("payload_sha256") or old_hash != manifest["payload_sha256"]:
        raise ValueError("Frozen native payload numerical arrays differ from their original manifest.")
    if not payload.has_coordinate_samples or not payload.has_selection:
        raise ValueError("Native reuse requires both original coordinate nodes and selection arrays.")
    updated = replace(payload, config_fingerprint=likelihood_config_fingerprint(cfg))
    receipt = {
        "original_payload_sha256": old_hash,
        "original_config_fingerprint": original_fingerprint,
        "relocated_config_fingerprint": updated.config_fingerprint,
        "all_numerical_arrays_reused_without_changes": True,
        "change_scope": "path-dependent configuration metadata only; same data/proposal/nodes/weights",
        "m3_selection_gate_inherited": False,
    }
    return updated, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("inventory", "export"):
        command = sub.add_parser(action)
        command.add_argument("--config", required=True)
        command.add_argument("--catalogue-source", default="lisa_f3_native")
        if action == "export":
            command.add_argument("--bundle", required=True)
            command.add_argument("--hardlink", action="store_true", help="Same-filesystem snapshot without duplicating large parts; keep it immutable.")
    configure = sub.add_parser("configure")
    configure.add_argument("--bundle", required=True)
    configure.add_argument("--output-config", required=True)
    configure.add_argument("--output-dir", required=True)
    configure.add_argument("--workers", type=int, default=64)
    configure.add_argument("--partition", help="Save the new site's partition; omit for its default.")
    configure.add_argument("--account", help="Save the new site's Slurm account; omit for its default.")
    configure.add_argument("--qos", help="Save the new site's QoS, if required.")
    configure.add_argument("--time-limit", default="5-00:00:00", help="Save the pilot/validate/prepare/nested wall-time limit.")
    check = sub.add_parser("check")
    check.add_argument("--config", required=True)
    check.add_argument("--full", action="store_true", help="Rehash every transferred Parquet file, not just sizes and metadata.")
    footprint = sub.add_parser("footprint", help="Report disk sizes and uncompressed payload metadata without loading arrays; not an integrity/science check.")
    footprint.add_argument("--bundle", required=True)
    args = parser.parse_args()
    if args.action in {"inventory", "export"}:
        cfg = resolve_catalogue_source(load_config(args.config), args.catalogue_source)
        if args.action == "inventory":
            pairs, _ = inventory(cfg)
            result = {"files": len(pairs), "bytes": sum(path.stat().st_size for path, _ in pairs), "required_files": [name for _, name in pairs], "changes_made": False}
        else:
            result = export_bundle(cfg, args.bundle, hardlink=args.hardlink)
            result = {key: value for key, value in result.items() if key != "files"}
    elif args.action == "footprint":
        result = bundle_footprint(args.bundle)
    elif args.action == "configure":
        cfg = configure_m3(
            args.bundle, args.output_config, args.output_dir, workers=args.workers,
            partition=args.partition, account=args.account, qos=args.qos,
            time_limit=args.time_limit,
        )
        result = {"config": str(Path(args.output_config).resolve()), "output_dir": cfg["output_dir"], "reference_8D_read_only": cfg["native_comparison"]["reference_output_dir"]}
    else:
        result = check_m3_config(load_config(args.config), full=args.full)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
