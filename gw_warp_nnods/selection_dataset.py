from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import uuid

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import __version__
from .catalogue import (
    __CATALOGUE_PATCH_VERSION__,
    catalogue_input_fingerprint,
)
from .likelihood import selection_active_parent_rows
from .selection import (
    SELECTION_POOL_VERSION,
    SELECTION_SEED_SCHEMA_VERSION,
    _attach_coarse_validation,
    _proposal_components,
    _selection_analysis_parents,
    make_injection_pool_parent_range,
    selection_coarse_config_fingerprint,
    selection_full_config_fingerprint,
    selection_resolution_audits,
)


SELECTION_DATASET_VERSION = "partitioned-selection-dataset-v1"
SELECTION_SUMMARY_SCHEMA_VERSION = "selection-summary-only-v1"
SELECTION_AUDIT_SCHEMA_VERSION = "deterministic-detailed-audit-v1"


def selection_dataset_config(cfg):
    storage = ((cfg.get("selection", {}) or {}).get("pool_storage", {}) or {})
    enabled = bool(storage.get("enabled", False))
    fmt = str(
        storage.get("format", "partitioned_parquet_dataset")
    ).lower()
    if enabled and fmt != "partitioned_parquet_dataset":
        raise ValueError(
            "selection.pool_storage.format must be "
            "'partitioned_parquet_dataset'."
        )
    shards = int(storage.get("parent_shards", 64))
    concurrency = int(storage.get("max_concurrent_shards", 32))
    parents_per_part = int(storage.get("parents_per_part", 256))
    audit_modulus = int(storage.get("audit_modulus", 4096))
    audit_remainder = int(storage.get("audit_remainder", 0))
    summary_only = bool(storage.get("summary_only", True))
    if enabled and (
        shards < 1
        or concurrency < 1
        or concurrency > shards
        or parents_per_part < 1
        or audit_modulus < 1
        or not 0 <= audit_remainder < audit_modulus
        or not summary_only
    ):
        raise ValueError(
            "Invalid partitioned selection-pool storage settings; production "
            "datasets require summary_only: true."
        )
    return {
        "enabled": enabled,
        "format": fmt,
        "parent_shards": shards,
        "max_concurrent_shards": concurrency,
        "parents_per_part": parents_per_part,
        "summary_only": summary_only,
        "audit_modulus": audit_modulus,
        "audit_remainder": audit_remainder,
    }


def _sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _implementation_fingerprint():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in (
        "selection.py",
        "selection_dataset.py",
        "snr.py",
        "fisher.py",
        "quality.py",
        "tdi_gwspace.py",
        "likelihood.py",
    ):
        path = root / name
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_json_atomic(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_success_atomic(manifest_path, success_path):
    success_path = Path(success_path)
    success_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = success_path.with_name(
        f".{success_path.name}.{uuid.uuid4().hex}.tmp"
    )
    temporary.write_text(
        _sha256_file(manifest_path) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, success_path)


def _write_parquet_atomic(table, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(
        os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()
    )
    scratch_root.mkdir(parents=True, exist_ok=True)
    local_path = (
        scratch_root
        / f"gw-warp-{destination.stem}-{uuid.uuid4().hex}.parquet"
    )
    table.to_parquet(local_path, index=False)
    parquet = pq.ParquetFile(local_path)
    if parquet.metadata.num_rows != len(table):
        local_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Parquet row-count validation failed for {destination}."
        )
    if parquet.schema_arrow.names != list(table.columns):
        local_path.unlink(missing_ok=True)
        raise RuntimeError(f"Parquet schema validation failed for {destination}.")
    incoming = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.incoming"
    )
    shutil.copy2(local_path, incoming)
    os.replace(incoming, destination)
    local_path.unlink(missing_ok=True)
    return {
        "path": str(destination),
        "rows": int(len(table)),
        "size_bytes": int(destination.stat().st_size),
        "sha256": _sha256_file(destination),
        "columns": list(table.columns),
        "dtypes": {name: str(dtype) for name, dtype in table.dtypes.items()},
    }


def _stable_audit_mask(injection_ids, modulus, remainder):
    value = np.asarray(injection_ids, dtype=np.uint64).copy()
    value += np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> np.uint64(30))) * np.uint64(
        0xBF58476D1CE4E5B9
    )
    value = (value ^ (value >> np.uint64(27))) * np.uint64(
        0x94D049BB133111EB
    )
    value ^= value >> np.uint64(31)
    return (value % np.uint64(modulus)) == np.uint64(remainder)


def _summary_columns(table):
    columns = [
        "selection_injection_id",
        "selection_parent_index",
        "selection_rqmc_scramble",
        "selection_rqmc_node_within_scramble",
        "selection_nodes_per_parent",
        "selection_scramble_count",
        "R_kpc",
        "phi_rad",
        "Z_kpc",
        "logq_Z",
        "pdet",
        "pdet_snr",
        "information_quality_pass",
        "selection_status",
        "selection_mode",
        "selection_threshold",
        "selection_proposal_version",
        "selection_rqmc_method",
        "selection_seed_schema_version",
        "selection_carrier_phase_average",
        "selection_full_config_fingerprint",
        "selection_time_samples_full",
    ]
    for optional in (
        "pdet_time_coarse",
        "pdet_snr_time_coarse",
        "information_quality_pass_time_coarse",
        "selection_status_time_coarse",
        "selection_time_samples_coarse",
        "selection_coarse_config_fingerprint",
    ):
        if optional in table:
            columns.append(optional)
    missing = sorted(set(columns).difference(table.columns))
    if missing:
        raise ValueError(
            f"Selection summary schema is missing required columns {missing}."
        )
    return columns


def _selection_run_root(cfg):
    configured = Path((cfg.get("selection", {}) or {})["injection_pool_path"])
    base = (
        configured.with_suffix("")
        if configured.suffix.lower() == ".parquet"
        else configured
    )
    fingerprint = selection_full_config_fingerprint(cfg)
    return base / f"run={fingerprint[:16]}"


def _plan_payload(intrinsic_df, cfg):
    storage = selection_dataset_config(cfg)
    if not storage["enabled"]:
        raise ValueError(
            "Partitioned selection storage is not enabled for this config."
        )
    audits = selection_resolution_audits(cfg)
    # Validate the proposal contract before submitting the shard array.
    _proposal_components(cfg)
    parents = _selection_analysis_parents(intrinsic_df, cfg)
    n_parent = int(len(parents))
    if n_parent < storage["parent_shards"]:
        raise ValueError(
            "selection.pool_storage.parent_shards cannot exceed the parent count."
        )
    integration = (cfg.get("selection", {}) or {}).get("integration", {}) or {}
    nodes_per_parent = int(integration.get("nodes_per_parent", 64))
    scrambles = int(integration.get("scrambles", 8))
    full_fingerprint = selection_full_config_fingerprint(cfg)
    ranges = [
        {
            "shard_id": shard,
            "parent_start": n_parent * shard // storage["parent_shards"],
            "parent_stop": (
                n_parent * (shard + 1) // storage["parent_shards"]
            ),
        }
        for shard in range(storage["parent_shards"])
    ]
    return {
        "dataset_version": SELECTION_DATASET_VERSION,
        "summary_schema_version": SELECTION_SUMMARY_SCHEMA_VERSION,
        "audit_schema_version": SELECTION_AUDIT_SCHEMA_VERSION,
        "package_version": __version__,
        "selection_pool_version": SELECTION_POOL_VERSION,
        "selection_seed_schema_version": SELECTION_SEED_SCHEMA_VERSION,
        "selection_implementation_fingerprint": _implementation_fingerprint(),
        "selection_full_config_fingerprint": full_fingerprint,
        "selection_coarse_config_fingerprint": (
            selection_coarse_config_fingerprint(cfg)
            if audits["time_grid_enabled"]
            else None
        ),
        "catalogue_source_fingerprint": catalogue_input_fingerprint(cfg),
        "catalogue_loader_version": __CATALOGUE_PATCH_VERSION__,
        "parent_count": n_parent,
        "nodes_per_parent": nodes_per_parent,
        "scrambles": scrambles,
        "nodes_per_scramble": nodes_per_parent // scrambles,
        "expected_rows": n_parent * nodes_per_parent,
        "storage": storage,
        "shards": ranges,
    }


def _plan_is_current(plan, expected):
    keys = (
        "dataset_version",
        "summary_schema_version",
        "audit_schema_version",
        "selection_pool_version",
        "selection_seed_schema_version",
        "selection_implementation_fingerprint",
        "selection_full_config_fingerprint",
        "selection_coarse_config_fingerprint",
        "catalogue_source_fingerprint",
        "catalogue_loader_version",
        "parent_count",
        "nodes_per_parent",
        "scrambles",
        "expected_rows",
        "storage",
        "shards",
    )
    return all(plan.get(key) == expected.get(key) for key in keys)


def prepare_selection_dataset(intrinsic_df, cfg):
    root = _selection_run_root(cfg)
    expected = _plan_payload(intrinsic_df, cfg)
    plan_path = root / "dataset_plan.json"
    if plan_path.is_file():
        try:
            existing = json.loads(plan_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        if _plan_is_current(existing, expected):
            print(f"[selection:prepare] Reusing current dataset plan: {plan_path}")
            return expected
    root.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(expected, plan_path)
    print(
        "[selection:prepare] Planned "
        f"{expected['parent_count']:,} parents x "
        f"{expected['nodes_per_parent']} nodes in "
        f"{expected['storage']['parent_shards']} continuous shards at {root}"
    )
    return expected


def _load_current_plan(intrinsic_df, cfg):
    root = _selection_run_root(cfg)
    expected = _plan_payload(intrinsic_df, cfg)
    path = root / "dataset_plan.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}; run --stage selection_prepare first."
        )
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not _plan_is_current(plan, expected):
        raise ValueError(
            f"Selection dataset plan {path} is stale; rerun selection_prepare."
        )
    return root, plan


def _storage_contract(plan):
    storage = plan["storage"]
    return {
        "parents_per_part": int(storage["parents_per_part"]),
        "summary_only": bool(storage["summary_only"]),
        "audit_modulus": int(storage["audit_modulus"]),
        "audit_remainder": int(storage["audit_remainder"]),
    }


def _part_metadata_is_current(metadata, plan, parent_start, parent_stop):
    required = {
        "selection_full_config_fingerprint": (
            plan["selection_full_config_fingerprint"]
        ),
        "selection_implementation_fingerprint": (
            plan["selection_implementation_fingerprint"]
        ),
        "selection_seed_schema_version": (
            plan["selection_seed_schema_version"]
        ),
        "parent_start": int(parent_start),
        "parent_stop": int(parent_stop),
        "row_count": (
            int(parent_stop - parent_start) * int(plan["nodes_per_parent"])
        ),
        "storage_contract": _storage_contract(plan),
    }
    if any(metadata.get(key) != value for key, value in required.items()):
        return False
    for key in ("summary", "audit"):
        item = metadata.get(key, {})
        path = Path(item.get("path", ""))
        if (
            not path.is_file()
            or int(item.get("size_bytes", -1)) != path.stat().st_size
            or item.get("sha256") != _sha256_file(path)
        ):
            return False
    return True


def build_selection_dataset_shard(intrinsic_df, cfg, shard_id):
    root, plan = _load_current_plan(intrinsic_df, cfg)
    shard_id = int(shard_id)
    if not 0 <= shard_id < len(plan["shards"]):
        raise ValueError(
            f"shard_id must be in [0, {len(plan['shards'])})."
        )
    shard = plan["shards"][shard_id]
    shard_dir = root / f"shard={shard_id:03d}"
    success_path = shard_dir / "_SUCCESS"
    manifest_path = shard_dir / "shard_manifest.json"
    if success_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("selection_implementation_fingerprint")
            == plan["selection_implementation_fingerprint"]
            and manifest.get("selection_full_config_fingerprint")
            == plan["selection_full_config_fingerprint"]
            and manifest.get("parent_start") == shard["parent_start"]
            and manifest.get("parent_stop") == shard["parent_stop"]
            and manifest.get("storage_contract") == _storage_contract(plan)
            and success_path.read_text(encoding="utf-8").strip()
            == _sha256_file(manifest_path)
        ):
            print(
                f"[selection:shard {shard_id:03d}] already complete; reusing."
            )
            return manifest

    shard_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    parents_per_part = int(plan["storage"]["parents_per_part"])
    for part_index, parent_start in enumerate(
        range(shard["parent_start"], shard["parent_stop"], parents_per_part)
    ):
        parent_stop = min(
            parent_start + parents_per_part,
            shard["parent_stop"],
        )
        sidecar = shard_dir / f"part-{part_index:05d}.json"
        if sidecar.is_file():
            try:
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                metadata = {}
            if _part_metadata_is_current(
                metadata,
                plan,
                parent_start,
                parent_stop,
            ):
                parts.append(metadata)
                print(
                    f"[selection:shard {shard_id:03d}] "
                    f"reusing part {part_index:05d}"
                )
                continue

        evaluated = make_injection_pool_parent_range(
            intrinsic_df,
            cfg,
            parent_start,
            parent_stop,
        )
        if selection_resolution_audits(cfg)["time_grid_enabled"]:
            evaluated = _attach_coarse_validation(evaluated, cfg)
            evaluated["selection_status_time_coarse"] = np.where(
                evaluated["pdet_time_coarse"].to_numpy(dtype=bool),
                "PASSES_SELECTION",
                np.where(
                    evaluated["pdet_snr_time_coarse"].to_numpy(dtype=bool),
                    "QUALITY_FAILED",
                    "BELOW_SNR",
                ),
            )
        expected_rows = (parent_stop - parent_start) * int(
            plan["nodes_per_parent"]
        )
        if len(evaluated) != expected_rows:
            raise RuntimeError(
                f"Part {part_index} produced {len(evaluated)} rows; "
                f"expected {expected_rows}."
            )
        injection_ids = evaluated["selection_injection_id"].to_numpy(
            dtype=np.int64
        )
        expected_ids = np.arange(
            parent_start * int(plan["nodes_per_parent"]),
            parent_stop * int(plan["nodes_per_parent"]),
            dtype=np.int64,
        )
        if not np.array_equal(injection_ids, expected_ids):
            raise RuntimeError(
                "Scientific injection IDs are not the expected contiguous "
                "parent/scramble/node range."
            )
        summary = evaluated[_summary_columns(evaluated)].copy()
        audit_mask = _stable_audit_mask(
            injection_ids,
            int(plan["storage"]["audit_modulus"]),
            int(plan["storage"]["audit_remainder"]),
        )
        audit = evaluated.loc[audit_mask].copy()
        summary_path = (
            shard_dir
            / "summary"
            / f"part-{part_index:05d}.parquet"
        )
        audit_path = (
            shard_dir
            / "audit"
            / f"part-{part_index:05d}.parquet"
        )
        summary_meta = _write_parquet_atomic(summary, summary_path)
        audit_meta = _write_parquet_atomic(audit, audit_path)
        status_counts = {
            str(key): int(value)
            for key, value in summary["selection_status"]
            .value_counts(dropna=False)
            .items()
        }
        metadata = {
            "dataset_version": SELECTION_DATASET_VERSION,
            "summary_schema_version": SELECTION_SUMMARY_SCHEMA_VERSION,
            "audit_schema_version": SELECTION_AUDIT_SCHEMA_VERSION,
            "selection_full_config_fingerprint": (
                plan["selection_full_config_fingerprint"]
            ),
            "selection_implementation_fingerprint": (
                plan["selection_implementation_fingerprint"]
            ),
            "selection_seed_schema_version": (
                plan["selection_seed_schema_version"]
            ),
            "shard_id": shard_id,
            "part_index": part_index,
            "parent_start": parent_start,
            "parent_stop": parent_stop,
            "row_count": int(len(summary)),
            "storage_contract": _storage_contract(plan),
            "injection_id_min": int(injection_ids[0]),
            "injection_id_max": int(injection_ids[-1]),
            "status_counts": status_counts,
            "numerical_error_rows": int(
                status_counts.get("NUMERICAL_ERROR", 0)
            ),
            "summary": summary_meta,
            "audit": audit_meta,
        }
        _write_json_atomic(metadata, sidecar)
        parts.append(metadata)

    manifest = {
        "dataset_version": SELECTION_DATASET_VERSION,
        "selection_full_config_fingerprint": (
            plan["selection_full_config_fingerprint"]
        ),
        "selection_implementation_fingerprint": (
            plan["selection_implementation_fingerprint"]
        ),
        "selection_seed_schema_version": (
            plan["selection_seed_schema_version"]
        ),
        "shard_id": shard_id,
        "parent_start": shard["parent_start"],
        "parent_stop": shard["parent_stop"],
        "storage_contract": _storage_contract(plan),
        "row_count": int(sum(part["row_count"] for part in parts)),
        "audit_row_count": int(
            sum(part["audit"]["rows"] for part in parts)
        ),
        "numerical_error_rows": int(
            sum(part["numerical_error_rows"] for part in parts)
        ),
        "parts": parts,
    }
    expected_rows = (
        shard["parent_stop"] - shard["parent_start"]
    ) * int(plan["nodes_per_parent"])
    if manifest["row_count"] != expected_rows:
        raise RuntimeError(
            f"Shard {shard_id} row count is {manifest['row_count']}; "
            f"expected {expected_rows}."
        )
    _write_json_atomic(manifest, manifest_path)
    _write_success_atomic(manifest_path, success_path)
    print(
        f"[selection:shard {shard_id:03d}] complete: "
        f"{manifest['row_count']:,} summary rows, "
        f"{manifest['audit_row_count']:,} detailed audit rows"
    )
    return manifest


def finalize_selection_dataset(intrinsic_df, cfg):
    root, plan = _load_current_plan(intrinsic_df, cfg)
    shard_manifests = []
    for expected in plan["shards"]:
        shard_dir = root / f"shard={expected['shard_id']:03d}"
        manifest_path = shard_dir / "shard_manifest.json"
        success_path = shard_dir / "_SUCCESS"
        if not manifest_path.is_file() or not success_path.is_file():
            raise FileNotFoundError(
                f"Incomplete selection shard {expected['shard_id']:03d}: "
                f"missing manifest or _SUCCESS in {shard_dir}."
            )
        if (
            success_path.read_text(encoding="utf-8").strip()
            != _sha256_file(manifest_path)
        ):
            raise ValueError(
                f"Shard {expected['shard_id']:03d} _SUCCESS checksum is stale."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("selection_full_config_fingerprint")
            != plan["selection_full_config_fingerprint"]
            or manifest.get("selection_implementation_fingerprint")
            != plan["selection_implementation_fingerprint"]
            or manifest.get("selection_seed_schema_version")
            != plan["selection_seed_schema_version"]
            or manifest.get("parent_start") != expected["parent_start"]
            or manifest.get("parent_stop") != expected["parent_stop"]
            or manifest.get("storage_contract") != _storage_contract(plan)
        ):
            raise ValueError(
                f"Shard {expected['shard_id']:03d} metadata is incompatible."
            )
        if int(manifest.get("numerical_error_rows", -1)) != 0:
            raise RuntimeError(
                f"Shard {expected['shard_id']:03d} contains unexplained "
                "NUMERICAL_ERROR rows."
            )
        shard_manifests.append(manifest)

    parts = [
        part
        for shard in shard_manifests
        for part in shard["parts"]
    ]
    parts.sort(key=lambda item: (item["parent_start"], item["part_index"]))
    cursor = 0
    summary_columns = None
    for part in parts:
        if part["parent_start"] != cursor:
            raise ValueError(
                "Selection parent ranges have a gap or overlap at "
                f"parent {cursor}."
            )
        if not _part_metadata_is_current(
            part,
            plan,
            part["parent_start"],
            part["parent_stop"],
        ):
            raise ValueError(
                f"Selection part {part['summary'].get('path')} is stale."
            )
        expected_min = part["parent_start"] * int(plan["nodes_per_parent"])
        expected_max = part["parent_stop"] * int(plan["nodes_per_parent"]) - 1
        if (
            part["injection_id_min"] != expected_min
            or part["injection_id_max"] != expected_max
        ):
            raise ValueError("Selection injection IDs contain a gap or overlap.")
        summary_path = root / Path(part["summary"]["path"]).relative_to(root)
        summary_check = pd.read_parquet(
            summary_path,
            columns=["selection_injection_id", "selection_status"],
        )
        expected_ids = np.arange(
            expected_min,
            expected_max + 1,
            dtype=np.int64,
        )
        actual_ids = summary_check[
            "selection_injection_id"
        ].to_numpy(dtype=np.int64)
        if not np.array_equal(actual_ids, expected_ids):
            raise ValueError(
                f"Selection IDs in {summary_path} are not the exact "
                "scientific-index interval."
            )
        actual_status = {
            str(key): int(value)
            for key, value in summary_check["selection_status"]
            .value_counts(dropna=False)
            .items()
        }
        if actual_status != part["status_counts"]:
            raise ValueError(
                f"Selection status counts changed in {summary_path}."
            )
        audit_path = root / Path(part["audit"]["path"]).relative_to(root)
        audit_ids = pd.read_parquet(
            audit_path,
            columns=["selection_injection_id"],
        )["selection_injection_id"].to_numpy(dtype=np.int64)
        expected_audit_ids = expected_ids[
            _stable_audit_mask(
                expected_ids,
                int(plan["storage"]["audit_modulus"]),
                int(plan["storage"]["audit_remainder"]),
            )
        ]
        if not np.array_equal(audit_ids, expected_audit_ids):
            raise ValueError(
                f"Detailed audit sample in {audit_path} is not the "
                "configured deterministic scientific-ID subset."
            )
        columns = part["summary"]["columns"]
        if summary_columns is None:
            summary_columns = columns
        elif columns != summary_columns:
            raise ValueError("Selection summary parts do not share one schema.")
        cursor = part["parent_stop"]
    if cursor != int(plan["parent_count"]):
        raise ValueError(
            f"Selection dataset ends at parent {cursor}; "
            f"expected {plan['parent_count']}."
        )
    row_count = int(sum(part["row_count"] for part in parts))
    if row_count != int(plan["expected_rows"]):
        raise ValueError(
            f"Selection dataset has {row_count} rows; "
            f"expected {plan['expected_rows']}."
        )
    status_counts = {}
    for part in parts:
        for status, count in part["status_counts"].items():
            status_counts[status] = status_counts.get(status, 0) + int(count)
    manifest = {
        **{
            key: value
            for key, value in plan.items()
            if key != "shards"
        },
        "finalized": True,
        "root": str(root.resolve()),
        "row_count": row_count,
        "audit_row_count": int(
            sum(part["audit"]["rows"] for part in parts)
        ),
        "summary_columns": summary_columns or [],
        "pdet_columns": [
            name
            for name in ("pdet", "pdet_time_coarse")
            if name in (summary_columns or [])
        ],
        "status_counts": status_counts,
        "shard_manifests": [
            str(
                (
                    root
                    / f"shard={item['shard_id']:03d}"
                    / "shard_manifest.json"
                ).relative_to(root)
            )
            for item in shard_manifests
        ],
        "parts": [
            {
                **{
                    key: value
                    for key, value in part.items()
                    if key not in {"summary", "audit"}
                },
                "summary": {
                    **part["summary"],
                    "path": str(
                        Path(part["summary"]["path"]).relative_to(root)
                    ),
                },
                "audit": {
                    **part["audit"],
                    "path": str(
                        Path(part["audit"]["path"]).relative_to(root)
                    ),
                },
            }
            for part in parts
        ],
    }
    manifest_path = root / "manifest.json"
    _write_json_atomic(manifest, manifest_path)
    _write_success_atomic(manifest_path, root / "_SUCCESS")
    print(
        f"[selection:finalize] Validated partitioned dataset at {root}: "
        f"{row_count:,} rows in {len(parts)} parts; no physical merge performed."
    )
    return SelectionDataset(root, manifest)


@dataclass
class SelectionDataset:
    root: Path
    manifest: dict

    @classmethod
    def from_config(cls, cfg):
        root = _selection_run_root(cfg)
        manifest_path = root / "manifest.json"
        success_path = root / "_SUCCESS"
        if not manifest_path.is_file() or not success_path.is_file():
            raise FileNotFoundError(
                f"Partitioned selection dataset is incomplete at {root}; "
                "run selection_prepare, every selection_shard, and "
                "selection_finalize."
            )
        if (
            success_path.read_text(encoding="utf-8").strip()
            != _sha256_file(manifest_path)
        ):
            raise ValueError(f"Selection dataset _SUCCESS is stale at {root}.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            "dataset_version": SELECTION_DATASET_VERSION,
            "selection_pool_version": SELECTION_POOL_VERSION,
            "selection_seed_schema_version": SELECTION_SEED_SCHEMA_VERSION,
            "selection_implementation_fingerprint": (
                _implementation_fingerprint()
            ),
            "selection_full_config_fingerprint": (
                selection_full_config_fingerprint(cfg)
            ),
            "catalogue_source_fingerprint": catalogue_input_fingerprint(cfg),
            "catalogue_loader_version": __CATALOGUE_PATCH_VERSION__,
        }
        stale = {
            key: (manifest.get(key), value)
            for key, value in expected.items()
            if manifest.get(key) != value
        }
        if stale:
            raise ValueError(
                f"Partitioned selection dataset at {root} is stale: {stale}."
            )
        return cls(root, manifest)

    def compact_likelihood_frame(self):
        pdet_columns = list(self.manifest["pdet_columns"])
        frames = []
        total_by_scramble = {}
        base_stable = {name: 0.0 for name in pdet_columns}
        base_stable_by_scramble = {
            name: {} for name in pdet_columns
        }
        scanned_rows = 0
        for part in self.manifest["parts"]:
            path = self.root / part["summary"]["path"]
            frame = pd.read_parquet(path)
            scanned_rows += len(frame)
            parent = frame["selection_parent_index"].to_numpy(
                dtype=np.int64
            )
            scramble = frame["selection_rqmc_scramble"].to_numpy(
                dtype=np.int64
            )
            union_active = np.zeros(len(frame), dtype=bool)
            for name in pdet_columns:
                union_active |= selection_active_parent_rows(
                    parent,
                    frame[name].to_numpy(dtype=float),
                )
            omitted = ~union_active
            for value, count in zip(
                *np.unique(scramble, return_counts=True)
            ):
                key = int(value)
                total_by_scramble[key] = (
                    total_by_scramble.get(key, 0) + int(count)
                )
            for name in pdet_columns:
                pdet = frame[name].to_numpy(dtype=float)
                base_stable[name] += float(
                    np.sum(pdet[omitted], dtype=np.float64)
                )
                for value in np.unique(scramble):
                    key = int(value)
                    mask = omitted & (scramble == value)
                    base_stable_by_scramble[name][key] = (
                        base_stable_by_scramble[name].get(key, 0.0)
                        + float(np.sum(pdet[mask], dtype=np.float64))
                    )
            if np.any(union_active):
                frames.append(frame.loc[union_active].copy())
        compact = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=self.manifest["summary_columns"])
        )
        if scanned_rows != int(self.manifest["row_count"]):
            raise ValueError(
                "Selection dataset row count changed after finalization."
            )
        compact.attrs["selection_dataset"] = True
        compact.attrs["selection_n_total"] = int(
            self.manifest["row_count"]
        )
        compact.attrs["selection_n_total_by_scramble"] = total_by_scramble
        compact.attrs["selection_base_stable_sum"] = base_stable
        compact.attrs[
            "selection_base_stable_sum_by_scramble"
        ] = base_stable_by_scramble
        compact.attrs["selection_dataset_manifest"] = self.manifest
        return compact
