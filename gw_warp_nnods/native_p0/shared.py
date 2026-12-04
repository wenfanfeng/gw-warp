from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd
import yaml

from ..analysis_domain import restrict_radial_analysis
from ..catalogue import resolve_catalogue_source
from ..likelihood import _information_quality_mask, LIKELIHOOD_PAYLOAD_VERSION
from ..selection_dataset import _implementation_fingerprint
from . import VERSION
from .core import DEFAULT_PRIORS, NAMES8, Prepared, implementation_hash


SCHEMA = "native-p0-shared-v1"
# The 2026-11-06 release used the same prepared arrays, sampling kernel and
# priors. Keep its stored run signature when switching to the new event audit.
COMPATIBLE_LEGACY_IMPLEMENTATION = "44fef58743eae8afa648c4c4bba464be9daff2f9a3904cd45e237b45f1d00220"
LEGACY_SAMPLING_CORE = "54761d6f219bb2b76cb768466e340b4a223fddd5d0d78110c30ef3334ce78e85"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def safe_join(root, relative):
    p = PurePosixPath(str(relative))
    if p.is_absolute() or ".." in p.parts or "\\" in str(p) or ":" in str(p):
        raise ValueError(f"Unsafe shared-data path {relative!r}")
    target = Path(root).joinpath(*p.parts)
    if not target.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"Shared-data symlink escapes root: {target}")
    return target


def xyz(table):
    if {"xGx", "yGx", "zGx"}.issubset(table.columns):
        x, y, z = (table[k].to_numpy(dtype=float) for k in ("xGx", "yGx", "zGx"))
        return np.hypot(x, y), np.mod(np.arctan2(y, x), 2 * np.pi), z
    return (table.R_original_kpc.to_numpy(dtype=float),
            np.mod(table.phi_rad.to_numpy(dtype=float), 2 * np.pi),
            table.Z_original_kpc.to_numpy(dtype=float))


def export_shared(source, config, destination, *, delta_zip=None, full_zip=None):
    """Export derived coordinates and references to immutable completed inputs.

    No raw HDF, detector calculations, selection decisions or payload arrays
    are regenerated. External file hashes allow the small delta to bind to
    the native8 bundle already present on the destination cluster.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Use a fresh shared-data destination: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    cfg = resolve_catalogue_source(yaml.safe_load(Path(config).read_text()), "lisa_f3_native")
    old_priors = cfg["nested_sampling"]["model_priors"]
    if not (float(old_priors["native_reference_radius_kpc"]) == 8.178
            and float(old_priors["native_amplitude_scale_radius_kpc"]) == 8.178):
        raise ValueError("This adapter requires the frozen native8 8.178 kpc reference/scaling radii")
    summary_path = source / "nested/nested_summary_native_twisted_warp_flare.json"
    summary = json.loads(summary_path.read_text())
    if any(summary.get("model_prior_contract", {}).get(k) != value
           for k, value in old_priors.items() if k.startswith("native_")):
        raise ValueError("Source-config priors differ from the completed native8 prior contract")
    gate_path = source / "selection/selection_convergence.json"
    gate = json.loads(gate_path.read_text())
    if not (summary.get("scientific_valid") and summary.get("selection_used_in_likelihood")
            and summary.get("model") == "native_twisted_warp_flare"
            and summary.get("inference_case") == "native"
            and gate.get("native_posterior_shape_gate_pass")):
        raise ValueError("Require the completed, independently validated native8 donor")
    payload_path = source / "nested/likelihood_payload.npz"
    with np.load(payload_path, allow_pickle=False) as data:
        if str(data["payload_version"][0]) != LIKELIHOOD_PAYLOAD_VERSION:
            raise ValueError("Unsupported frozen likelihood payload version")
        centres = [data[k].copy() for k in ("R", "phi", "Z")]
        shape = data["coordinate_R_samples"].shape
        payload_config = str(data["config_fingerprint"][0])
    manifest_run = json.loads((source / "nested/nested_run_manifest.json").read_text())
    if payload_config != summary["likelihood_config_fingerprint"]:
        raise ValueError("Donor posterior and coordinate payload differ")
    declared = manifest_run.get("likelihood_config_fingerprint")
    if declared is not None and declared != payload_config:
        raise ValueError("Donor nested manifest/payload fingerprint mismatch")
    detected = restrict_radial_analysis(pd.read_parquet(source / "detected_with_errors.parquet"),
                                         cfg, population="detected")
    selected = detected.loc[_information_quality_mask(detected, cfg)].reset_index(drop=True)
    if len(selected) != len(centres[0]) or len(selected) != summary["resolved_source_count_after_quality"]:
        raise ValueError("Selected source count does not match frozen payload")
    for expected, column in zip(centres, ("R_observed_kpc", "phi_observed_rad", "Z_observed_kpc")):
        if column not in selected or not np.allclose(expected, selected[column], rtol=0, atol=1e-12):
            raise ValueError(f"Frozen event order mismatch in {column}")
    parents = restrict_radial_analysis(pd.read_parquet(source / "intrinsic.parquet"),
                                        cfg, population="intrinsic").reset_index(drop=True)
    if parents.source_id.duplicated().any() or selected.source_id.duplicated().any():
        raise ValueError("Source IDs must be unique")
    R, phi, Z = xyz(parents)
    positions = pd.Index(parents.source_id).get_indexer(selected.source_id)
    if np.any(positions < 0):
        raise ValueError("Selected IDs missing from native parents")
    for array, column in zip((R[positions], phi[positions], Z[positions]),
                              ("R_true_kpc", "phi_true_rad", "Z_true_kpc")):
        observed = selected[column].to_numpy(dtype=float)
        error = np.arctan2(np.sin(array - observed), np.cos(array - observed)) if "phi" in column else array - observed
        if np.max(np.abs(error)) > 1e-10:
            raise ValueError(f"Native parent/detected truth mismatch: {column}")
    np.savez_compressed(destination / "truth_coordinates.npz", R=R[positions], phi=phi[positions],
                         Z=Z[positions], source_id=selected.source_id.astype(str).to_numpy(dtype="U"))
    np.savez_compressed(destination / "parent_coordinates.npz", R=R, phi=phi, Z=Z,
                         source_id=parents.source_id.astype(str).to_numpy(dtype="U"))
    baseline = destination / "baseline"
    baseline.mkdir()
    for name in ("nested_summary_native_twisted_warp_flare.json",
                 "nested_samples_native_twisted_warp_flare.csv", "nested_run_manifest.json"):
        shutil.copy2(source / "nested" / name, baseline / name)
    shutil.copy2(gate_path, baseline / "selection_convergence.json")
    pool_base = source / "selection/injection_pool"
    candidates = [p for p in pool_base.glob("run=*/manifest.json")
                  if json.loads(p.read_text()).get("selection_full_config_fingerprint")
                  == gate["selection_full_config_fingerprint"]]
    if len(candidates) != 1:
        raise ValueError("Cannot identify unique accepted native selection dataset")
    pool = candidates[0].parent
    pool_manifest = json.loads(candidates[0].read_text())
    if (pool_manifest["selection_implementation_fingerprint"] != _implementation_fingerprint()
            or (pool / "_SUCCESS").read_text().strip() != digest(candidates[0])):
        raise ValueError("Frozen selection implementation or completion changed")
    if len(parents) != pool_manifest["parent_count"]:
        raise ValueError("Parent census differs from original selection pool")
    parent_fp = set(parents.catalogue_source_fingerprint.astype(str))
    if parent_fp != {pool_manifest["catalogue_source_fingerprint"]}:
        raise ValueError("Parent/selection catalogue fingerprint differs")
    external = []
    targets = [payload_path] + sorted(p for p in pool.rglob("*") if p.is_file())
    for i, path in enumerate(targets):
        relative = path.relative_to(source).as_posix()
        if i % 25 == 0 or i == len(targets)-1:
            print(f"[P0 export] hashing {i+1}/{len(targets)}: {relative}", flush=True)
        external.append({"native_relative": relative, "path": "native8/" + relative,
                         "bytes": path.stat().st_size, "sha256": digest(path)})
    event_cfg = cfg["inference"]["coordinate_marginalization"]["scrambled_sobol"]
    event_design = {"scrambles": int(event_cfg["scrambles"]),
                    "nodes_per_scramble": int(event_cfg["nodes_per_scramble"])}
    if np.prod(list(event_design.values())) != shape[1]:
        raise ValueError("Event node design does not match preserved payload")
    result = {"schema": SCHEMA, "selected_count": len(selected), "parent_count": len(parents),
              "source_id_order_sha256": hashlib.sha256("\n".join(selected.source_id.astype(str)).encode()).hexdigest(),
              "event_design": event_design, "pool_native_relative": pool.relative_to(source).as_posix(),
              "selection_implementation_fingerprint": _implementation_fingerprint(),
              "payload_config_fingerprint": payload_config,
              "source_config": {"model_priors": cfg["nested_sampling"]["model_priors"],
                                "sun_position_kpc": cfg["spatial_model"]["sun_position_kpc"],
                                "radial_domain": cfg["analysis"]["radial_domain"]},
              "external_files": external,
              "scope": "fixed native8 inputs for additional P0 inference; not raw-catalogue reproduction"}
    from .event_audit import export_inputs
    export_inputs(destination / "event_audit", selected, parents, cfg, result)
    result["internal_files"] = [{"path": p.relative_to(destination).as_posix(), "bytes": p.stat().st_size,
                                "sha256": digest(p)} for p in sorted(destination.rglob("*")) if p.is_file()]
    atomic_json(destination / "data_manifest.json", result)
    for target, full in ((delta_zip, False), (full_zip, True)):
        if not target:
            continue
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, "x", allowZip64=True) as archive:
            for path in sorted(destination.rglob("*")):
                if path.is_file():
                    archive.write(path, "native_p0_shared/" + path.relative_to(destination).as_posix(),
                                  compress_type=zipfile.ZIP_DEFLATED)
            if full:
                for i, info in enumerate(external):
                    if i % 25 == 0 or i == len(external)-1:
                        print(f"[P0 export] packing {i+1}/{len(external)}: {info['native_relative']}", flush=True)
                    archive.write(source / info["native_relative"], "native_p0_shared/" + info["path"],
                                  compress_type=zipfile.ZIP_STORED)
    return result


def data_paths(data_dir, native_base=None, *, deep=False):
    root = Path(data_dir).resolve()
    manifest_path = root / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported P0 shared-data schema")
    files = {}
    for info in manifest["internal_files"]:
        files[info["path"]] = safe_join(root, info["path"])
    for info in manifest["external_files"]:
        bundled = safe_join(root, info["path"])
        if bundled.is_file():
            path = bundled
        elif native_base:
            path = safe_join(native_base, info["native_relative"])
        else:
            raise FileNotFoundError(f"Need full data bundle or --native-base: {info['path']}")
        files[info["path"]] = path
    for info in manifest["internal_files"] + manifest["external_files"]:
        path = files[info["path"]]
        if not path.is_file() or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Missing/truncated P0 shared file: {path}")
        if deep and digest(path) != info["sha256"]:
            raise ValueError(f"P0 shared checksum failed: {path}")
    if manifest["selection_implementation_fingerprint"] != _implementation_fingerprint():
        raise ValueError("Frozen production files changed; no cache is restamped")
    return manifest, files


def configure(data_dir, output_root, config_path, *, native_base=None, workers=64,
              partition="", account="", qos="", python=None, with_truth_posterior=False):
    manifest, files = data_paths(data_dir, native_base, deep=True)
    output_root = Path(output_root).resolve()
    roots = [Path(data_dir).resolve()]
    if native_base:
        roots.append(Path(native_base).resolve())
    if any(output_root == root or output_root.is_relative_to(root) for root in roots):
        raise ValueError("Output must be separate from immutable input roots")
    if workers < 1:
        raise ValueError("workers must be positive")
    cfg = {"schema": VERSION, "data_dir": str(Path(data_dir).resolve()),
           "native_base": str(Path(native_base).resolve()) if native_base else None,
           "output_dir": str(output_root), "data_manifest_sha256": digest(Path(data_dir) / "data_manifest.json"),
           "implementation_sha256": implementation_hash(), "random_seed": 20261106,
           "reference_radius_kpc": float(manifest["source_config"]["model_priors"]["native_reference_radius_kpc"]),
           "priors": {k: list(map(float, v)) for k, v in DEFAULT_PRIORS.items()},
           "parallel": {"workers": workers, "selection_parent_chunk": 128},
           "optimizer": {"starts": 12, "maxfev": 6000, "xtol": 2e-5, "ftol": 1e-10,
                         "minimum_converged": 2, "repeat_loglike_tolerance": .2},
           "pilot": {"nlive": 400, "dlogz": .5, "maxbatch": 0},
           "nested": {"nlive": 800, "dlogz": .2, "maxbatch": None,
                      "checkpoint_every": 600, "sample": "rwalk", "bound": "multi"},
           "audit": {"points": 64, "node_tolerance": .2, "time_tolerance": .25,
                     "rqmc_tolerance": .23, "event_tolerance": .2},
           "analysis": {"radii_kpc": [10., 12., 14.], "predictive_draws": 32,
                        "tail_thresholds_kpc": [.5, 1., 2., 4., 8.]},
           "with_truth_posterior": bool(with_truth_posterior),
           "with_mixture_reference": True,
           "slurm": {"python": python or sys.executable, "partition": partition,
                     "account": account, "qos": qos, "prepare_time": "04:00:00",
                     "reference_time": "72:00:00", "pilot_time": "120:00:00",
                     "audit_time": "48:00:00", "nested_time": "120:00:00",
                     "analysis_time": "12:00:00"}}
    # The eight shared priors must match the donor's physical contract.
    old = manifest["source_config"]["model_priors"]
    mapping = {"A0": ("native_A0_min_kpc", "native_A0_max_kpc"),
               "Rw": ("native_Rw_min_kpc", "native_Rw_max_kpc"),
               "beta": ("native_beta_min", "native_beta_max"),
               "h0": ("native_h0_min_kpc", "native_h0_max_kpc"),
               "Rf": ("native_Rf_min_kpc", "native_Rf_max_kpc")}
    for name, keys in mapping.items():
        cfg["priors"][name] = [float(old.get(keys[0], cfg["priors"][name][0])),
                                float(old.get(keys[1], cfg["priors"][name][1]))]
    twist = float(old["native_twist_max_rad_per_kpc"])
    cfg["priors"]["k_phi"] = [-twist, twist]
    from .event_audit import input_paths
    input_paths(cfg, manifest)
    config_path = Path(config_path)
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    if config_path.exists() and config_path.read_text(encoding="utf-8") != text:
        raise FileExistsError("Use a fresh config path; do not overwrite a started run")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(text, encoding="utf-8")
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_json(output_root / "input_verification.json", {"data_manifest_sha256": cfg["data_manifest_sha256"],
                "checksums_verified": True, "files": len(files), "source_id_order_sha256": manifest["source_id_order_sha256"]})
    return cfg


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    saved_implementation = cfg.get("implementation_sha256")
    legacy_compatible = (saved_implementation == COMPATIBLE_LEGACY_IMPLEMENTATION
                         and digest(Path(__file__).with_name("core.py")) == LEGACY_SAMPLING_CORE)
    if cfg.get("schema") != VERSION or (saved_implementation != implementation_hash() and not legacy_compatible):
        raise ValueError("P0 configuration/code contract changed; use matching code or a new run")
    if digest(Path(cfg["data_dir"]) / "data_manifest.json") != cfg["data_manifest_sha256"]:
        raise ValueError("P0 shared-data manifest changed")
    for name, pair in cfg["priors"].items():
        if len(pair) != 2 or not np.all(np.isfinite(pair)) or pair[0] >= pair[1]:
            raise ValueError(f"Invalid prior: {name}")
    if not (0 < cfg["priors"]["epsilon"][0] < cfg["priors"]["epsilon"][1] < 1
            and cfg["priors"]["kappa"][0] > 1):
        raise ValueError("Mixture priors must identify ordered components")
    return cfg


def contract(cfg):
    keys = ("schema", "data_manifest_sha256", "implementation_sha256", "random_seed",
            "reference_radius_kpc", "priors", "optimizer", "pilot", "nested", "audit")
    return hashlib.sha256(json.dumps({k: cfg[k] for k in keys}, sort_keys=True).encode()).hexdigest()


def _regular_part(path, manifest):
    columns = ["selection_parent_index", "selection_rqmc_scramble",
               "selection_rqmc_node_within_scramble", "R_kpc", "phi_rad", "Z_kpc", "logq_Z",
               "pdet", "pdet_time_coarse"]
    frame = pd.read_parquet(path, columns=columns)
    S, K = int(manifest["scrambles"]), int(manifest["nodes_per_scramble"])
    if S < 3 or K < 2 or K % 2 or len(frame) % (S * K):
        raise ValueError("Selection node design must contain complete regular parent groups")
    P = len(frame) // (S * K)
    parent = frame.selection_parent_index.to_numpy().reshape(P, S, K)
    indices = parent[:, 0, 0]
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Repeated parents within a selection part")
    if np.any(parent != indices[:, None, None]):
        raise ValueError("Selection parts do not contain contiguous complete parents")
    if not np.array_equal(frame.selection_rqmc_scramble.to_numpy().reshape(P, S, K),
                          np.broadcast_to(np.arange(S)[None, :, None], (P, S, K))):
        raise ValueError("Selection scramble order changed")
    if not np.array_equal(frame.selection_rqmc_node_within_scramble.to_numpy().reshape(P, S, K),
                          np.broadcast_to(np.arange(K)[None, None, :], (P, S, K))):
        raise ValueError("Selection within-scramble order changed")
    out = {k: frame[k].to_numpy().reshape(P, S, K) for k in columns if k != "selection_parent_index"}
    for name in ("pdet", "pdet_time_coarse"):
        if np.any((out[name] != 0) & (out[name] != 1)):
            raise ValueError("Nonbinary selection indicator")
    return indices.astype(int), out


def prepare(cfg):
    root = Path(cfg["output_dir"]) / "prepared"
    signature = contract(cfg)
    status = root / "prepared.json"
    if status.exists():
        old = json.loads(status.read_text())
        if old.get("contract") != signature:
            raise ValueError("Existing preparation belongs to another contract")
        return old
    manifest, files = data_paths(cfg["data_dir"], cfg.get("native_base"), deep=True)
    root.mkdir(parents=True, exist_ok=True)
    arrays = {}

    def store(name, value):
        path = root / (name + ".npy")
        np.save(path, value, allow_pickle=False)
        arrays[name] = {"path": path.name, "bytes": path.stat().st_size}

    for prefix, filename in (("truth", "truth_coordinates.npz"), ("parent", "parent_coordinates.npz")):
        with np.load(files[filename], allow_pickle=False) as table:
            for key, lower in (("R", "R"), ("phi", "phi"), ("Z", "Z")):
                store(prefix + "_" + lower, table[key])
    payload_path = files["native8/nested/likelihood_payload.npz"]
    with np.load(payload_path, allow_pickle=False) as original:
        for name, source in (("event_R", "coordinate_R_samples"), ("event_phi", "coordinate_phi_samples"),
                             ("event_Z", "coordinate_Z_samples"), ("event_logw", "coordinate_log_weights")):
            value = original[source]
            if value.ndim == 1:
                value = np.broadcast_to(value, original["coordinate_R_samples"].shape)
            store(name, value)
    pool_relative = "native8/" + manifest["pool_native_relative"]
    pool_manifest_path = files[pool_relative + "/manifest.json"]
    pool_manifest = json.loads(pool_manifest_path.read_text())
    parent_R = np.load(root / "parent_R.npy", mmap_mode="r")
    parent_phi = np.load(root / "parent_phi.npy", mmap_mode="r")
    P, S, K = int(pool_manifest["parent_count"]), int(pool_manifest["scrambles"]), int(pool_manifest["nodes_per_scramble"])
    seen = np.zeros(P, dtype=bool)
    active = np.zeros(P, dtype=bool)
    stable_full, stable_coarse = np.zeros(P, dtype=bool), np.zeros(P, dtype=bool)
    for i, part in enumerate(pool_manifest["parts"]):
        path = files[pool_relative + "/" + part["summary"]["path"]]
        indices, values = _regular_part(path, pool_manifest)
        if np.any(indices >= P) or np.any(indices < 0) or np.any(seen[indices]):
            raise ValueError("Duplicated/out-of-domain selection parents")
        seen[indices] = True
        for name, expected in (("R_kpc", parent_R[indices]), ("phi_rad", parent_phi[indices])):
            delta = values[name] - expected[:, None, None]
            if name == "phi_rad":
                delta = np.arctan2(np.sin(delta), np.cos(delta))
            if np.max(np.abs(delta)) > 1e-10:
                raise ValueError("Selection parent geometry differs from native input")
        full, coarse = values["pdet"], values["pdet_time_coarse"]
        mixed = (np.any(full != full[:, :1, :1], axis=(1, 2))
                 | np.any(coarse != coarse[:, :1, :1], axis=(1, 2)))
        active[indices] = mixed
        stable_full[indices[~mixed]] = full[~mixed, 0, 0].astype(bool)
        stable_coarse[indices[~mixed]] = coarse[~mixed, 0, 0].astype(bool)
        print(f"[P0 prepare] design scan {i+1}/{len(pool_manifest['parts'])}", flush=True)
    if not seen.all() or P != manifest["parent_count"] or P * S * K != pool_manifest["row_count"]:
        raise ValueError("Selection census incomplete")
    active_indices = np.flatnonzero(active)
    store("active_parent", active_indices)
    store("selection_R", parent_R[active])
    store("selection_phi", parent_phi[active])
    store("stable_full", stable_full)
    store("stable_coarse", stable_coarse)
    big = {}
    for name, dtype in (("selection_Z", "float64"), ("selection_logq", "float64"),
                        ("selection_full", "bool"), ("selection_coarse", "bool")):
        big[name] = np.lib.format.open_memmap(root / (name + ".npy"), mode="w+", dtype=dtype,
                                             shape=(len(active_indices), S, K))
    for i, part in enumerate(pool_manifest["parts"]):
        path = files[pool_relative + "/" + part["summary"]["path"]]
        indices, values = _regular_part(path, pool_manifest)
        keep = active[indices]
        target = np.searchsorted(active_indices, indices[keep])
        for name, source in (("selection_Z", "Z_kpc"), ("selection_logq", "logq_Z"),
                             ("selection_full", "pdet"), ("selection_coarse", "pdet_time_coarse")):
            big[name][target] = values[source][keep]
        print(f"[P0 prepare] array scan {i+1}/{len(pool_manifest['parts'])}", flush=True)
    for name, value in big.items():
        value.flush()
        path = root / (name + ".npy")
        arrays[name] = {"path": path.name, "bytes": path.stat().st_size}
    result = {"complete": True, "contract": signature, "arrays": arrays,
              "event_design": manifest["event_design"], "selected_count": manifest["selected_count"],
              "selection_parent_count": P, "selection_active_parents": len(active_indices),
              "selection_scrambles": S, "selection_nodes_per_scramble": K,
              "reference_radius_kpc": cfg["reference_radius_kpc"],
              "estimator": "original parent leave-one-scramble control, grouped algebraically; no detector recomputation"}
    # Publish completion only after a numerical regression against the frozen
    # row-wise control, which is independent for each parent block.
    atomic_json(status, result)
    try:
        from ..likelihood import crossfit_parent_detection_control
        from .core import components, density_at, control_sum
        summary = json.loads(files["baseline/nested_summary_native_twisted_warp_flare.json"].read_text())
        theta = np.array([summary["posterior_parameters"][n]["median"] for n in NAMES8])
        data = Prepared.load(root)
        count = min(8, len(active_indices))
        chosen = np.unique(np.linspace(0, len(active_indices) - 1, count).astype(int))
        mu, h = components(theta, data.selection_R[chosen], data.selection_phi[chosen], data.reference)
        logw = density_at(theta, "single", data.selection_Z[chosen], mu[:, None, None], h[:, None, None]) - data.selection_logq[chosen]
        d = data.selection_full[chosen]
        parent = np.broadcast_to(np.arange(len(chosen))[:, None, None], d.shape).ravel()
        scramble = np.broadcast_to(np.arange(S)[None, :, None], d.shape).ravel()
        c = crossfit_parent_detection_control(parent, scramble, d.ravel().astype(float), logw.ravel())
        frozen = float(np.sum(c + (d.ravel() - c) * np.exp(logw.ravel())))
        grouped = control_sum(logw, d)
        if not np.isclose(frozen, grouped, rtol=1e-11, atol=1e-9):
            raise ValueError("Grouped estimator differs from frozen production control")
        result["frozen_kernel_regression"] = {"pass": True, "parents": len(chosen),
                                               "absolute_sum_difference": abs(frozen - grouped)}
        from ..likelihood import LikelihoodPayload, loglike_resolved
        rows = np.unique(np.linspace(0, data.n-1, min(8, data.n)).astype(int))
        event = LikelihoodPayload(data.truth_R[rows], data.truth_phi[rows], data.truth_Z[rows],
            np.zeros(len(rows)), coordinate_R_samples=data.event_R[rows],
            coordinate_phi_samples=data.event_phi[rows], coordinate_Z_samples=data.event_Z[rows],
            coordinate_log_weights=data.event_logw[rows])
        frozen_event = loglike_resolved(theta, "native_twisted_warp_flare", event, use_selection=False)
        from scipy.special import logsumexp
        grouped_event = float(np.sum(logsumexp(density_at(theta, "single", data.event_Z[rows],
            *components(theta, data.event_R[rows], data.event_phi[rows], data.reference)) + data.event_logw[rows], axis=1)))
        if not np.isclose(frozen_event, grouped_event, rtol=1e-12, atol=1e-10):
            raise ValueError("Prepared coordinate integral differs from frozen likelihood")
        result["frozen_event_regression"] = {"pass": True, "sources": len(rows),
                                              "absolute_loglike_difference": abs(frozen_event-grouped_event)}
        atomic_json(status, result)
    except Exception:
        status.unlink(missing_ok=True)
        raise
    return result
