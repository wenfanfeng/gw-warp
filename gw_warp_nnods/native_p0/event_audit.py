"""Resolution audit of the GW event integrals on fixed posterior support."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .. import likelihood
from ..coordinates import heliocentric_ecliptic_to_galactocentric, sun_position_from_config
from .core import components, density
from .shared import atomic_json, digest


METHOD = "full_event_resolution_v1"
INPUT_SCHEMA = "native-p0-event-audit-v1"
LEGACY_DATA_MANIFEST = "b1f3349168bde8d74325bdfbade93c5181b16ee459171d03d24996f0ed60f723"
INPUT_FILES = ("detected.parquet", "parent.parquet", "design.npz")
SOURCE_KEYS = ("selected_count", "parent_count", "source_id_order_sha256",
               "event_design", "payload_config_fingerprint")
OBSERVED = ("ln_distance_observed", "theta_observed_rad", "phi_ecl_observed_rad")


def export_inputs(destination, selected, parents, cfg, manifest):
    """Save the coordinate proposal and the two fine Sobol designs for future audits."""
    destination = Path(destination)
    mc = deepcopy(cfg["inference"]["coordinate_marginalization"])
    if likelihood.external_posterior_enabled(cfg):
        raise ValueError("The P0 event audit requires the frozen Fisher coordinate proposal")
    cov = likelihood._observational_covariance_array(selected)
    if cov is None:
        raise ValueError("Missing covariance for the P0 event audit")
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    factors = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.))[:, None, :]
    detected = selected.loc[:, ["source_id", *OBSERVED]].copy()
    position_names = {"r_original_kpc", "r_kpc", "r", "rgal_kpc", "phi_rad", "phigal_rad", "phi", "xgx", "ygx"}
    parent = parents.loc[:, [name for name in parents if name.lower() in position_names]].copy()
    for original, compact in ((selected, detected), (parents, parent)):
        compact["f_gw"] = likelihood._first_column(original, ("f_gw", "f0", "frequency"),
                                                   default=np.ones(len(original)))
        compact["chirp_mass"] = likelihood._chirp_mass_values(original)

    sobol = mc["scrambled_sobol"]
    if any(int(sobol[key]) != value for key, value in manifest["event_design"].items()):
        raise ValueError("Event audit node design differs from the frozen payload")
    sobol["nodes_per_scramble"] *= 4
    nested, logw, _ = likelihood._coordinate_standard_normal_nodes(mc, cfg)
    independent_offset = int(sobol.get("seed_offset", 271828)) + 104729
    sobol["seed_offset"] = independent_offset
    independent, independent_logw, _ = likelihood._coordinate_standard_normal_nodes(mc, cfg)
    np.testing.assert_array_equal(logw, independent_logw)

    destination.mkdir(parents=True, exist_ok=True)
    detected.to_parquet(destination / INPUT_FILES[0], compression="zstd", index=False)
    parent.to_parquet(destination / INPUT_FILES[1], compression="zstd", index=False)
    np.savez_compressed(destination / INPUT_FILES[2], nested=nested, independent=independent,
                        logw=logw, factors=factors)
    metadata = {"schema": INPUT_SCHEMA, **{key: manifest[key] for key in SOURCE_KEYS},
                "source_config": {"spatial_model": cfg["spatial_model"], "inference": {"coordinate_marginalization":
                    {"distance_bounds_kpc": mc.get("distance_bounds_kpc", [1e-4, 500.]),
                     "parent_prior": mc.get("parent_prior", {})}}},
                "independent_seed_offset": independent_offset,
                "files": {name: digest(destination / name) for name in INPUT_FILES}}
    atomic_json(destination / "manifest.json", metadata)


def input_paths(cfg, manifest):
    root = Path(cfg["data_dir"]) / "event_audit"
    if not (root / "manifest.json").is_file() and cfg["data_manifest_sha256"] == LEGACY_DATA_MANIFEST:
        root = Path(__file__).resolve().parents[2] / "data/native_p0_event_audit"
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing P0 event-audit inputs at {root}; use the matching code and shared-data release")
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("schema") != INPUT_SCHEMA or any(info.get(key) != manifest[key] for key in SOURCE_KEYS):
        raise ValueError("Event-audit inputs do not match the frozen likelihood payload")
    for name in INPUT_FILES:
        if digest(root / name) != info["files"][name]:
            raise ValueError(f"Event-audit input checksum failed: {root / name}")
    return root, info


def coordinate_block(rows, parent, cfg, factors, nodes, logw):
    """Use the same coordinate transform, distance bounds and empirical weights as the frozen payload."""
    mean = rows.loc[:, list(OBSERVED)].to_numpy(float)
    samples = mean[:, None, :] + np.einsum("nij,kj->nki", factors, nodes)
    mc = cfg["inference"]["coordinate_marginalization"]
    lnD = np.clip(samples[:, :, 0], *np.log(mc["distance_bounds_kpc"]))
    theta, phi_ecl = likelihood._canonicalize_ecliptic_angles(samples[:, :, 1], samples[:, :, 2])
    R, phi, Z, _, _ = heliocentric_ecliptic_to_galactocentric(np.exp(lnD), theta, phi_ecl, sun_position_from_config(cfg))
    weights, _ = likelihood._parent_prior_log_weights(rows, parent, R, phi, lnD, theta, logw, cfg)
    return R, phi, Z, weights


def frozen_prefix(values, scrambles, size):
    return values.reshape(len(values), scrambles, 4 * size)[:, :, :size].reshape(len(values), -1)


def matched_block(rows, parent, cfg, factors, nodes, logw, saved, scrambles, size):
    arrays = coordinate_block(rows, parent, cfg, factors, nodes, logw)

    def matches(new, old):
        return np.logical_and.reduce([np.all(np.isclose(frozen_prefix(x, scrambles, size), y, rtol=1e-9, atol=1e-9), axis=1)
                                      for x, y in zip(new[:3], old[:3])])

    pending = np.flatnonzero(~matches(arrays, saved))
    reoriented = len(pending)
    # Match the frozen orientations for the nested design. The independent
    # design uses the factors stored at export and is independent of LAPACK here.
    for signs in list(product((1, -1), repeat=3))[1:]:
        if not len(pending):
            break
        candidate_factors = factors[pending] * signs
        new = coordinate_block(rows.iloc[pending], parent, cfg, candidate_factors, nodes, logw)
        good = matches(new, [a[pending] for a in saved])
        for values, candidate in zip(arrays, new):
            values[pending[good]] = candidate[good]
        pending = pending[~good]
    if len(pending):
        raise ValueError(f"Could not reproduce the frozen coordinate design for {len(pending)} sources in a block")

    prefix = [frozen_prefix(x, scrambles, size) for x in arrays]
    prefix[3] = prefix[3] - logsumexp(prefix[3], axis=1, keepdims=True)
    max_difference = []
    for generated, original in zip(prefix, saved):
        np.testing.assert_allclose(generated, original, rtol=1e-9, atol=1e-9, err_msg="Frozen event prefix mismatch")
        finite = np.isfinite(original)
        max_difference.append(float(np.max(np.abs(generated[finite] - original[finite]))))
    return arrays, reoriented, max_difference


def weighted_density(theta, profile, arrays, weight, reference):
    R, phi, Z, _ = arrays
    midplane, height = components(theta, R, phi, reference)
    scaled = -2. * np.abs((Z - midplane) / height)
    narrow = np.exp(scaled)
    narrow /= (1. + narrow) ** 2
    if profile == "double":
        epsilon, kappa = theta[8:10]
        broad = np.exp(scaled / kappa)
        broad /= (1. + broad) ** 2
        narrow *= 1. - epsilon
        narrow += (epsilon / kappa) * broad
    narrow *= 2. * weight / height
    return narrow


def nested_totals(values, shape, *, logarithmic=False):
    combine = logsumexp if logarithmic else np.sum
    groups = combine(values.reshape(shape), axis=(1, 3))
    return np.column_stack((combine(groups[:, :2], axis=1), combine(groups[:, :4], axis=1),
                            combine(groups, axis=1), groups[:, 0], groups[:, 1]))


def block_integrals(theta, profile, nested, independent, weights, mass, shape, reference):
    sums = nested_totals(weighted_density(theta, profile, nested, weights[0], reference), shape)
    valid = mass > 0.
    if np.all(sums[valid] > np.finfo(float).tiny):
        logs = np.log(sums, where=valid, out=np.zeros_like(sums))
    else:
        logs = nested_totals(density(theta, profile, *nested[:3], reference) + nested[3], shape, logarithmic=True)
    nested_logs = np.where(valid, logs - np.log(np.where(valid, mass, 1.)), np.nan).sum(axis=0)
    other = weighted_density(theta, profile, independent, weights[1], reference).sum(axis=1)
    if np.all(other > np.finfo(float).tiny):
        independent_log = np.log(other).sum()
    else:
        independent_log = logsumexp(density(theta, profile, *independent[:3], reference) + independent[3], axis=1).sum()
    return np.r_[nested_logs[:3], independent_log, nested_logs[3:]]


def evaluate(cfg, data, manifest, points, profile):
    """Evaluate complete 1x, 2x and two 4x event designs and retain half-node diagnostics."""
    root, info = input_paths(cfg, manifest)
    design = data.metadata["event_design"]
    if design != info["event_design"]:
        raise ValueError("Prepared event design differs from event-audit inputs")
    scrambles, size = design["scrambles"], design["nodes_per_scramble"]
    n = scrambles * size
    det, parent = (pd.read_parquet(root / name) for name in INPUT_FILES[:2])
    source_hash = hashlib.sha256("\n".join(det.source_id.astype(str)).encode()).hexdigest()
    if (len(det) != info["selected_count"] or len(det) != data.n or len(parent) != info["parent_count"]
            or source_hash != info["source_id_order_sha256"]):
        raise ValueError("Event-audit source order or parent census differs from the frozen catalogue")
    with np.load(root / INPUT_FILES[2], allow_pickle=False) as arrays:
        nodes, independent_nodes, logw, factors = (arrays[key] for key in ("nested", "independent", "logw", "factors"))
    if (nodes.shape != (4 * n, 3) or independent_nodes.shape != nodes.shape or logw.shape != (4 * n,)
            or factors.shape != (data.n, 3, 3) or np.array_equal(nodes, independent_nodes)):
        raise ValueError("Incomplete or duplicated fine event designs")

    totals = np.zeros((len(points), 6))
    reoriented, max_difference = 0, np.zeros(4)
    started = time.monotonic()
    workers = min(6, int(cfg["parallel"]["workers"]), len(points))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, data.n, 128):
            sl = slice(start, min(start + 128, data.n))
            rows = det.iloc[sl]
            saved = data.event_R[sl], data.event_phi[sl], data.event_Z[sl], data.event_logw[sl]
            nested, corrected, difference = matched_block(rows, parent, info["source_config"], factors[sl],
                                                          nodes, logw, saved, scrambles, size)
            reoriented += corrected
            max_difference = np.maximum(max_difference, difference)
            independent = coordinate_block(rows, parent, info["source_config"], factors[sl], independent_nodes, logw)
            weights = np.exp(nested[3]), np.exp(independent[3])
            shape = (len(rows), scrambles, 8, size // 2)
            mass = nested_totals(weights[0], shape)
            if not np.all(mass[:, :3] > 0.):
                raise ValueError("A complete event design has zero empirical weight")

            def integrals(theta):
                return block_integrals(theta, profile, nested, independent, weights, mass, shape, data.reference)

            totals += np.asarray(list(pool.map(integrals, points)))
            if start % 2048 == 0 or sl.stop == data.n:
                print(f"[P0 event audit] {sl.stop}/{data.n} sources after {time.monotonic() - started:.1f}s", flush=True)

    if not np.isfinite(totals[:, :4]).all():
        raise FloatingPointError("Nonfinite complete event integral")
    labels = (str(n), str(2 * n), str(4 * n), f"{4 * n}_independent")
    provenance = {"input_manifest_sha256": digest(root / "manifest.json"), "source_count": data.n,
                  "node_counts": [n, 2 * n, 4 * n, 4 * n], "independent_seed_offset": info["independent_seed_offset"],
                  "frozen_prefix_max_difference_R_phi_Z_logw": max_difference.tolist(),
                  "eigenbasis_sign_corrected_sources": reoriented,
                  "elapsed_seconds": time.monotonic() - started}
    return labels, totals, provenance
