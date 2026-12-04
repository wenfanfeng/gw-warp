from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .coordinates import heliocentric_ecliptic_to_galactocentric, sun_position_from_config


EXTERNAL_POSTERIOR_VERSION = "per-source-pe-importance-reweighting-v1"


def external_posterior_config(cfg):
    marginalization = (
        (cfg.get("inference", {}) or {}).get("coordinate_marginalization", {}) or {}
    )
    return marginalization.get("external_posterior_samples", {}) or {}


def external_posterior_enabled(cfg):
    return bool(external_posterior_config(cfg).get("enabled", False))


def file_sha256(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def external_posterior_fingerprint(cfg):
    external = external_posterior_config(cfg)
    if not bool(external.get("enabled", False)):
        return None
    path = Path(external["path"]).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    configured = external.get("sha256")
    actual = file_sha256(path)
    if configured and str(configured).lower() != actual:
        raise ValueError(
            f"External posterior SHA256 mismatch for {path}: "
            f"configured {configured}, actual {actual}."
        )
    if bool(external.get("require_sha256", True)) and not configured:
        raise ValueError(
            "Publication use of external posterior samples requires "
            "coordinate_marginalization.external_posterior_samples.sha256."
        )
    return actual


def _coordinate_columns(samples, cfg):
    direct = {"R_kpc", "phi_rad", "Z_kpc"}
    if direct.issubset(samples.columns):
        return (
            samples["R_kpc"].to_numpy(dtype=float),
            np.mod(samples["phi_rad"].to_numpy(dtype=float), 2.0 * np.pi),
            samples["Z_kpc"].to_numpy(dtype=float),
            "supplied_Galactocentric_R_phi_Z",
        )
    ecliptic = {"distance_kpc", "theta_ecl_rad", "phi_ecl_rad"}
    if ecliptic.issubset(samples.columns):
        R, phi, Z, _, _ = heliocentric_ecliptic_to_galactocentric(
            samples["distance_kpc"].to_numpy(dtype=float),
            samples["theta_ecl_rad"].to_numpy(dtype=float),
            samples["phi_ecl_rad"].to_numpy(dtype=float),
            sun_position_from_config(cfg),
        )
        return R, phi, Z, "transformed_D_theta_ecl_phi_ecl"
    raise KeyError(
        "External PE samples require either R_kpc/phi_rad/Z_kpc or "
        "distance_kpc/theta_ecl_rad/phi_ecl_rad."
    )


def _raw_log_weights(samples, external):
    if "log_importance_weight" in samples:
        values = samples["log_importance_weight"].to_numpy(dtype=float)
        method = "supplied_log_importance_weight"
    else:
        if "log_pe_prior" not in samples:
            if not bool(external.get("prior_uniform_in_R_phi_Z", False)):
                raise KeyError(
                    "External PE samples require log_pe_prior (or explicitly set "
                    "prior_uniform_in_R_phi_Z: true)."
                )
            prior = np.zeros(len(samples), dtype=float)
            prior_method = "declared_uniform_R_phi_Z"
        else:
            prior = samples["log_pe_prior"].to_numpy(dtype=float)
            prior_method = "supplied_log_pe_prior"
        sampling = (
            samples["log_sample_weight"].to_numpy(dtype=float)
            if "log_sample_weight" in samples
            else np.zeros(len(samples), dtype=float)
        )
        values = sampling - prior
        method = f"log_sample_weight_minus_{prior_method}"
    if not np.all(np.isfinite(values)):
        raise ValueError("External posterior importance weights must be finite.")
    return values, method


def load_external_coordinate_posteriors(det, cfg):
    """Load a fixed, source-aligned PE sample matrix for hierarchical inference.

    The long-form Parquet table must identify each source and carry either
    Galactocentric samples or heliocentric-ecliptic samples.  The returned
    weights implement ``p(theta|d)/pi_PE(theta)`` up to a source-wise constant.
    """
    external = external_posterior_config(cfg)
    if not bool(external.get("enabled", False)):
        return None
    if "source_id" not in det:
        raise KeyError("External posterior alignment requires source_id in the detected catalogue.")
    fingerprint = external_posterior_fingerprint(cfg)
    path = Path(external["path"]).expanduser()
    if path.suffix.lower() not in {".parquet", ".pq"}:
        raise ValueError("External posterior samples currently require long-form Parquet.")
    samples = pd.read_parquet(path)
    source_column = str(external.get("source_id_column", "source_id"))
    if source_column not in samples:
        raise KeyError(f"External posterior table is missing {source_column!r}.")
    samples = samples.copy()
    R, phi, Z, coordinate_method = _coordinate_columns(samples, cfg)
    samples["_R"] = R
    samples["_phi"] = phi
    samples["_Z"] = Z
    raw_log_weight, weight_method = _raw_log_weights(samples, external)
    samples["_log_weight"] = raw_log_weight
    required = int(external.get("samples_per_source", 512))
    minimum = int(external.get("minimum_samples_per_source", required))
    if required < 2 or minimum < 2 or minimum > required:
        raise ValueError(
            "External posterior samples_per_source must be >= minimum_samples_per_source >= 2."
        )
    source_ids = det["source_id"].to_numpy()
    grouped = {key: group for key, group in samples.groupby(source_column, sort=False)}
    missing = [source for source in source_ids if source not in grouped]
    if missing:
        raise ValueError(
            f"External posterior table has no samples for {len(missing)} detected "
            f"source(s), beginning with {missing[:8]}."
        )
    shape = (len(source_ids), required)
    matrices = {
        name: np.empty(shape, dtype=float)
        for name in ("R", "phi", "Z", "log_weight")
    }
    for row, source in enumerate(source_ids):
        group = grouped[source]
        if len(group) < minimum:
            raise ValueError(
                f"External posterior source {source!r} has {len(group)} samples; "
                f"minimum is {minimum}."
            )
        if len(group) >= required:
            # Deterministic approximately-even thinning retains tails without
            # adding another random seed to the hierarchical likelihood.
            chosen = np.floor(
                (np.arange(required) + 0.5) * len(group) / required
            ).astype(int)
            selected = group.iloc[chosen]
            valid = required
        else:
            selected = group
            valid = len(group)
        for name, column in (("R", "_R"), ("phi", "_phi"), ("Z", "_Z")):
            values = selected[column].to_numpy(dtype=float)
            matrices[name][row, :valid] = values
            if valid < required:
                matrices[name][row, valid:] = values[0]
        log_weight = selected["_log_weight"].to_numpy(dtype=float)
        log_weight -= logsumexp(log_weight)
        matrices["log_weight"][row, :valid] = log_weight
        if valid < required:
            matrices["log_weight"][row, valid:] = -np.inf
    if not all(
        np.all(np.isfinite(matrices[name]))
        for name in ("R", "phi", "Z")
    ):
        raise ValueError("External posterior coordinates must be finite.")
    method = (
        f"{EXTERNAL_POSTERIOR_VERSION}:{coordinate_method}:"
        f"{weight_method}:samples={required}:sha256={fingerprint}"
    )
    return (
        np.ascontiguousarray(matrices["R"]),
        np.ascontiguousarray(matrices["phi"]),
        np.ascontiguousarray(matrices["Z"]),
        np.ascontiguousarray(matrices["log_weight"]),
        method,
        "single_source_PE_prior_importance_reweighting",
    )
