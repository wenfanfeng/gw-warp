from __future__ import annotations

import hashlib
import json

import numpy as np


def radial_analysis_domain(cfg) -> dict:
    """Return the common latent Galactocentric forecast domain.

    This is a recoverability-defined simulation domain, not a future
    observational selection on an unknown true radius.  The same half-open
    interval must be used for detected simulations, intrinsic parents, and
    selection normalization so a radial cut cannot create a data/selection
    mismatch.  Paper claims may stop further inside this boundary.
    """
    analysis = cfg.get("analysis", {}) or {}
    radial = analysis.get("radial_domain", {}) or {}
    enabled = bool(radial.get("enabled", False))
    lower = float(radial.get("R_min_kpc", 0.0))
    upper = float(radial.get("R_max_kpc", np.inf))
    if enabled and not (np.isfinite(lower) and np.isfinite(upper) and 0.0 <= lower < upper):
        raise ValueError(
            "analysis.radial_domain requires finite 0 <= R_min_kpc < R_max_kpc."
        )
    return {
        "enabled": enabled,
        "R_min_kpc": lower,
        "R_max_kpc": upper,
        "upper_bound": "exclusive",
        "detected_radius_column": str(
            radial.get("detected_radius_column", "R_true_kpc")
        ),
        "selection_radius_column": str(
            radial.get("selection_radius_column", "R_kpc")
        ),
    }


def radial_analysis_fingerprint(cfg) -> str:
    serial = json.dumps(
        radial_analysis_domain(cfg),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serial.encode("utf-8")).hexdigest()


def radial_domain_mask(frame, cfg, *, population: str) -> np.ndarray:
    domain = radial_analysis_domain(cfg)
    if not domain["enabled"]:
        return np.ones(len(frame), dtype=bool)
    if population == "detected":
        column = domain["detected_radius_column"]
    elif population == "selection":
        column = domain["selection_radius_column"]
    elif population == "intrinsic":
        column = next(
            (
                candidate
                for candidate in (
                    "R_original_kpc",
                    domain["selection_radius_column"],
                    "R_kpc",
                )
                if candidate in frame
            ),
            None,
        )
        if column is None and {"xGx", "yGx"}.issubset(frame.columns):
            radius = np.hypot(
                frame["xGx"].to_numpy(dtype=float),
                frame["yGx"].to_numpy(dtype=float),
            )
        elif column is None:
            raise KeyError(
                "The intrinsic catalogue lacks R_original_kpc, R_kpc, "
                "or xGx/yGx radial coordinates."
            )
    else:
        raise ValueError(
            "population must be 'detected', 'selection', or 'intrinsic'."
        )
    if population != "intrinsic" or column is not None:
        if column not in frame:
            raise KeyError(
                f"The {population} catalogue lacks radial-domain column {column!r}."
            )
        radius = frame[column].to_numpy(dtype=float)
    return (
        np.isfinite(radius)
        & (radius >= domain["R_min_kpc"])
        & (radius < domain["R_max_kpc"])
    )


def restrict_radial_analysis(frame, cfg, *, population: str):
    mask = radial_domain_mask(frame, cfg, population=population)
    return frame.loc[mask].reset_index(drop=True)
