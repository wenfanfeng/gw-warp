from __future__ import annotations

import numpy as np


DEFAULT_FRACTIONAL_DISTANCE_ERROR_MAX = 0.3


def information_quality_config(cfg):
    return ((cfg.get("selection", {}) or {}).get("information_quality", {}) or {})


def information_quality_mask(df, cfg, require_columns=True):
    """Return the exact Fisher-information cut shared by data and selection MC."""
    qcfg = information_quality_config(cfg)
    if not bool(qcfg.get("enabled", False)):
        return np.ones(len(df), dtype=bool)
    detector = str(qcfg.get("detector_set", "Network"))
    sigma_fdot_name = f"sigma_fdot_{detector}"
    frac_distance_name = f"fractional_distance_error_{detector}"
    clipped_name = f"fisher_n_clipped_{detector}"
    step_name = f"fisher_step_convergence_pass_{detector}"
    require_unclipped = bool(qcfg.get("require_unclipped_fisher", False))
    require_step_convergence = bool(
        qcfg.get("require_step_convergence", False)
    )
    fdot_name = next((name for name in ("f_gw_dot", "fdot", "f_dot", "dfdt") if name in df), None)
    missing = [name for name in (sigma_fdot_name, frac_distance_name) if name not in df]
    if require_unclipped and clipped_name not in df:
        missing.append(clipped_name)
    if require_step_convergence and step_name not in df:
        missing.append(step_name)
    if fdot_name is None:
        missing.append("f_gw_dot")
    if missing:
        if require_columns:
            raise KeyError(
                "Information-quality closure requires Fisher fdot and distance fields; "
                f"missing {sorted(missing)}."
            )
        return np.zeros(len(df), dtype=bool)
    fdot = np.abs(df[fdot_name].to_numpy(dtype=float))
    sigma_fdot = df[sigma_fdot_name].to_numpy(dtype=float)
    frac_distance = df[frac_distance_name].to_numpy(dtype=float)
    significance = fdot / np.maximum(sigma_fdot, np.finfo(float).tiny)
    mask = (
        np.isfinite(significance)
        & np.isfinite(frac_distance)
        & (significance > float(qcfg.get("fdot_significance_min", 3.0)))
        & (
            frac_distance
            < float(
                qcfg.get(
                    "fractional_distance_error_max",
                    DEFAULT_FRACTIONAL_DISTANCE_ERROR_MAX,
                )
            )
        )
    )
    if require_unclipped:
        clipped = df[clipped_name].to_numpy(dtype=float)
        mask &= np.isfinite(clipped) & (clipped == 0.0)
    if require_step_convergence:
        step_pass = df[step_name].to_numpy(dtype=bool)
        mask &= step_pass
    return mask


def information_quality_summary_columns(df, cfg):
    qcfg = information_quality_config(cfg)
    detector = str(qcfg.get("detector_set", "Network"))
    sigma_name = f"sigma_fdot_{detector}"
    distance_name = f"fractional_distance_error_{detector}"
    fdot_name = next((name for name in ("f_gw_dot", "fdot", "f_dot", "dfdt") if name in df), None)
    significance = np.full(len(df), np.nan)
    if fdot_name is not None and sigma_name in df:
        significance = np.abs(df[fdot_name].to_numpy(dtype=float)) / np.maximum(
            df[sigma_name].to_numpy(dtype=float), np.finfo(float).tiny
        )
    distance = (
        df[distance_name].to_numpy(dtype=float)
        if distance_name in df
        else np.full(len(df), np.nan)
    )
    return significance, distance
