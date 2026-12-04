from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import gaussian_kde

from .analysis_domain import radial_analysis_domain, restrict_radial_analysis
from .likelihood import (
    BOUNDS,
    LikelihoodPayload,
    log_alpha,
    log_population_density_Z,
    log_sech2_pdf,
    native_twisted_components,
    parameter_names,
    prior_transform,
)
from .model_registry import NATIVE_RECOVERY_MODEL
from .native_morphology import (
    _fit_native_parent_model,
    _native_bins,
    _posterior_curves,
    native_parent_truth,
    require_native_case,
)
from .quality import information_quality_mask
from .utils import save_figure_pdf


NATIVE_FLARE_DIAGNOSTIC_VERSION = "native-flare-population-layers-v5"


def _normalised_weights(samples: pd.DataFrame) -> np.ndarray:
    logwt = samples["logwt"].to_numpy(dtype=float)
    finite = np.isfinite(logwt)
    if not np.any(finite):
        raise ValueError("Native nested samples contain no finite log weights.")
    weights = np.zeros(len(samples), dtype=float)
    weights[finite] = np.exp(logwt[finite] - np.max(logwt[finite]))
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Native nested sample weights cannot be normalised.")
    return weights / total


def _weighted_quantile(values, weights, probabilities):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    use = np.isfinite(values) & np.isfinite(weights) & (weights >= 0.0)
    values, weights = values[use], weights[use]
    if len(values) == 0 or float(np.sum(weights)) <= 0.0:
        raise ValueError("Weighted quantile received no finite positive-weight values.")
    order = np.argsort(values, kind="mergesort")
    values, weights = values[order], weights[order]
    cdf = (np.cumsum(weights) - 0.5 * weights) / np.sum(weights)
    return np.interp(probabilities, cdf, values, left=values[0], right=values[-1])


def _source_subset(parent: pd.DataFrame, detected: pd.DataFrame, label: str) -> pd.DataFrame:
    if "source_id" not in parent or "source_id" not in detected:
        raise KeyError(f"{label} requires source_id in parent and detected catalogues.")
    parent_id = parent["source_id"].astype(str)
    detected_id = detected["source_id"].astype(str)
    if parent_id.duplicated().any() or detected_id.duplicated().any():
        raise ValueError(f"{label} source_id values must be unique.")
    requested = set(detected_id)
    subset = parent.loc[parent_id.isin(requested)].copy()
    if len(subset) != len(requested):
        missing = len(requested) - len(subset)
        raise ValueError(f"{label} could not match {missing} detected source_id values to parent.")
    return subset.reset_index(drop=True)


def _truth_coordinates(table: pd.DataFrame):
    if {"R_original_kpc", "phi_rad", "Z_original_kpc"}.issubset(table.columns):
        return (
            table["R_original_kpc"].to_numpy(dtype=float),
            np.mod(table["phi_rad"].to_numpy(dtype=float), 2.0 * np.pi),
            table["Z_original_kpc"].to_numpy(dtype=float),
        )
    if {"xGx", "yGx", "zGx"}.issubset(table.columns):
        x = table["xGx"].to_numpy(dtype=float)
        y = table["yGx"].to_numpy(dtype=float)
        return np.hypot(x, y), np.mod(np.arctan2(y, x), 2.0 * np.pi), table[
            "zGx"
        ].to_numpy(dtype=float)
    raise KeyError("Native truth-coordinate diagnostics require original R/phi/Z or xGx/yGx/zGx.")


def _truth_loglike(theta, R, phi, Z, payload: LikelihoodPayload, use_selection: bool):
    value = float(
        np.sum(
            log_population_density_Z(
                theta,
                NATIVE_RECOVERY_MODEL,
                R,
                phi,
                Z,
            )
        )
    )
    if use_selection:
        correction = log_alpha(theta, NATIVE_RECOVERY_MODEL, payload)
        if not np.isfinite(correction):
            return -np.inf
        value -= len(R) * correction
    return value if np.isfinite(value) else -np.inf


def _coordinate_flare_mode(
    initial,
    R,
    phi,
    Z,
    payload,
    *,
    label,
    use_selection,
    maxiter,
    max_sweeps,
    log_tolerance,
    scalar_xatol,
):
    """Iterate deterministic log(h0)/log(Rf) coordinate optimisations.

    The six warp parameters remain at their formal posterior medians.  This is
    deliberately a diagnostic coordinate mode, not a replacement posterior.
    Iterating both coordinates avoids retaining the stale h0 value from a
    single h0-then-Rf sweep when the two flare parameters are correlated.
    """
    theta = np.asarray(initial, dtype=float).copy()
    if int(max_sweeps) < 2:
        raise ValueError("Native flare coordinate optimisation requires at least two sweeps.")
    if float(log_tolerance) <= 0.0 or float(scalar_xatol) <= 0.0:
        raise ValueError("Native flare coordinate optimisation tolerances must be positive.")

    history = []
    converged = False
    previous_loglike = _truth_loglike(
        theta, R, phi, Z, payload, use_selection
    )
    for sweep in range(1, int(max_sweeps) + 1):
        previous_flare = theta[6:8].copy()
        for index in (6, 7):
            lower, upper = BOUNDS[NATIVE_RECOVERY_MODEL][index]

            def objective(log_value):
                candidate = theta.copy()
                candidate[index] = np.exp(log_value)
                loglike = _truth_loglike(
                    candidate,
                    R,
                    phi,
                    Z,
                    payload,
                    use_selection,
                )
                if not np.isfinite(loglike):
                    return np.finfo(float).max
                return -loglike / max(len(R), 1)

            result = minimize_scalar(
                objective,
                bounds=(np.log(lower), np.log(upper)),
                method="bounded",
                options={"xatol": float(scalar_xatol), "maxiter": int(maxiter)},
            )
            if not result.success or not np.isfinite(result.x):
                raise RuntimeError(
                    f"Native flare coordinate optimisation failed for parameter index {index}: "
                    f"{result.message}"
                )
            theta[index] = np.exp(result.x)

        current_loglike = _truth_loglike(
            theta, R, phi, Z, payload, use_selection
        )
        maximum_log_step = float(
            np.max(np.abs(np.log(theta[6:8]) - np.log(previous_flare)))
        )
        history.append(
            {
                "sweep": sweep,
                "h0": float(theta[6]),
                "Rf": float(theta[7]),
                "maximum_log_coordinate_step": maximum_log_step,
                "delta_loglike_per_event": float(
                    (current_loglike - previous_loglike) / max(len(R), 1)
                ),
            }
        )
        print(
            f"[native flare] {label}: sweep={sweep}, "
            f"h0={theta[6]:.8g}, Rf={theta[7]:.8g}, "
            f"max_log_step={maximum_log_step:.6g}, "
            f"delta_loglike_per_event={history[-1]['delta_loglike_per_event']:.6g}",
            flush=True,
        )
        previous_loglike = current_loglike
        if maximum_log_step <= float(log_tolerance):
            converged = True
            break

    joint_refinement = {
        "used": False,
        "converged": converged,
        "rounds": [],
    }
    if not converged:
        # Strong h0-Rf correlations can make alternating one-dimensional
        # updates converge very slowly. Use their last point as a warm start
        # for a bounded two-dimensional Powell refinement, then verify the
        # result with another exact coordinate sweep. The scientific
        # stationarity tolerance is unchanged.
        joint_refinement["used"] = True
        pre_refinement_loglike = previous_loglike
        log_bounds = [
            tuple(np.log(BOUNDS[NATIVE_RECOVERY_MODEL][index]))
            for index in (6, 7)
        ]
        refinement_xatol = max(
            min(float(scalar_xatol) * 0.2, 1.0e-4),
            1.0e-8,
        )
        refinement_maxiter = max(100, int(maxiter) * 8)
        for refinement_round in range(1, 4):

            def joint_objective(log_values):
                candidate = theta.copy()
                candidate[6:8] = np.exp(np.asarray(log_values, dtype=float))
                loglike = _truth_loglike(
                    candidate,
                    R,
                    phi,
                    Z,
                    payload,
                    use_selection,
                )
                if not np.isfinite(loglike):
                    return np.finfo(float).max
                return -loglike / max(len(R), 1)

            joint_result = minimize(
                joint_objective,
                np.log(theta[6:8]),
                method="Powell",
                bounds=log_bounds,
                options={
                    "maxiter": refinement_maxiter,
                    "xtol": refinement_xatol,
                    "ftol": 1.0e-12,
                    "disp": False,
                },
            )
            if not joint_result.success or not np.all(np.isfinite(joint_result.x)):
                raise RuntimeError(
                    "Native flare joint h0/Rf refinement failed after slow coordinate "
                    f"convergence: {joint_result.message}"
                )
            theta[6:8] = np.exp(joint_result.x)
            joint_theta = theta[6:8].copy()

            # Verify stationarity with the same exact scalar subproblems used
            # by the original coordinate diagnostic.
            for index in (6, 7):
                lower, upper = BOUNDS[NATIVE_RECOVERY_MODEL][index]

                def validation_objective(log_value):
                    candidate = theta.copy()
                    candidate[index] = np.exp(log_value)
                    loglike = _truth_loglike(
                        candidate,
                        R,
                        phi,
                        Z,
                        payload,
                        use_selection,
                    )
                    if not np.isfinite(loglike):
                        return np.finfo(float).max
                    return -loglike / max(len(R), 1)

                validation = minimize_scalar(
                    validation_objective,
                    bounds=(np.log(lower), np.log(upper)),
                    method="bounded",
                    options={
                        "xatol": refinement_xatol,
                        "maxiter": max(48, int(maxiter) * 2),
                    },
                )
                if not validation.success or not np.isfinite(validation.x):
                    raise RuntimeError(
                        "Native flare stationarity validation failed for parameter "
                        f"index {index}: {validation.message}"
                    )
                theta[index] = np.exp(validation.x)

            maximum_log_step = float(
                np.max(np.abs(np.log(theta[6:8]) - np.log(joint_theta)))
            )
            current_loglike = _truth_loglike(
                theta, R, phi, Z, payload, use_selection
            )
            record = {
                "round": refinement_round,
                "success": True,
                "iterations": int(getattr(joint_result, "nit", 0)),
                "function_evaluations": int(getattr(joint_result, "nfev", 0)),
                "h0": float(theta[6]),
                "Rf": float(theta[7]),
                "stationarity_maximum_log_coordinate_step": maximum_log_step,
                "loglike_per_event": float(current_loglike / max(len(R), 1)),
                "delta_loglike_per_event": float(
                    (current_loglike - pre_refinement_loglike) / max(len(R), 1)
                ),
            }
            joint_refinement["rounds"].append(record)
            pre_refinement_loglike = current_loglike
            print(
                f"[native flare] {label}: joint_refinement={refinement_round}, "
                f"h0={theta[6]:.8g}, Rf={theta[7]:.8g}, "
                f"stationarity_max_log_step={maximum_log_step:.6g}",
                flush=True,
            )
            if maximum_log_step <= float(log_tolerance):
                converged = True
                joint_refinement["converged"] = True
                break

        if not converged:
            raise RuntimeError(
                "Native flare h0/Rf joint refinement did not satisfy the unchanged "
                f"stationarity tolerance {log_tolerance:.6g}; final maximum "
                f"log-coordinate step={maximum_log_step:.6g}."
            )
    return theta, {
        "converged": True,
        "sweeps": len(history),
        "maximum_log_coordinate_step": float(maximum_log_step),
        "final_delta_loglike_per_event": joint_refinement["rounds"][-1][
            "delta_loglike_per_event"
        ]
        if joint_refinement["used"]
        else history[-1]["delta_loglike_per_event"],
        "joint_refinement": joint_refinement,
        "history": history,
    }


def _native_theta_to_unit(theta):
    """Invert the implemented native prior transform for stable optimisation."""
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (8,):
        raise ValueError("Native joint optimisation requires an eight-parameter vector.")
    unit = np.empty(8, dtype=float)
    for index, (lower, upper) in enumerate(BOUNDS[NATIVE_RECOVERY_MODEL][:6]):
        unit[index] = (theta[index] - lower) / (upper - lower)
    unit[6] = np.log(theta[6] / BOUNDS[NATIVE_RECOVERY_MODEL][6][0]) / np.log(
        BOUNDS[NATIVE_RECOVERY_MODEL][6][1] / BOUNDS[NATIVE_RECOVERY_MODEL][6][0]
    )
    unit[7] = np.log(theta[7] / BOUNDS[NATIVE_RECOVERY_MODEL][7][0]) / np.log(
        BOUNDS[NATIVE_RECOVERY_MODEL][7][1] / BOUNDS[NATIVE_RECOVERY_MODEL][7][0]
    )
    return np.clip(unit, 0.0, 1.0)


def _joint_native_mode(
    initial_points,
    R,
    phi,
    Z,
    payload,
    *,
    label,
    maxiter,
    xtol,
    ftol,
):
    """Multi-start Powell mode for all eight native coordinates.

    Unit-prior coordinates put the heterogeneous physical parameters on a
    common numerical scale.  This remains an analysis-only deterministic mode,
    not a posterior or an evidence calculation.
    """
    if len(R) == 0:
        raise ValueError("Native joint optimisation received no parent coordinates.")
    results = []
    for start_index, initial in enumerate(initial_points):
        unit_initial = _native_theta_to_unit(initial)

        def objective(unit):
            theta = prior_transform(np.clip(unit, 0.0, 1.0), NATIVE_RECOVERY_MODEL)
            loglike = _truth_loglike(theta, R, phi, Z, payload, False)
            if not np.isfinite(loglike):
                return np.finfo(float).max
            return -loglike / len(R)

        result = minimize(
            objective,
            unit_initial,
            method="Powell",
            bounds=[(0.0, 1.0)] * 8,
            options={
                "maxiter": int(maxiter),
                "xtol": float(xtol),
                "ftol": float(ftol),
                "disp": False,
            },
        )
        theta = prior_transform(
            np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0),
            NATIVE_RECOVERY_MODEL,
        )
        loglike = _truth_loglike(theta, R, phi, Z, payload, False)
        record = {
            "start_index": start_index,
            "success": bool(result.success),
            "message": str(result.message),
            "iterations": int(getattr(result, "nit", 0)),
            "function_evaluations": int(getattr(result, "nfev", 0)),
            "loglike_per_event": float(loglike / len(R)),
            "theta": [float(value) for value in theta],
        }
        print(
            f"[native flare] {label}: start={start_index}, "
            f"success={record['success']}, nit={record['iterations']}, "
            f"nfev={record['function_evaluations']}, "
            f"loglike_per_event={record['loglike_per_event']:.9g}",
            flush=True,
        )
        results.append((loglike, theta, record))

    finite_results = [item for item in results if np.isfinite(item[0])]
    if not finite_results:
        raise RuntimeError(f"All {label} optimisations failed.")
    best_loglike, best_theta, best_record = max(finite_results, key=lambda item: item[0])
    if not best_record["success"]:
        raise RuntimeError(
            f"The best {label} optimisation did not converge: "
            f"{best_record['message']}"
        )
    return best_theta, {
        "converged": True,
        "method": "Powell in unit-prior coordinates",
        "selected_start_index": best_record["start_index"],
        "loglike_per_event": float(best_loglike / len(R)),
        "starts": [record for _, _, record in results],
    }


def _radial_masks(R, split_radius):
    R = np.asarray(R, dtype=float)
    split_radius = float(split_radius)
    if not np.isfinite(split_radius):
        raise ValueError("Native flare radial split must be finite.")
    return {
        "full": np.ones(len(R), dtype=bool),
        "inner": R < split_radius,
        "outer": R >= split_radius,
    }


def _profile_grid(values, references, bounds, points):
    finite = np.asarray([value for value in references if np.isfinite(value) and value > 0.0])
    if len(finite) == 0:
        raise ValueError("Native flare profile has no finite positive reference values.")
    lower = max(float(bounds[0]), float(np.min(finite)) * 0.70)
    upper = min(float(bounds[1]), float(np.max(finite)) * 1.30)
    if lower >= upper:
        lower, upper = map(float, bounds)
    grid = np.geomspace(lower, upper, int(points))
    return np.unique(np.r_[grid, np.asarray(values, dtype=float), finite])


def _posterior_log_density(values, weights, grid):
    values = np.asarray(values, dtype=float)
    grid = np.asarray(grid, dtype=float)
    use = np.isfinite(values) & (values > 0.0) & np.isfinite(weights) & (weights > 0.0)
    if np.count_nonzero(use) < 3:
        return np.full(len(grid), np.nan)
    log_values = np.log(values[use])
    try:
        density_log_coordinate = gaussian_kde(log_values, weights=weights[use])(
            np.log(grid)
        )
        density = density_log_coordinate / grid
    except (ValueError, np.linalg.LinAlgError):
        density = np.full(len(grid), np.nan)
    valid = np.isfinite(density) & (density > 0.0)
    output = np.full(len(grid), np.nan)
    if np.any(valid):
        output[valid] = np.log(density[valid]) - np.max(np.log(density[valid]))
    return output


def _evaluate_profiles(
    grid,
    parameter_index,
    definitions,
    payload,
    workers,
):
    def evaluate(value):
        row = {}
        for label, definition in definitions.items():
            theta = definition["mode"].copy()
            theta[parameter_index] = value
            row[label] = _truth_loglike(
                theta,
                definition["R"],
                definition["phi"],
                definition["Z"],
                payload,
                definition["use_selection"],
            )
        return row

    if int(workers) <= 1:
        values = [evaluate(value) for value in grid]
    else:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            values = list(pool.map(evaluate, grid))
    profiles = {}
    for label in definitions:
        profile = np.asarray([item[label] for item in values], dtype=float)
        if not np.any(np.isfinite(profile)):
            raise RuntimeError(
                f"Native flare likelihood profile {label!r} contains no finite values."
            )
        profiles[label] = profile - np.nanmax(profile)
    return profiles


def _descriptive_fit_table(fits):
    names = parameter_names(NATIVE_RECOVERY_MODEL)
    rows = []
    for role, theta in fits.items():
        for name, value in zip(names, theta):
            rows.append({"sample_role": role, "parameter": name, "value": float(value)})
    return pd.DataFrame(rows)


def _fit_height(theta, R):
    return native_twisted_components(np.asarray(theta, dtype=float), R)[2]


def _conditional_binwise_sech2_scale(
    z0,
    cos_coefficient,
    sin_coefficient,
    phi,
    Z,
    *,
    height_bounds,
    maxiter,
):
    """Fit one sech2 scale while retaining the descriptive local warp."""
    phi = np.asarray(phi, dtype=float)
    Z = np.asarray(Z, dtype=float)
    mu = (
        float(z0)
        + float(cos_coefficient) * np.cos(phi)
        + float(sin_coefficient) * np.sin(phi)
    )

    def objective(log_height):
        height = float(np.exp(log_height))
        return -float(np.mean(log_sech2_pdf(Z, mu, height)))

    result = minimize_scalar(
        objective,
        bounds=tuple(np.log(np.asarray(height_bounds, dtype=float))),
        method="bounded",
        options={"xatol": 1.0e-8, "maxiter": int(maxiter)},
    )
    if not result.success or not np.isfinite(result.x):
        raise RuntimeError(
            "Native binwise conditional sech2 scale optimisation failed: "
            f"{result.message}"
        )
    height = float(np.exp(result.x))
    return height, float(-result.fun)


def _joint_binwise_sech2_mode(
    initial,
    phi,
    Z,
    *,
    height_bounds,
    coefficient_abs_max,
    maxiter,
):
    """Fit local z0, m=1 coefficients, and sech2 height by unbinned MLE."""
    phi = np.asarray(phi, dtype=float)
    Z = np.asarray(Z, dtype=float)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    initial = np.asarray(initial, dtype=float)
    if initial.shape != (4,) or initial[3] <= 0.0:
        raise ValueError("Native binwise sech2 initial point must be (z0, a1, b1, h>0).")
    n_event = max(len(Z), 1)

    def objective_and_gradient(values):
        z0, cos_coefficient, sin_coefficient, log_height = values
        height = float(np.exp(log_height))
        mu = z0 + cos_coefficient * cos_phi + sin_coefficient * sin_phi
        u = (Z - mu) / height
        tanh_u = np.tanh(u)
        loglike = float(np.sum(log_sech2_pdf(Z, mu, height)))
        gradient_loglike = np.asarray(
            [
                np.sum(2.0 * tanh_u / height),
                np.sum(2.0 * tanh_u * cos_phi / height),
                np.sum(2.0 * tanh_u * sin_phi / height),
                np.sum(-1.0 + 2.0 * u * tanh_u),
            ],
            dtype=float,
        )
        return -loglike / n_event, -gradient_loglike / n_event

    bound = float(coefficient_abs_max)
    bounds = [
        (-bound, bound),
        (-bound, bound),
        (-bound, bound),
        tuple(np.log(np.asarray(height_bounds, dtype=float))),
    ]
    values0 = np.r_[initial[:3], np.log(initial[3])]
    result = minimize(
        objective_and_gradient,
        values0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1.0e-12, "gtol": 1.0e-8},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(
            "Native binwise joint sech2 optimisation failed: "
            f"{result.message}"
        )
    mode = np.asarray(
        [result.x[0], result.x[1], result.x[2], np.exp(result.x[3])],
        dtype=float,
    )
    return mode, {
        "converged": True,
        "iterations": int(getattr(result, "nit", 0)),
        "function_evaluations": int(getattr(result, "nfev", 0)),
        "gradient_maximum_absolute": float(np.max(np.abs(result.jac))),
        "loglike_per_event": float(-result.fun),
        "height_at_lower_bound": bool(
            np.isclose(mode[3], height_bounds[0], rtol=0.0, atol=1.0e-5)
        ),
        "height_at_upper_bound": bool(
            np.isclose(mode[3], height_bounds[1], rtol=0.0, atol=1.0e-5)
        ),
    }


def _weighted_exponential_height_fit(R, height, count):
    """Fit h(R)=h0 exp((R-R0)/Rf) with the native count weighting."""
    R = np.asarray(R, dtype=float)
    height = np.asarray(height, dtype=float)
    count = np.asarray(count, dtype=float)
    use = (
        np.isfinite(R)
        & np.isfinite(height)
        & (height > 0.0)
        & np.isfinite(count)
        & (count > 0.0)
    )
    if np.count_nonzero(use) < 2:
        raise ValueError("At least two supported bins are required for an exponential fit.")
    x = R[use] - 8.178
    design = np.column_stack((np.ones(np.count_nonzero(use)), x))
    weights = np.sqrt(count[use] / np.max(count[use]))
    weighted_design = design * weights[:, None]
    weighted_log_height = np.log(height[use]) * weights
    coefficients, *_ = np.linalg.lstsq(
        weighted_design,
        weighted_log_height,
        rcond=None,
    )
    intercept, slope = coefficients
    return {
        "h0": float(np.exp(intercept)),
        "Rf": float(1.0 / slope) if slope > 0.0 else None,
        "log_height_slope_per_kpc": float(slope),
        "n_bins": int(np.count_nonzero(use)),
        "n_sources": int(np.sum(count[use])),
    }


def _binwise_vertical_diagnostics(
    populations,
    truth_tables,
    *,
    height_bounds,
    coefficient_abs_max,
    maxiter,
):
    """Compare robust and unbinned sech2 scales in identical radial bins."""
    rows = []
    for role, population in populations.items():
        R, phi, Z = _truth_coordinates(population)
        finite = np.isfinite(R) & np.isfinite(phi) & np.isfinite(Z)
        for truth_row in truth_tables[role].itertuples(index=False):
            use = (
                finite
                & (R >= float(truth_row.R_low_kpc))
                & (R < float(truth_row.R_high_kpc))
            )
            count = int(np.count_nonzero(use))
            if count != int(truth_row.n_parent):
                raise ValueError(
                    f"Native binwise diagnostic count mismatch for {role} at "
                    f"{truth_row.R_low_kpc:g}--{truth_row.R_high_kpc:g} kpc: "
                    f"{count} != {truth_row.n_parent}."
                )
            local_phi = phi[use]
            local_Z = Z[use]
            descriptive_mu = (
                float(truth_row.z0_kpc)
                + float(truth_row.a1_cos_kpc) * np.cos(local_phi)
                + float(truth_row.b1_sin_kpc) * np.sin(local_phi)
            )
            mad_height = float(truth_row.scale_height_kpc)
            mad_loglike_per_event = float(
                np.mean(log_sech2_pdf(local_Z, descriptive_mu, mad_height))
            )
            conditional_height, conditional_loglike_per_event = (
                _conditional_binwise_sech2_scale(
                    truth_row.z0_kpc,
                    truth_row.a1_cos_kpc,
                    truth_row.b1_sin_kpc,
                    local_phi,
                    local_Z,
                    height_bounds=height_bounds,
                    maxiter=maxiter,
                )
            )
            joint_mode, joint_metadata = _joint_binwise_sech2_mode(
                np.asarray(
                    [
                        truth_row.z0_kpc,
                        truth_row.a1_cos_kpc,
                        truth_row.b1_sin_kpc,
                        conditional_height,
                    ],
                    dtype=float,
                ),
                local_phi,
                local_Z,
                height_bounds=height_bounds,
                coefficient_abs_max=coefficient_abs_max,
                maxiter=maxiter,
            )
            joint_amplitude = float(np.hypot(joint_mode[1], joint_mode[2]))
            joint_phase = float(np.arctan2(-joint_mode[1], joint_mode[2]))
            rows.append(
                {
                    "sample_role": role,
                    "R_low_kpc": float(truth_row.R_low_kpc),
                    "R_high_kpc": float(truth_row.R_high_kpc),
                    "R_kpc": float(truth_row.R_kpc),
                    "n_parent": count,
                    "mad_scale_height_kpc": mad_height,
                    "conditional_sech2_height_kpc": conditional_height,
                    "joint_sech2_height_kpc": float(joint_mode[3]),
                    "conditional_to_mad_ratio": conditional_height / mad_height,
                    "joint_to_mad_ratio": float(joint_mode[3]) / mad_height,
                    "joint_to_conditional_ratio": float(joint_mode[3])
                    / conditional_height,
                    "descriptive_z0_kpc": float(truth_row.z0_kpc),
                    "descriptive_a1_cos_kpc": float(truth_row.a1_cos_kpc),
                    "descriptive_b1_sin_kpc": float(truth_row.b1_sin_kpc),
                    "joint_z0_kpc": float(joint_mode[0]),
                    "joint_a1_cos_kpc": float(joint_mode[1]),
                    "joint_b1_sin_kpc": float(joint_mode[2]),
                    "joint_warp_amplitude_kpc": joint_amplitude,
                    "joint_warp_phase_rad": joint_phase,
                    "mad_loglike_per_event": mad_loglike_per_event,
                    "conditional_loglike_per_event": conditional_loglike_per_event,
                    "joint_loglike_per_event": joint_metadata[
                        "loglike_per_event"
                    ],
                    "conditional_minus_mad_loglike_per_event": (
                        conditional_loglike_per_event - mad_loglike_per_event
                    ),
                    "joint_minus_conditional_loglike_per_event": (
                        joint_metadata["loglike_per_event"]
                        - conditional_loglike_per_event
                    ),
                    "joint_converged": joint_metadata["converged"],
                    "joint_iterations": joint_metadata["iterations"],
                    "joint_function_evaluations": joint_metadata[
                        "function_evaluations"
                    ],
                    "joint_gradient_maximum_absolute": joint_metadata[
                        "gradient_maximum_absolute"
                    ],
                    "joint_height_at_lower_bound": joint_metadata[
                        "height_at_lower_bound"
                    ],
                    "joint_height_at_upper_bound": joint_metadata[
                        "height_at_upper_bound"
                    ],
                }
            )
    table = pd.DataFrame(rows)
    fit_rows = []
    estimators = {
        "robust_mad_after_local_ols_warp": "mad_scale_height_kpc",
        "conditional_sech2_at_local_ols_warp": "conditional_sech2_height_kpc",
        "joint_sech2_local_warp_and_height": "joint_sech2_height_kpc",
    }
    for role, role_table in table.groupby("sample_role", sort=False):
        for estimator, column in estimators.items():
            fit = _weighted_exponential_height_fit(
                role_table["R_kpc"],
                role_table[column],
                role_table["n_parent"],
            )
            fit_rows.append(
                {
                    "sample_role": role,
                    "scale_estimator": estimator,
                    **fit,
                }
            )
    return table, pd.DataFrame(fit_rows)


def make_native_flare_diagnostic(
    parent,
    detected,
    payload: LikelihoodPayload,
    cfg,
    outdir,
    nested_dir,
):
    """Decompose native flare disagreement without rerunning formal nested sampling."""
    require_native_case(cfg)
    outdir, nested_dir = Path(outdir), Path(nested_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    diagnostic_cfg = ((cfg.get("native_recovery", {}) or {}).get("flare_diagnostic", {}) or {})
    points = int(diagnostic_cfg.get("profile_grid_points", 41))
    maxiter = int(diagnostic_cfg.get("coordinate_mode_maxiter", 24))
    max_sweeps = int(diagnostic_cfg.get("coordinate_mode_max_sweeps", 12))
    log_tolerance = float(diagnostic_cfg.get("coordinate_mode_log_tolerance", 1.0e-3))
    scalar_xatol = float(diagnostic_cfg.get("coordinate_scalar_xatol", 5.0e-4))
    radial_split = float(
        diagnostic_cfg.get("radial_split_kpc", float(_native_bins(cfg)[0]))
    )
    formal_radial_domain = radial_analysis_domain(cfg)
    joint_cfg = diagnostic_cfg.get("joint_8d_optimisation", {}) or {}
    joint_maxiter = int(joint_cfg.get("maxiter", 240))
    joint_xtol = float(joint_cfg.get("xtol", 2.0e-4))
    joint_ftol = float(joint_cfg.get("ftol", 1.0e-9))
    binwise_cfg = diagnostic_cfg.get("binwise_sech2", {}) or {}
    binwise_enabled = bool(binwise_cfg.get("enabled", True))
    binwise_height_bounds = tuple(
        map(float, binwise_cfg.get("height_bounds_kpc", [0.01, 50.0]))
    )
    binwise_coefficient_abs_max = float(
        binwise_cfg.get("coefficient_abs_max_kpc", 50.0)
    )
    binwise_maxiter = int(binwise_cfg.get("maxiter", 500))
    workers = int(
        os.environ.get(
            "GW_WARP_FLARE_PROFILE_WORKERS",
            diagnostic_cfg.get("workers", 4),
        )
    )
    if points < 15:
        raise ValueError("native_recovery.flare_diagnostic.profile_grid_points must be at least 15.")
    if workers < 1:
        raise ValueError("Native flare diagnostic workers must be positive.")
    if joint_maxiter < 1 or joint_xtol <= 0.0 or joint_ftol <= 0.0:
        raise ValueError("Native flare joint optimisation settings must be positive.")
    if not binwise_enabled:
        raise ValueError(
            "The v5 native flare diagnostic requires binwise_sech2.enabled=true."
        )
    if (
        len(binwise_height_bounds) != 2
        or binwise_height_bounds[0] <= 0.0
        or binwise_height_bounds[0] >= binwise_height_bounds[1]
        or binwise_coefficient_abs_max <= 0.0
        or binwise_maxiter < 1
    ):
        raise ValueError("Native binwise sech2 optimisation settings are invalid.")
    if not payload.has_selection:
        raise ValueError("Native flare diagnostic requires the formal selection arrays.")

    samples_path = nested_dir / f"nested_samples_{NATIVE_RECOVERY_MODEL}.csv"
    summary_path = nested_dir / f"nested_summary_{NATIVE_RECOVERY_MODEL}.json"
    if not samples_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Native flare diagnostic requires completed formal nested outputs.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not bool(summary.get("scientific_valid", False)):
        raise ValueError("Native nested summary is not scientifically valid.")
    if not bool(summary.get("selection_used_in_likelihood", False)):
        raise ValueError("Native formal posterior did not use selection correction.")
    samples = pd.read_csv(samples_path)
    names = parameter_names(NATIVE_RECOVERY_MODEL)
    required_sample_columns = {*names, "logwt"}
    if not required_sample_columns.issubset(samples.columns):
        raise KeyError(
            f"Native samples lack {sorted(required_sample_columns.difference(samples.columns))}."
        )
    weights = _normalised_weights(samples)
    posterior_quantiles = {
        name: _weighted_quantile(
            samples[name].to_numpy(dtype=float),
            weights,
            [0.00135, 0.16, 0.5, 0.84, 0.99865],
        )
        for name in names
    }
    posterior_median = np.asarray(
        [posterior_quantiles[name][2] for name in names], dtype=float
    )

    detected_domain = restrict_radial_analysis(detected, cfg, population="detected")
    quality = information_quality_mask(detected_domain, cfg, require_columns=True)
    quality_detected = detected_domain.loc[quality].reset_index(drop=True)
    if len(quality_detected) != len(payload.R):
        raise ValueError(
            "Quality-selected detected count does not match the formal likelihood payload."
        )
    detected_parent = _source_subset(parent, detected_domain, "SNR-detected truth")
    quality_parent = _source_subset(parent, quality_detected, "quality-selected truth")
    parent_domain = restrict_radial_analysis(parent, cfg, population="intrinsic")

    populations = {
        "full_parent": parent,
        "snr_detected_truth": detected_parent,
        "quality_selected_truth": quality_parent,
    }
    truth_tables = {}
    fits = {}
    for role, table in populations.items():
        truth = native_parent_truth(table, cfg)
        truth.insert(0, "sample_role", role)
        truth_tables[role] = truth
        fits[role] = _fit_native_parent_model(truth.drop(columns="sample_role"))
    pd.concat(truth_tables.values(), ignore_index=True).to_csv(
        outdir / "native_flare_population_layers.csv", index=False
    )
    binwise_vertical, binwise_exponential_fits = _binwise_vertical_diagnostics(
        populations,
        truth_tables,
        height_bounds=binwise_height_bounds,
        coefficient_abs_max=binwise_coefficient_abs_max,
        maxiter=binwise_maxiter,
    )
    binwise_vertical.to_csv(
        outdir / "native_flare_binwise_sech2.csv", index=False
    )
    binwise_exponential_fits.to_csv(
        outdir / "native_flare_binwise_exponential_fits.csv", index=False
    )

    R_truth, phi_truth, Z_truth = _truth_coordinates(quality_parent)
    finite_truth = np.isfinite(R_truth) & np.isfinite(phi_truth) & np.isfinite(Z_truth)
    R_truth, phi_truth, Z_truth = (
        R_truth[finite_truth],
        phi_truth[finite_truth],
        Z_truth[finite_truth],
    )
    if len(R_truth) != len(payload.R):
        raise ValueError("Quality-selected truth coordinates are incomplete.")

    R_parent, phi_parent, Z_parent = _truth_coordinates(parent_domain)
    finite_parent = np.isfinite(R_parent) & np.isfinite(phi_parent) & np.isfinite(Z_parent)
    R_parent, phi_parent, Z_parent = (
        R_parent[finite_parent],
        phi_parent[finite_parent],
        Z_parent[finite_parent],
    )
    if len(R_parent) == 0:
        raise ValueError("The formal radial domain contains no finite full-parent coordinates.")
    radial_masks = _radial_masks(R_parent, radial_split)
    if not np.any(radial_masks["inner"]) or not np.any(radial_masks["outer"]):
        raise ValueError(
            "Native flare radial split must leave non-empty inner and outer parent samples."
        )

    optimisation_options = {
        "maxiter": maxiter,
        "max_sweeps": max_sweeps,
        "log_tolerance": log_tolerance,
        "scalar_xatol": scalar_xatol,
    }

    radial_modes = {}
    radial_optimisations = {}
    for role, mask in radial_masks.items():
        initial = posterior_median.copy()
        if role in {"full", "outer"}:
            initial[6:] = fits["full_parent"][6:]
        mode, optimisation = _coordinate_flare_mode(
            initial,
            R_parent[mask],
            phi_parent[mask],
            Z_parent[mask],
            payload,
            label=f"full-parent {role} radial truth likelihood",
            use_selection=False,
            **optimisation_options,
        )
        radial_modes[role] = mode
        radial_optimisations[role] = optimisation
    full_parent_mode = radial_modes["full"]
    inner_parent_mode = radial_modes["inner"]
    outer_parent_mode = radial_modes["outer"]

    full_parent_joint_mode, joint_optimisation = _joint_native_mode(
        [posterior_median, fits["full_parent"], full_parent_mode],
        R_parent,
        phi_parent,
        Z_parent,
        payload,
        label="full-parent joint eight-dimensional truth likelihood",
        maxiter=joint_maxiter,
        xtol=joint_xtol,
        ftol=joint_ftol,
    )
    outer_mask = radial_masks["outer"]
    outer_parent_joint_mode, outer_joint_optimisation = _joint_native_mode(
        [posterior_median, fits["full_parent"], outer_parent_mode],
        R_parent[outer_mask],
        phi_parent[outer_mask],
        Z_parent[outer_mask],
        payload,
        label="outer-parent joint eight-dimensional truth likelihood",
        maxiter=joint_maxiter,
        xtol=joint_xtol,
        ftol=joint_ftol,
    )

    event_initial = posterior_median.copy()
    event_initial[6:] = fits["quality_selected_truth"][6:]
    event_mode, event_optimisation = _coordinate_flare_mode(
        event_initial,
        R_truth,
        phi_truth,
        Z_truth,
        payload,
        label="quality-selected event-only truth likelihood",
        use_selection=False,
        **optimisation_options,
    )
    selection_mode, selection_optimisation = _coordinate_flare_mode(
        posterior_median,
        R_truth,
        phi_truth,
        Z_truth,
        payload,
        label="quality-selected selection-corrected truth likelihood",
        use_selection=True,
        **optimisation_options,
    )
    fits["full_parent_likelihood_coordinate_mode"] = full_parent_mode
    fits["inner_parent_likelihood_coordinate_mode"] = inner_parent_mode
    fits["outer_parent_likelihood_coordinate_mode"] = outer_parent_mode
    fits["outer_parent_joint_8d_likelihood_mode"] = outer_parent_joint_mode
    fits["full_parent_joint_8d_likelihood_mode"] = full_parent_joint_mode
    fits["truth_event_only_coordinate_mode"] = event_mode
    fits["truth_selection_corrected_coordinate_mode"] = selection_mode
    fits["formal_measurement_posterior_median"] = posterior_median
    _descriptive_fit_table(fits).to_csv(
        outdir / "native_flare_population_fits.csv", index=False
    )

    radial_mode_rows = []
    radial_loglike_per_event = {}
    radial_bounds = {
        "full_parent_fixed_warp": (
            formal_radial_domain["R_min_kpc"],
            formal_radial_domain["R_max_kpc"],
        ),
        "inner_parent_fixed_warp": (
            formal_radial_domain["R_min_kpc"],
            radial_split,
        ),
        "outer_parent_fixed_warp": (
            radial_split,
            formal_radial_domain["R_max_kpc"],
        ),
        "outer_parent_joint_8d": (
            radial_split,
            formal_radial_domain["R_max_kpc"],
        ),
        "full_parent_joint_8d": (
            formal_radial_domain["R_min_kpc"],
            formal_radial_domain["R_max_kpc"],
        ),
    }
    radial_mode_definitions = {
        "full_parent_fixed_warp": (
            full_parent_mode,
            radial_masks["full"],
            "flare_coordinate_mode_at_formal_warp",
        ),
        "inner_parent_fixed_warp": (
            inner_parent_mode,
            radial_masks["inner"],
            "flare_coordinate_mode_at_formal_warp",
        ),
        "outer_parent_fixed_warp": (
            outer_parent_mode,
            radial_masks["outer"],
            "flare_coordinate_mode_at_formal_warp",
        ),
        "outer_parent_joint_8d": (
            outer_parent_joint_mode,
            radial_masks["outer"],
            "joint_eight_parameter_mode",
        ),
        "full_parent_joint_8d": (
            full_parent_joint_mode,
            radial_masks["full"],
            "joint_eight_parameter_mode",
        ),
    }
    for role, (theta, mask, optimisation_type) in radial_mode_definitions.items():
        loglike_per_event = float(
            _truth_loglike(
                theta,
                R_parent[mask],
                phi_parent[mask],
                Z_parent[mask],
                payload,
                False,
            )
            / np.count_nonzero(mask)
        )
        radial_loglike_per_event[role] = loglike_per_event
        row = {
            "sample_role": role,
            "optimisation_type": optimisation_type,
            "R_min_kpc": float(radial_bounds[role][0]),
            "R_max_kpc_exclusive": float(radial_bounds[role][1]),
            "n_parent": int(np.count_nonzero(mask)),
            "loglike_per_event": loglike_per_event,
        }
        row.update({name: float(value) for name, value in zip(names, theta)})
        radial_mode_rows.append(row)
    pd.DataFrame(radial_mode_rows).to_csv(
        outdir / "native_flare_radial_modes.csv", index=False
    )

    profile_rows = []
    grids = {}
    profile_values = {}
    for name, index in (("h0", 6), ("Rf", 7)):
        q = posterior_quantiles[name]
        grid = _profile_grid(
            [full_parent_mode[index], event_mode[index], selection_mode[index]],
            [
                fits["full_parent"][index],
                fits["snr_detected_truth"][index],
                fits["quality_selected_truth"][index],
                full_parent_mode[index],
                event_mode[index],
                selection_mode[index],
                q[0],
                q[-1],
            ],
            BOUNDS[NATIVE_RECOVERY_MODEL][index],
            points,
        )
        likelihood_profiles = _evaluate_profiles(
            grid,
            index,
            {
                "full_parent": {
                    "mode": full_parent_mode,
                    "R": R_parent,
                    "phi": phi_parent,
                    "Z": Z_parent,
                    "use_selection": False,
                },
                "event_only": {
                    "mode": event_mode,
                    "R": R_truth,
                    "phi": phi_truth,
                    "Z": Z_truth,
                    "use_selection": False,
                },
                "selection_corrected": {
                    "mode": selection_mode,
                    "R": R_truth,
                    "phi": phi_truth,
                    "Z": Z_truth,
                    "use_selection": True,
                },
            },
            payload,
            workers,
        )
        posterior_density = _posterior_log_density(
            samples[name].to_numpy(dtype=float), weights, grid
        )
        grids[name] = grid
        profile_values[name] = (
            likelihood_profiles["full_parent"],
            likelihood_profiles["event_only"],
            likelihood_profiles["selection_corrected"],
            posterior_density,
        )
        for value, full_value, event_value, corrected_value, density_value in zip(
            grid,
            likelihood_profiles["full_parent"],
            likelihood_profiles["event_only"],
            likelihood_profiles["selection_corrected"],
            posterior_density,
        ):
            profile_rows.append(
                {
                    "parameter": name,
                    "value": float(value),
                    "full_parent_truth_delta_loglike": float(full_value),
                    "truth_event_only_delta_loglike": float(event_value),
                    "truth_selection_corrected_delta_loglike": float(corrected_value),
                    "formal_posterior_delta_log_density": float(density_value),
                }
            )
    pd.DataFrame(profile_rows).to_csv(
        outdir / "native_flare_profile_slices.csv", index=False
    )

    R_plot = np.linspace(float(_native_bins(cfg)[0]), float(_native_bins(cfg)[-1]), 240)
    posterior_curves = _posterior_curves(samples, R_plot)["height"]
    height_curves = {role: _fit_height(theta, R_plot) for role, theta in fits.items()}

    fig = plt.figure(figsize=(10.4, 4.8))
    grid_spec = fig.add_gridspec(1, 3, width_ratios=(1.45, 1.0, 1.0), wspace=0.34)
    curve_axis = fig.add_subplot(grid_spec[0, 0])
    curve_axis.fill_between(
        R_plot,
        posterior_curves[0],
        posterior_curves[4],
        color="#dbeafe",
        alpha=0.88,
        label=r"formal posterior 95% credible",
    )
    curve_axis.fill_between(
        R_plot,
        posterior_curves[1],
        posterior_curves[3],
        color="#60a5fa",
        alpha=0.52,
        label=r"formal posterior 68% credible",
    )
    curve_axis.plot(
        R_plot,
        posterior_curves[2],
        color="#1d4ed8",
        lw=1.6,
        label="formal measurement-marginalized median",
    )
    curve_axis.plot(
        R_plot,
        height_curves["full_parent"],
        "--",
        color="#dc2626",
        lw=1.35,
        label="full-parent descriptive fit",
    )
    curve_axis.plot(
        R_plot,
        height_curves["full_parent_likelihood_coordinate_mode"],
        color="#991b1b",
        lw=1.25,
        ls=":",
        label="full-parent likelihood coordinate mode",
    )
    curve_axis.plot(
        R_plot,
        height_curves["snr_detected_truth"],
        color="#7c3aed",
        lw=1.2,
        label="SNR-detected truth fit",
    )
    curve_axis.plot(
        R_plot,
        height_curves["quality_selected_truth"],
        color="#059669",
        lw=1.2,
        label="quality-selected truth fit",
    )
    curve_axis.plot(
        R_plot,
        height_curves["truth_event_only_coordinate_mode"],
        color="#f59e0b",
        lw=1.15,
        ls=":",
        label="truth event-only coordinate mode",
    )
    curve_axis.plot(
        R_plot,
        height_curves["truth_selection_corrected_coordinate_mode"],
        color="#111827",
        lw=1.15,
        ls="-.",
        label="truth selection-corrected coordinate mode",
    )
    curve_axis.set_xlabel(r"Galactocentric $R$ [kpc]")
    curve_axis.set_ylabel(r"$h_z(R)$ [kpc]")
    curve_axis.grid(alpha=0.18)
    curve_axis.legend(frameon=False, fontsize=6.2, loc="upper left")

    profile_axes = [fig.add_subplot(grid_spec[0, 1]), fig.add_subplot(grid_spec[0, 2])]
    floor = float(diagnostic_cfg.get("delta_loglike_floor", -20.0))
    labels = {"h0": r"$h_0$ [kpc]", "Rf": r"$R_{\mathrm{f}}$ [kpc]"}
    for axis, name, index in zip(profile_axes, ("h0", "Rf"), (6, 7)):
        grid = grids[name]
        full_parent_profile, event, corrected, posterior_density = profile_values[name]
        axis.plot(
            grid,
            np.maximum(full_parent_profile, floor),
            color="#991b1b",
            lw=1.35,
            label="full-parent truth likelihood",
        )
        axis.plot(
            grid,
            np.maximum(event, floor),
            color="#f59e0b",
            lw=1.35,
            label="truth event-only",
        )
        axis.plot(
            grid,
            np.maximum(corrected, floor),
            color="#111827",
            lw=1.35,
            ls="-.",
            label="truth selection-corrected",
        )
        axis.plot(
            grid,
            np.maximum(posterior_density, floor),
            color="#1d4ed8",
            lw=1.35,
            label="formal posterior density",
        )
        axis.axvline(
            fits["full_parent"][index], color="#dc2626", lw=1.0, ls="--",
            label="full-parent fit",
        )
        axis.axvline(
            fits["quality_selected_truth"][index], color="#059669", lw=1.0, ls=":",
            label="quality-selected fit",
        )
        # The physical parameter ranges are compact; a linear axis avoids the
        # overlapping scientific-notation ticks produced by Matplotlib's
        # default logarithmic formatter in the previous diagnostic.
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
        axis.set_xlabel(labels[name])
        axis.set_ylim(floor, 0.7)
        axis.grid(alpha=0.18)
    profile_axes[0].set_ylabel(r"relative log density / log likelihood")
    profile_axes[0].legend(frameon=False, fontsize=6.2, loc="lower left")
    fig.suptitle("Native flare diagnostic: population layers and conditional likelihood slices")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    save_figure_pdf(fig, outdir / "native_flare_diagnostic.pdf")
    plt.close(fig)

    radial_display = [
        ("full_parent", "outer-bin descriptive", "#dc2626", "--"),
        ("inner_parent_likelihood_coordinate_mode", "inner, fixed warp", "#f59e0b", ":"),
        ("outer_parent_likelihood_coordinate_mode", "outer, fixed warp", "#059669", "-"),
        ("outer_parent_joint_8d_likelihood_mode", "outer, joint 8-D", "#0891b2", "--"),
        ("full_parent_likelihood_coordinate_mode", "full, fixed warp", "#991b1b", ":"),
        ("full_parent_joint_8d_likelihood_mode", "full, joint 8-D", "#7c3aed", "-."),
        ("truth_selection_corrected_coordinate_mode", "selected, selection-corrected", "#111827", "-."),
        ("formal_measurement_posterior_median", "formal posterior median", "#1d4ed8", "-"),
    ]
    radial_fig = plt.figure(figsize=(11.6, 5.2))
    radial_spec = radial_fig.add_gridspec(
        1, 3, width_ratios=(1.65, 1.0, 1.0), wspace=0.30
    )
    radial_curve_axis = radial_fig.add_subplot(radial_spec[0, 0])
    radial_curve_axis.fill_between(
        R_plot,
        posterior_curves[0],
        posterior_curves[4],
        color="#dbeafe",
        alpha=0.72,
        label="formal posterior 95% credible",
    )
    for role, label, color, linestyle in radial_display:
        radial_curve_axis.plot(
            R_plot,
            height_curves[role],
            color=color,
            ls=linestyle,
            lw=1.5,
            label=label,
        )
    radial_curve_axis.set_xlabel(r"Galactocentric $R$ [kpc]")
    radial_curve_axis.set_ylabel(r"$h_z(R)$ [kpc]")
    radial_curve_axis.grid(alpha=0.18)
    radial_curve_axis.legend(frameon=False, fontsize=6.4, loc="upper left")

    y = np.arange(len(radial_display), dtype=float)
    labels_radial = [item[1] for item in radial_display]
    h0_axis = radial_fig.add_subplot(radial_spec[0, 1])
    rf_axis = radial_fig.add_subplot(radial_spec[0, 2], sharey=h0_axis)
    for axis, index, xlabel in (
        (h0_axis, 6, r"$h_0$ [kpc]"),
        (rf_axis, 7, r"$R_{\mathrm{f}}$ [kpc]"),
    ):
        for position, (role, _, color, _) in zip(y, radial_display):
            axis.scatter(
                fits[role][index],
                position,
                s=34,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )
        axis.set_xlabel(xlabel)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.grid(axis="x", alpha=0.20)
        axis.set_ylim(len(radial_display) - 0.5, -0.5)
    h0_axis.set_yticks(y, labels_radial, fontsize=7.0)
    rf_axis.tick_params(axis="y", labelleft=False)
    radial_fig.suptitle(
        "Native flare diagnostic: radial support and warp-flare coupling"
    )
    radial_fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_figure_pdf(radial_fig, outdir / "native_flare_radial_diagnostic.pdf")
    plt.close(radial_fig)

    full_binwise = binwise_vertical.loc[
        binwise_vertical["sample_role"] == "full_parent"
    ].sort_values("R_kpc")
    full_binwise_fits = {
        row.scale_estimator: row
        for row in binwise_exponential_fits.loc[
            binwise_exponential_fits["sample_role"] == "full_parent"
        ].itertuples(index=False)
    }

    def binwise_fit_curve(estimator):
        row = full_binwise_fits[estimator]
        return float(row.h0) * np.exp(
            float(row.log_height_slope_per_kpc) * (R_plot - 8.178)
        )

    binwise_fig, binwise_axes = plt.subplots(1, 3, figsize=(11.6, 4.2))
    binwise_curve_axis, binwise_ratio_axis, binwise_gain_axis = binwise_axes
    binwise_curve_axis.fill_between(
        R_plot,
        posterior_curves[0],
        posterior_curves[4],
        color="#dbeafe",
        alpha=0.82,
        label="formal posterior 95% credible",
    )
    binwise_curve_axis.plot(
        R_plot,
        posterior_curves[2],
        color="#1d4ed8",
        lw=1.45,
        label="formal posterior median",
    )
    binwise_styles = (
        (
            "robust_mad_after_local_ols_warp",
            "mad_scale_height_kpc",
            "robust MAD after local OLS warp",
            "#dc2626",
            "o",
            "--",
        ),
        (
            "conditional_sech2_at_local_ols_warp",
            "conditional_sech2_height_kpc",
            r"unbinned $\mathrm{sech}^2$ MLE, OLS warp fixed",
            "#f59e0b",
            "s",
            ":",
        ),
        (
            "joint_sech2_local_warp_and_height",
            "joint_sech2_height_kpc",
            r"joint unbinned $\mathrm{sech}^2$ MLE",
            "#059669",
            "^",
            "-.",
        ),
    )
    for estimator, column, label, color, marker, linestyle in binwise_styles:
        binwise_curve_axis.scatter(
            full_binwise["R_kpc"],
            full_binwise[column],
            s=31,
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
        binwise_curve_axis.plot(
            R_plot,
            binwise_fit_curve(estimator),
            color=color,
            lw=1.25,
            ls=linestyle,
            label=label,
        )
    outer_plot = R_plot >= radial_split
    binwise_curve_axis.plot(
        R_plot[outer_plot],
        height_curves["outer_parent_joint_8d_likelihood_mode"][outer_plot],
        color="#0891b2",
        lw=1.35,
        ls=(0, (5, 2)),
        label="global outer-disk joint 8-D mode",
    )
    binwise_curve_axis.set_xlabel(r"Galactocentric $R$ [kpc]")
    binwise_curve_axis.set_ylabel(r"local $h_z$ [kpc]")
    binwise_curve_axis.grid(alpha=0.18)
    binwise_curve_axis.legend(frameon=False, fontsize=6.3, loc="upper left")

    binwise_ratio_axis.axhline(1.0, color="#6b7280", lw=1.0, ls="--")
    binwise_ratio_axis.plot(
        full_binwise["R_kpc"],
        full_binwise["conditional_to_mad_ratio"],
        color="#f59e0b",
        marker="s",
        ms=4.2,
        lw=1.25,
        label=r"conditional $\mathrm{sech}^2$/MAD",
    )
    binwise_ratio_axis.plot(
        full_binwise["R_kpc"],
        full_binwise["joint_to_mad_ratio"],
        color="#059669",
        marker="^",
        ms=4.5,
        lw=1.25,
        label=r"joint $\mathrm{sech}^2$/MAD",
    )
    binwise_ratio_axis.plot(
        full_binwise["R_kpc"],
        full_binwise["joint_to_conditional_ratio"],
        color="#0891b2",
        marker="o",
        ms=3.9,
        lw=1.1,
        ls=":",
        label="joint/conditional",
    )
    binwise_ratio_axis.set_xlabel(r"Galactocentric $R$ [kpc]")
    binwise_ratio_axis.set_ylabel("scale-height ratio")
    binwise_ratio_axis.grid(alpha=0.18)
    binwise_ratio_axis.legend(frameon=False, fontsize=6.5, loc="best")

    binwise_gain_axis.axhline(0.0, color="#6b7280", lw=1.0, ls="--")
    binwise_gain_axis.plot(
        full_binwise["R_kpc"],
        full_binwise["conditional_minus_mad_loglike_per_event"],
        color="#f59e0b",
        marker="s",
        ms=4.2,
        lw=1.25,
        label=r"$\mathrm{sech}^2$ scale $-$ MAD scale",
    )
    binwise_gain_axis.plot(
        full_binwise["R_kpc"],
        full_binwise["joint_minus_conditional_loglike_per_event"],
        color="#059669",
        marker="^",
        ms=4.5,
        lw=1.25,
        label="joint warp $-$ fixed OLS warp",
    )
    binwise_gain_axis.set_xlabel(r"Galactocentric $R$ [kpc]")
    binwise_gain_axis.set_ylabel(r"$\Delta\ln\mathcal{L}/N$ [event$^{-1}$]")
    binwise_gain_axis.grid(alpha=0.18)
    binwise_gain_axis.legend(frameon=False, fontsize=6.5, loc="best")
    binwise_fig.suptitle(
        r"Native flare diagnostic: local robust scale versus unbinned $\mathrm{sech}^2$ likelihood"
    )
    binwise_fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_figure_pdf(
        binwise_fig,
        outdir / "native_flare_binwise_vertical_diagnostic.pdf",
    )
    plt.close(binwise_fig)

    full_height = height_curves["full_parent"]
    full_likelihood_height = height_curves["full_parent_likelihood_coordinate_mode"]
    quality_height = height_curves["quality_selected_truth"]
    coverage = {}
    for role, curve in (
        ("full_parent", full_height),
        ("full_parent_likelihood_coordinate_mode", full_likelihood_height),
        (
            "inner_parent_likelihood_coordinate_mode",
            height_curves["inner_parent_likelihood_coordinate_mode"],
        ),
        (
            "outer_parent_likelihood_coordinate_mode",
            height_curves["outer_parent_likelihood_coordinate_mode"],
        ),
        (
            "outer_parent_joint_8d_likelihood_mode",
            height_curves["outer_parent_joint_8d_likelihood_mode"],
        ),
        (
            "full_parent_joint_8d_likelihood_mode",
            height_curves["full_parent_joint_8d_likelihood_mode"],
        ),
        ("quality_selected_truth", quality_height),
    ):
        coverage[role] = {
            "fraction_inside_formal_68": float(
                np.mean((curve >= posterior_curves[1]) & (curve <= posterior_curves[3]))
            ),
            "fraction_inside_formal_95": float(
                np.mean((curve >= posterior_curves[0]) & (curve <= posterior_curves[4]))
            ),
        }
    binwise_fit_status = {}
    for row in binwise_exponential_fits.itertuples(index=False):
        binwise_fit_status.setdefault(row.sample_role, {})[row.scale_estimator] = {
            "h0": float(row.h0),
            "Rf": float(row.Rf) if np.isfinite(row.Rf) else None,
            "log_height_slope_per_kpc": float(row.log_height_slope_per_kpc),
            "n_bins": int(row.n_bins),
            "n_sources": int(row.n_sources),
        }

    def ratio_summary(column):
        values = full_binwise[column].to_numpy(dtype=float)
        return {
            "minimum": float(np.min(values)),
            "median": float(np.median(values)),
            "maximum": float(np.max(values)),
        }

    full_binwise_count = full_binwise["n_parent"].to_numpy(dtype=float)

    def gain_summary(column):
        per_event = full_binwise[column].to_numpy(dtype=float)
        total = float(np.sum(per_event * full_binwise_count))
        return {
            "total_delta_loglike": total,
            "mean_delta_loglike_per_event": total
            / float(np.sum(full_binwise_count)),
        }

    status = {
        "version": NATIVE_FLARE_DIAGNOSTIC_VERSION,
        "model": NATIVE_RECOVERY_MODEL,
        "diagnostic_only": True,
        "reran_upstream": False,
        "reran_selection": False,
        "reran_nested": False,
        "profile_semantics": (
            "full-parent and quality-selected truth-coordinate conditional likelihood slices "
            "over the common formal radial domain; six warp parameters are fixed at formal "
            "posterior medians and the complementary flare coordinate is fixed at the "
            "corresponding iterated coordinate mode"
        ),
        "formal_posterior_semantics": "existing selection-corrected measurement-marginalized nested samples",
        "products": {
            "population_layers": "native_flare_population_layers.csv",
            "population_fits": "native_flare_population_fits.csv",
            "binwise_sech2": "native_flare_binwise_sech2.csv",
            "binwise_exponential_fits": (
                "native_flare_binwise_exponential_fits.csv"
            ),
            "profile_slices": "native_flare_profile_slices.csv",
            "radial_modes": "native_flare_radial_modes.csv",
            "selection_measurement_figure": "native_flare_diagnostic.pdf",
            "radial_decomposition_figure": "native_flare_radial_diagnostic.pdf",
            "binwise_vertical_figure": (
                "native_flare_binwise_vertical_diagnostic.pdf"
            ),
        },
        "counts": {
            "full_parent_catalogue_before_formal_radial_domain": int(len(parent)),
            "full_parent_in_formal_radial_domain": int(len(R_parent)),
            "full_parent_inner_radial_domain": int(np.count_nonzero(radial_masks["inner"])),
            "full_parent_outer_radial_domain": int(np.count_nonzero(radial_masks["outer"])),
            "full_parent_in_descriptive_truth_bins": int(
                truth_tables["full_parent"]["n_parent"].sum()
            ),
            "snr_detected_in_radial_domain": int(len(detected_domain)),
            "quality_selected_in_formal_payload": int(len(quality_detected)),
            "quality_selected_in_descriptive_truth_bins": int(
                truth_tables["quality_selected_truth"]["n_parent"].sum()
            ),
        },
        "workers": workers,
        "profile_grid_points_requested": points,
        "coordinate_optimisation": {
            "maximum_scalar_iterations": maxiter,
            "maximum_sweeps": max_sweeps,
            "log_coordinate_tolerance": log_tolerance,
            "scalar_log_coordinate_tolerance": scalar_xatol,
            "full_parent": radial_optimisations["full"],
            "inner_parent": radial_optimisations["inner"],
            "outer_parent": radial_optimisations["outer"],
            "quality_selected_event_only": event_optimisation,
            "quality_selected_selection_corrected": selection_optimisation,
        },
        "radial_decomposition": {
            "split_radius_kpc": radial_split,
            "formal_radial_domain": formal_radial_domain,
            "fixed_warp_semantics": (
                "The six warp coordinates are fixed at the formal posterior medians."
            ),
            "full_parent_joint_8d_optimisation": joint_optimisation,
            "full_parent_joint_8d_parameters": {
                name: float(value)
                for name, value in zip(names, full_parent_joint_mode)
            },
            "outer_parent_joint_8d_optimisation": outer_joint_optimisation,
            "outer_parent_joint_8d_parameters": {
                name: float(value)
                for name, value in zip(names, outer_parent_joint_mode)
            },
            "joint_mode_loglike_improvements": {
                "full_parent": {
                    "joint_minus_fixed_per_event": float(
                        radial_loglike_per_event["full_parent_joint_8d"]
                        - radial_loglike_per_event["full_parent_fixed_warp"]
                    ),
                    "joint_minus_fixed_total": float(
                        (
                            radial_loglike_per_event["full_parent_joint_8d"]
                            - radial_loglike_per_event["full_parent_fixed_warp"]
                        )
                        * np.count_nonzero(radial_masks["full"])
                    ),
                },
                "outer_parent": {
                    "joint_minus_fixed_per_event": float(
                        radial_loglike_per_event["outer_parent_joint_8d"]
                        - radial_loglike_per_event["outer_parent_fixed_warp"]
                    ),
                    "joint_minus_fixed_total": float(
                        (
                            radial_loglike_per_event["outer_parent_joint_8d"]
                            - radial_loglike_per_event["outer_parent_fixed_warp"]
                        )
                        * np.count_nonzero(radial_masks["outer"])
                    ),
                },
            },
        },
        "binwise_vertical_diagnostic": {
            "semantics": (
                "Identical radial bins compare the robust MAD scale after local OLS "
                "m=1 subtraction, an unbinned sech2 scale with that OLS warp fixed, "
                "and a joint unbinned sech2 fit of local z0, m=1 coefficients, and height."
            ),
            "height_bounds_kpc": list(binwise_height_bounds),
            "coefficient_absolute_bound_kpc": binwise_coefficient_abs_max,
            "maximum_iterations": binwise_maxiter,
            "all_joint_optimisations_converged": bool(
                binwise_vertical["joint_converged"].all()
            ),
            "height_boundary_solutions": int(
                (
                    binwise_vertical["joint_height_at_lower_bound"]
                    | binwise_vertical["joint_height_at_upper_bound"]
                ).sum()
            ),
            "exponential_fits": binwise_fit_status,
            "full_parent_scale_ratios": {
                "conditional_sech2_to_mad": ratio_summary(
                    "conditional_to_mad_ratio"
                ),
                "joint_sech2_to_mad": ratio_summary("joint_to_mad_ratio"),
                "joint_to_conditional_sech2": ratio_summary(
                    "joint_to_conditional_ratio"
                ),
            },
            "full_parent_loglike_gains": {
                "conditional_sech2_scale_minus_mad_scale": gain_summary(
                    "conditional_minus_mad_loglike_per_event"
                ),
                "joint_warp_and_height_minus_fixed_ols_warp": gain_summary(
                    "joint_minus_conditional_loglike_per_event"
                ),
            },
        },
        "flare_parameters": {
            "h0": {
                "full_parent_fit": float(fits["full_parent"][6]),
                "full_parent_likelihood_coordinate_mode": float(full_parent_mode[6]),
                "inner_parent_likelihood_coordinate_mode": float(inner_parent_mode[6]),
                "outer_parent_likelihood_coordinate_mode": float(outer_parent_mode[6]),
                "outer_parent_joint_8d_likelihood_mode": float(outer_parent_joint_mode[6]),
                "full_parent_joint_8d_likelihood_mode": float(full_parent_joint_mode[6]),
                "snr_detected_truth_fit": float(fits["snr_detected_truth"][6]),
                "quality_selected_truth_fit": float(fits["quality_selected_truth"][6]),
                "truth_event_only_coordinate_mode": float(event_mode[6]),
                "truth_selection_corrected_coordinate_mode": float(selection_mode[6]),
                "formal_posterior_median": float(posterior_median[6]),
            },
            "Rf": {
                "full_parent_fit": float(fits["full_parent"][7]),
                "full_parent_likelihood_coordinate_mode": float(full_parent_mode[7]),
                "inner_parent_likelihood_coordinate_mode": float(inner_parent_mode[7]),
                "outer_parent_likelihood_coordinate_mode": float(outer_parent_mode[7]),
                "outer_parent_joint_8d_likelihood_mode": float(outer_parent_joint_mode[7]),
                "full_parent_joint_8d_likelihood_mode": float(full_parent_joint_mode[7]),
                "snr_detected_truth_fit": float(fits["snr_detected_truth"][7]),
                "quality_selected_truth_fit": float(fits["quality_selected_truth"][7]),
                "truth_event_only_coordinate_mode": float(event_mode[7]),
                "truth_selection_corrected_coordinate_mode": float(selection_mode[7]),
                "formal_posterior_median": float(posterior_median[7]),
            },
        },
        "fractional_mode_differences": {
            "outer_fixed_warp_vs_outer_bin_descriptive_fit": {
                "h0": float(outer_parent_mode[6] / fits["full_parent"][6] - 1.0),
                "Rf": float(outer_parent_mode[7] / fits["full_parent"][7] - 1.0),
            },
            "outer_joint_8d_vs_outer_fixed_warp": {
                "h0": float(outer_parent_joint_mode[6] / outer_parent_mode[6] - 1.0),
                "Rf": float(outer_parent_joint_mode[7] / outer_parent_mode[7] - 1.0),
            },
            "outer_joint_8d_vs_outer_bin_descriptive_fit": {
                "h0": float(outer_parent_joint_mode[6] / fits["full_parent"][6] - 1.0),
                "Rf": float(outer_parent_joint_mode[7] / fits["full_parent"][7] - 1.0),
            },
            "full_joint_8d_vs_full_fixed_warp": {
                "h0": float(full_parent_joint_mode[6] / full_parent_mode[6] - 1.0),
                "Rf": float(full_parent_joint_mode[7] / full_parent_mode[7] - 1.0),
            },
            "selection_corrected_vs_full_parent_likelihood": {
                "h0": float(selection_mode[6] / full_parent_mode[6] - 1.0),
                "Rf": float(selection_mode[7] / full_parent_mode[7] - 1.0),
            },
            "formal_posterior_median_vs_selection_corrected": {
                "h0": float(posterior_median[6] / selection_mode[6] - 1.0),
                "Rf": float(posterior_median[7] / selection_mode[7] - 1.0),
            },
        },
        "curve_coverage": coverage,
        "interpretation_contract": (
            "The full, inner, and outer parent likelihood modes use the same vertical population "
            "density and converged flare-coordinate optimisation. The full-parent and outer-parent "
            "joint modes optimise all eight native coordinates to expose global and outer-disk "
            "warp-flare coupling. The additional identical-bin comparison isolates the "
            "robust MAD scale definition from the unbinned sech2 likelihood and then "
            "isolates local warp refitting from that scale-definition change. This diagnostic "
            "localises radial-support, scale-definition, model-projection, "
            "selection-normalisation, and measurement-marginalisation shifts; it is not "
            "a closure gate or an evidence calculation."
        ),
    }
    (outdir / "native_flare_diagnostic_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status
