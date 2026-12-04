from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, gammaln, logit
from scipy.stats import t as student_t

from .analysis_domain import restrict_radial_analysis
from .native_flare_diagnostics import (
    NATIVE_FLARE_DIAGNOSTIC_VERSION,
    _source_subset,
    _truth_coordinates,
)
from .native_flare_tail_diagnostics import NATIVE_FLARE_TAIL_DIAGNOSTIC_VERSION
from .native_morphology import require_native_case
from .quality import information_quality_mask
from .utils import save_figure_pdf


NATIVE_VERTICAL_MIXTURE_DIAGNOSTIC_VERSION = "native-vertical-mixture-v1"
MODEL_ORDER = ("single_sech2", "double_sech2", "student_t")


def _log_sech2_pdf(values, scale):
    values = np.asarray(values, dtype=float)
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0.0:
        return np.full_like(values, -np.inf)
    absolute = np.abs(values / scale)
    log_cosh = absolute + np.log1p(np.exp(-2.0 * absolute)) - np.log(2.0)
    return -np.log(2.0 * scale) - 2.0 * log_cosh


def _log_student_t_pdf(values, scale, degrees_of_freedom):
    values = np.asarray(values, dtype=float)
    scale = float(scale)
    degrees_of_freedom = float(degrees_of_freedom)
    if (
        not np.isfinite(scale)
        or scale <= 0.0
        or not np.isfinite(degrees_of_freedom)
        or degrees_of_freedom <= 1.0
    ):
        return np.full_like(values, -np.inf)
    return (
        gammaln(0.5 * (degrees_of_freedom + 1.0))
        - gammaln(0.5 * degrees_of_freedom)
        - 0.5 * np.log(np.pi * degrees_of_freedom)
        - np.log(scale)
        - 0.5
        * (degrees_of_freedom + 1.0)
        * np.log1p((values / scale) ** 2 / degrees_of_freedom)
    )


def _model_logpdf(values, model, parameters):
    if model == "single_sech2":
        return _log_sech2_pdf(values, parameters["scale"])
    if model == "double_sech2":
        cold = _log_sech2_pdf(values, parameters["cold_scale"])
        hot = _log_sech2_pdf(values, parameters["hot_scale"])
        fraction = float(parameters["hot_fraction"])
        return np.logaddexp(
            np.log1p(-fraction) + cold,
            np.log(fraction) + hot,
        )
    if model == "student_t":
        return _log_student_t_pdf(
            values,
            parameters["scale"],
            parameters["degrees_of_freedom"],
        )
    raise ValueError(f"Unknown native vertical model {model!r}.")


def _initial_scale(values):
    median_absolute = float(np.median(np.abs(values - np.median(values))))
    return float(np.clip(median_absolute / np.arctanh(0.5), 0.05, 5.0))


def _fit_vertical_model(values, model):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 40:
        raise ValueError("Native vertical mixture fitting requires at least 40 residuals.")
    scale0 = _initial_scale(values)

    if model == "single_sech2":
        objective = lambda log_scale: -float(
            np.mean(_log_sech2_pdf(values, np.exp(log_scale)))
        )
        result = minimize_scalar(
            objective,
            bounds=(np.log(0.02), np.log(20.0)),
            method="bounded",
            options={"xatol": 1.0e-7, "maxiter": 500},
        )
        parameters = {"scale": float(np.exp(result.x))}
        n_parameters = 1
    elif model == "student_t":
        bounds = ((np.log(0.02), np.log(20.0)), (np.log(1.05), np.log(200.0)))
        candidates = []
        for degrees_of_freedom in (2.0, 3.0, 5.0, 10.0, 30.0):
            initial = np.asarray([np.log(scale0), np.log(degrees_of_freedom)])

            def objective(transformed):
                return -float(
                    np.mean(
                        _log_student_t_pdf(
                            values,
                            np.exp(transformed[0]),
                            np.exp(transformed[1]),
                        )
                    )
                )

            candidates.append(
                minimize(
                    objective,
                    initial,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 1000, "ftol": 1.0e-12},
                )
            )
        successful = [
            item
            for item in candidates
            if item.success and np.isfinite(float(item.fun))
        ]
        result = min(
            successful if successful else candidates,
            key=lambda item: float(item.fun),
        )
        parameters = {
            "scale": float(np.exp(result.x[0])),
            "degrees_of_freedom": float(np.exp(result.x[1])),
        }
        n_parameters = 2
    elif model == "double_sech2":
        bounds = (
            (np.log(0.02), np.log(20.0)),
            (np.log(1.001), np.log(50.0)),
            (logit(0.001), logit(0.999)),
        )
        candidates = []
        for ratio in (1.5, 2.0, 4.0, 8.0):
            for fraction in (0.08, 0.20, 0.40, 0.65):
                cold0 = np.clip(scale0 / np.sqrt(ratio), 0.03, 10.0)
                initial = np.asarray(
                    [np.log(cold0), np.log(ratio), logit(fraction)], dtype=float
                )

                def objective(transformed):
                    cold_scale = np.exp(transformed[0])
                    scale_ratio = np.exp(transformed[1])
                    hot_fraction = expit(transformed[2])
                    log_density = np.logaddexp(
                        np.log1p(-hot_fraction)
                        + _log_sech2_pdf(values, cold_scale),
                        np.log(hot_fraction)
                        + _log_sech2_pdf(values, cold_scale * scale_ratio),
                    )
                    return -float(np.mean(log_density))

                candidates.append(
                    minimize(
                        objective,
                        initial,
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"maxiter": 1500, "ftol": 1.0e-12},
                    )
                )
        successful = [
            item
            for item in candidates
            if item.success and np.isfinite(float(item.fun))
        ]
        result = min(
            successful if successful else candidates,
            key=lambda item: float(item.fun),
        )
        cold_scale = float(np.exp(result.x[0]))
        scale_ratio = float(np.exp(result.x[1]))
        hot_fraction = float(expit(result.x[2]))
        parameters = {
            "cold_scale": cold_scale,
            "hot_scale": cold_scale * scale_ratio,
            "scale_ratio": scale_ratio,
            "hot_fraction": hot_fraction,
        }
        n_parameters = 3
    else:
        raise ValueError(f"Unknown native vertical model {model!r}.")

    log_density = _model_logpdf(values, model, parameters)
    log_likelihood = float(np.sum(log_density))
    return {
        "model": model,
        "converged": bool(result.success),
        "message": str(result.message),
        "n_sources": int(len(values)),
        "n_parameters": n_parameters,
        "log_likelihood": log_likelihood,
        "aic": float(2 * n_parameters - 2 * log_likelihood),
        "bic": float(n_parameters * np.log(len(values)) - 2 * log_likelihood),
        **parameters,
    }


def _cross_validated_log_scores(values, model, folds, seed):
    values = np.asarray(values, dtype=float)
    generator = np.random.default_rng(int(seed))
    order = generator.permutation(len(values))
    fold_index = np.empty(len(values), dtype=int)
    fold_index[order] = np.arange(len(values), dtype=int) % int(folds)
    scores = np.full(len(values), np.nan, dtype=float)
    for fold in range(int(folds)):
        test = fold_index == fold
        fitted = _fit_vertical_model(values[~test], model)
        if not fitted["converged"]:
            raise RuntimeError(
                f"Native vertical {model} cross-validation fit did not converge: "
                f"{fitted['message']}"
            )
        scores[test] = _model_logpdf(values[test], model, fitted)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("Native vertical cross-validation produced non-finite scores.")
    return scores


def _model_survival(grid, model, fitted):
    grid = np.asarray(grid, dtype=float)
    if model == "single_sech2":
        return 1.0 - np.tanh(grid / float(fitted["scale"]))
    if model == "double_sech2":
        fraction = float(fitted["hot_fraction"])
        return (
            (1.0 - fraction)
            * (1.0 - np.tanh(grid / float(fitted["cold_scale"])))
            + fraction
            * (1.0 - np.tanh(grid / float(fitted["hot_scale"])))
        )
    if model == "student_t":
        return 2.0 * student_t.sf(
            grid / float(fitted["scale"]),
            df=float(fitted["degrees_of_freedom"]),
        )
    raise ValueError(f"Unknown native vertical model {model!r}.")


def _hot_membership_probability(values, fitted):
    cold = (
        np.log1p(-float(fitted["hot_fraction"]))
        + _log_sech2_pdf(values, fitted["cold_scale"])
    )
    hot = (
        np.log(float(fitted["hot_fraction"]))
        + _log_sech2_pdf(values, fitted["hot_scale"])
    )
    return np.exp(hot - np.logaddexp(cold, hot))


def _standardized_residual_groups(populations, binwise_modes):
    groups = []
    membership_rows = []
    for role, population in populations.items():
        role_modes = binwise_modes.loc[
            binwise_modes["sample_role"] == role
        ].sort_values("R_low_kpc")
        if len(role_modes) == 0:
            raise ValueError(f"Native vertical mixture diagnostic has no modes for {role}.")
        R, phi, Z = _truth_coordinates(population)
        finite = np.isfinite(R) & np.isfinite(phi) & np.isfinite(Z)
        source_ids = (
            population["source_id"].astype(str).to_numpy()
            if "source_id" in population
            else np.asarray([str(index) for index in range(len(population))])
        )
        pooled = []
        pooled_metadata = []
        for mode in role_modes.itertuples(index=False):
            use = finite & (R >= float(mode.R_low_kpc)) & (R < float(mode.R_high_kpc))
            if int(np.count_nonzero(use)) != int(mode.n_parent):
                raise ValueError(
                    f"Native vertical mixture count mismatch for {role} in "
                    f"{mode.R_low_kpc:g}--{mode.R_high_kpc:g} kpc."
                )
            mu = (
                float(mode.joint_z0_kpc)
                + float(mode.joint_a1_cos_kpc) * np.cos(phi[use])
                + float(mode.joint_b1_sin_kpc) * np.sin(phi[use])
            )
            height = float(mode.joint_sech2_height_kpc)
            residual = (Z[use] - mu) / height
            metadata = pd.DataFrame(
                {
                    "source_id": source_ids[use],
                    "sample_role": role,
                    "R_kpc": R[use],
                    "R_low_kpc": float(mode.R_low_kpc),
                    "R_high_kpc": float(mode.R_high_kpc),
                    "reference_single_sech2_height_kpc": height,
                    "signed_standardized_residual": residual,
                }
            )
            groups.append(
                {
                    "sample_role": role,
                    "radial_scope": "radial_bin",
                    "R_low_kpc": float(mode.R_low_kpc),
                    "R_high_kpc": float(mode.R_high_kpc),
                    "R_kpc": float(mode.R_kpc),
                    "values": residual,
                    "metadata": metadata,
                }
            )
            pooled.append(residual)
            pooled_metadata.append(metadata)
        groups.append(
            {
                "sample_role": role,
                "radial_scope": "pooled",
                "R_low_kpc": np.nan,
                "R_high_kpc": np.nan,
                "R_kpc": np.nan,
                "values": np.concatenate(pooled),
                "metadata": pd.concat(pooled_metadata, ignore_index=True),
            }
        )
        if role == "quality_selected_truth":
            membership_rows = pooled_metadata
    return groups, pd.concat(membership_rows, ignore_index=True)


def _fit_group(group, folds, seed):
    values = group["values"]
    fits = {}
    scores = {}
    rows = []
    for model in MODEL_ORDER:
        fitted = _fit_vertical_model(values, model)
        if not fitted["converged"]:
            raise RuntimeError(
                f"Native vertical {model} fit did not converge: {fitted['message']}"
            )
        scores[model] = _cross_validated_log_scores(
            values,
            model,
            folds,
            int(seed),
        )
        fitted["cv_log_predictive_total"] = float(np.sum(scores[model]))
        fitted["cv_log_predictive_per_source"] = float(np.mean(scores[model]))
        fits[model] = fitted
        rows.append(
            {
                key: value
                for key, value in {
                    "sample_role": group["sample_role"],
                    "radial_scope": group["radial_scope"],
                    "R_low_kpc": group["R_low_kpc"],
                    "R_high_kpc": group["R_high_kpc"],
                    "R_kpc": group["R_kpc"],
                    **fitted,
                }.items()
                if key != "message"
            }
        )

    comparison_rows = []
    for alternative in ("double_sech2", "student_t"):
        difference = scores[alternative] - scores["single_sech2"]
        standard_error = float(np.std(difference, ddof=1) / np.sqrt(len(difference)))
        comparison_rows.append(
            {
                "sample_role": group["sample_role"],
                "radial_scope": group["radial_scope"],
                "R_low_kpc": group["R_low_kpc"],
                "R_high_kpc": group["R_high_kpc"],
                "R_kpc": group["R_kpc"],
                "alternative_model": alternative,
                "reference_model": "single_sech2",
                "n_sources": len(values),
                "cv_delta_log_predictive_total": float(np.sum(difference)),
                "cv_delta_log_predictive_per_source": float(np.mean(difference)),
                "paired_se_per_source": standard_error,
                "paired_lower95_per_source": float(
                    np.mean(difference) - 1.96 * standard_error
                ),
                "paired_upper95_per_source": float(
                    np.mean(difference) + 1.96 * standard_error
                ),
            }
        )
    difference = scores["double_sech2"] - scores["student_t"]
    standard_error = float(np.std(difference, ddof=1) / np.sqrt(len(difference)))
    comparison_rows.append(
        {
            "sample_role": group["sample_role"],
            "radial_scope": group["radial_scope"],
            "R_low_kpc": group["R_low_kpc"],
            "R_high_kpc": group["R_high_kpc"],
            "R_kpc": group["R_kpc"],
            "alternative_model": "double_sech2",
            "reference_model": "student_t",
            "n_sources": len(values),
            "cv_delta_log_predictive_total": float(np.sum(difference)),
            "cv_delta_log_predictive_per_source": float(np.mean(difference)),
            "paired_se_per_source": standard_error,
            "paired_lower95_per_source": float(
                np.mean(difference) - 1.96 * standard_error
            ),
            "paired_upper95_per_source": float(
                np.mean(difference) + 1.96 * standard_error
            ),
        }
    )
    return rows, comparison_rows, fits


def make_native_vertical_mixture_diagnostic(parent, detected, cfg, upstream_dir, outdir):
    """Compare one, two, and continuously heavy-tailed vertical components."""
    require_native_case(cfg)
    upstream_dir = Path(upstream_dir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    diagnostic_cfg = (
        ((cfg.get("native_recovery", {}) or {}).get("vertical_mixture_diagnostic", {}))
        or {}
    )
    if not bool(diagnostic_cfg.get("enabled", True)):
        raise ValueError("Native vertical mixture diagnostic is disabled.")
    folds = int(diagnostic_cfg.get("cross_validation_folds", 5))
    workers = int(diagnostic_cfg.get("workers", 8))
    seed = int(diagnostic_cfg.get("random_seed", 29471))
    curve_max = float(diagnostic_cfg.get("curve_max_standardized_residual", 6.0))
    curve_points = int(diagnostic_cfg.get("curve_points", 181))
    if folds < 3 or workers < 1 or curve_max <= 0.0 or curve_points < 61:
        raise ValueError("Native vertical mixture diagnostic settings are invalid.")

    mode_path = upstream_dir / "native_flare_binwise_sech2.csv"
    flare_status_path = upstream_dir / "native_flare_diagnostic_status.json"
    tail_status_path = upstream_dir / "native_flare_residual_tail_status.json"
    if not mode_path.is_file() or not flare_status_path.is_file() or not tail_status_path.is_file():
        raise FileNotFoundError(
            "Native vertical mixture diagnostic requires completed v5 binwise and "
            "v1 residual-tail products. Run both native flare diagnostics first."
        )
    flare_status = json.loads(flare_status_path.read_text(encoding="utf-8"))
    tail_status = json.loads(tail_status_path.read_text(encoding="utf-8"))
    if flare_status.get("version") != NATIVE_FLARE_DIAGNOSTIC_VERSION:
        raise ValueError("Native vertical mixture diagnostic requires current v5 modes.")
    if tail_status.get("version") != NATIVE_FLARE_TAIL_DIAGNOSTIC_VERSION:
        raise ValueError("Native vertical mixture diagnostic requires current v1 tail results.")
    binwise_modes = pd.read_csv(mode_path)

    detected_domain = restrict_radial_analysis(detected, cfg, population="detected")
    quality = information_quality_mask(detected_domain, cfg, require_columns=True)
    quality_detected = detected_domain.loc[quality].reset_index(drop=True)
    populations = {
        "full_parent": parent,
        "snr_detected_truth": _source_subset(
            parent, detected_domain, "SNR-detected truth"
        ),
        "quality_selected_truth": _source_subset(
            parent, quality_detected, "quality-selected truth"
        ),
    }
    groups, quality_membership = _standardized_residual_groups(
        populations, binwise_modes
    )
    tasks = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, group in enumerate(groups):
            tasks.append(
                (
                    group,
                    executor.submit(_fit_group, group, folds, seed + 7919 * index),
                )
            )
    fit_rows = []
    comparison_rows = []
    group_fits = {}
    for group, task in tasks:
        rows, comparisons, fits = task.result()
        fit_rows.extend(rows)
        comparison_rows.extend(comparisons)
        key = (
            group["sample_role"],
            group["radial_scope"],
            group["R_low_kpc"] if group["radial_scope"] == "radial_bin" else None,
        )
        group_fits[key] = fits
    fits = pd.DataFrame(fit_rows)
    comparisons = pd.DataFrame(comparison_rows)

    pooled_quality_fit = group_fits[("quality_selected_truth", "pooled", None)][
        "double_sech2"
    ]
    quality_membership["hot_component_probability"] = _hot_membership_probability(
        quality_membership["signed_standardized_residual"].to_numpy(dtype=float),
        pooled_quality_fit,
    )
    probability = quality_membership["hot_component_probability"].to_numpy(dtype=float)
    clipped_probability = np.clip(probability, 1.0e-15, 1.0 - 1.0e-15)
    entropy = -(
        clipped_probability * np.log(clipped_probability)
        + (1.0 - clipped_probability) * np.log1p(-clipped_probability)
    )
    membership_summary = {
        "n_sources": int(len(probability)),
        "fraction_cold_probability_ge_0p8": float(np.mean(probability <= 0.2)),
        "fraction_hot_probability_ge_0p8": float(np.mean(probability >= 0.8)),
        "fraction_decisive_probability_ge_0p8": float(
            np.mean((probability <= 0.2) | (probability >= 0.8))
        ),
        "median_binary_entropy_nats": float(np.median(entropy)),
    }

    fit_path = outdir / "native_vertical_mixture_fits.csv"
    comparison_path = outdir / "native_vertical_mixture_cross_validation.csv"
    membership_path = outdir / "native_vertical_mixture_membership.csv"
    fits.to_csv(fit_path, index=False)
    comparisons.to_csv(comparison_path, index=False)
    quality_membership.to_csv(membership_path, index=False)

    thresholds = diagnostic_cfg.get("exploratory_thresholds", {}) or {}
    minimum_gain = float(thresholds.get("min_cv_gain_per_source", 0.005))
    minimum_ratio = float(thresholds.get("min_scale_ratio", 1.5))
    minimum_fraction = float(thresholds.get("min_component_fraction", 0.05))
    minimum_decisive = float(thresholds.get("min_decisive_membership_fraction", 0.2))
    pooled_decisions = {}
    for role in populations:
        role_fit = group_fits[(role, "pooled", None)]["double_sech2"]
        role_comparisons = comparisons.loc[
            (comparisons["sample_role"] == role)
            & (comparisons["radial_scope"] == "pooled")
        ]
        versus_single = role_comparisons.loc[
            (role_comparisons["alternative_model"] == "double_sech2")
            & (role_comparisons["reference_model"] == "single_sech2")
        ].iloc[0]
        versus_student = role_comparisons.loc[
            (role_comparisons["alternative_model"] == "double_sech2")
            & (role_comparisons["reference_model"] == "student_t")
        ].iloc[0]
        pooled_decisions[role] = {
            "scale_ratio": float(role_fit["scale_ratio"]),
            "hot_fraction": float(role_fit["hot_fraction"]),
            "double_vs_single_lower95_per_source": float(
                versus_single["paired_lower95_per_source"]
            ),
            "double_vs_student_lower95_per_source": float(
                versus_student["paired_lower95_per_source"]
            ),
            "separated_scales": bool(role_fit["scale_ratio"] >= minimum_ratio),
            "nondegenerate_fraction": bool(
                minimum_fraction
                <= role_fit["hot_fraction"]
                <= 1.0 - minimum_fraction
            ),
            "predicts_better_than_single": bool(
                versus_single["paired_lower95_per_source"] > minimum_gain
            ),
            "predicts_better_than_continuous_tail": bool(
                versus_student["paired_lower95_per_source"] > minimum_gain
            ),
        }
        pooled_decisions[role]["two_component_identifiable"] = bool(
            all(
                pooled_decisions[role][name]
                for name in (
                    "separated_scales",
                    "nondegenerate_fraction",
                    "predicts_better_than_single",
                    "predicts_better_than_continuous_tail",
                )
            )
        )

    full_bin_fits = fits.loc[
        (fits["sample_role"] == "full_parent")
        & (fits["radial_scope"] == "radial_bin")
        & (fits["model"] == "double_sech2")
    ].sort_values("R_kpc")
    radial_log_ratio_mad = float(
        np.median(
            np.abs(
                np.log(full_bin_fits["scale_ratio"])
                - np.median(np.log(full_bin_fits["scale_ratio"]))
            )
        )
    )
    all_roles_identifiable = bool(
        all(item["two_component_identifiable"] for item in pooled_decisions.values())
    )
    membership_clear = bool(
        membership_summary["fraction_decisive_probability_ge_0p8"] >= minimum_decisive
    )
    proceed_to_formal = bool(all_roles_identifiable and membership_clear)
    if proceed_to_formal:
        assessment = "discrete_two_component_model_supported_for_formal_feasibility_stage"
    elif all(
        item["predicts_better_than_single"] for item in pooled_decisions.values()
    ):
        assessment = "multiple_scales_supported_but_discrete_thin_thick_not_identified"
    else:
        assessment = "retain_single_component_effective_morphology"

    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.3))
    survival_axis, score_axis, parameter_axis, membership_axis = axes.ravel()
    full_group = next(
        group
        for group in groups
        if group["sample_role"] == "full_parent" and group["radial_scope"] == "pooled"
    )
    values = np.abs(np.asarray(full_group["values"], dtype=float))
    grid = np.linspace(0.0, curve_max, curve_points)
    empirical = np.asarray([np.mean(values > point) for point in grid])
    positive = empirical > 0.0
    survival_axis.plot(grid[positive], empirical[positive], color="#111827", lw=1.7, label="full parent")
    colours = {"single_sech2": "#dc2626", "double_sech2": "#2563eb", "student_t": "#059669"}
    labels = {
        "single_sech2": r"single $\mathrm{sech}^2$",
        "double_sech2": r"two $\mathrm{sech}^2$ components",
        "student_t": r"continuous-tail Student-$t$",
    }
    full_fits = group_fits[("full_parent", "pooled", None)]
    for model in MODEL_ORDER:
        survival_axis.plot(
            grid,
            _model_survival(grid, model, full_fits[model]),
            color=colours[model],
            lw=1.35,
            ls="--" if model == "single_sech2" else "-",
            label=labels[model],
        )
    survival_axis.set_yscale("log")
    survival_axis.set_xlabel(r"standardized $|Z-\mu|/h_{\rm ref}$")
    survival_axis.set_ylabel("survival probability")
    survival_axis.grid(alpha=0.18, which="both")
    survival_axis.legend(frameon=False, fontsize=7.0)

    pooled_comparisons = comparisons.loc[
        (comparisons["radial_scope"] == "pooled")
        & (comparisons["reference_model"] == "single_sech2")
    ]
    role_labels = {
        "full_parent": "full parent",
        "snr_detected_truth": "SNR detected",
        "quality_selected_truth": "quality selected",
    }
    x = np.arange(len(role_labels), dtype=float)
    width = 0.34
    for offset, model in ((-0.5 * width, "double_sech2"), (0.5 * width, "student_t")):
        rows = pooled_comparisons.set_index(["sample_role", "alternative_model"])
        heights = [rows.loc[(role, model), "cv_delta_log_predictive_per_source"] for role in role_labels]
        score_axis.bar(x + offset, heights, width=width, color=colours[model], label=labels[model])
    score_axis.axhline(0.0, color="#111827", lw=1.0)
    score_axis.set_xticks(x, list(role_labels.values()), rotation=12)
    score_axis.set_ylabel(r"held-out $\Delta\ln p$ per source vs single")
    score_axis.grid(alpha=0.18, axis="y")
    score_axis.legend(frameon=False, fontsize=7.0)

    parameter_axis.plot(
        full_bin_fits["R_kpc"],
        full_bin_fits["scale_ratio"],
        color="#2563eb",
        marker="o",
        label=r"$h_{\rm hot}/h_{\rm cold}$",
    )
    parameter_axis.axhline(minimum_ratio, color="#94a3b8", ls="--", lw=1.0)
    parameter_axis.set_xlabel(r"Galactocentric $R$ [kpc]")
    parameter_axis.set_ylabel("scale ratio", color="#2563eb")
    parameter_axis.tick_params(axis="y", labelcolor="#2563eb")
    fraction_axis = parameter_axis.twinx()
    fraction_axis.plot(
        full_bin_fits["R_kpc"],
        full_bin_fits["hot_fraction"],
        color="#d97706",
        marker="s",
        label=r"$f_{\rm hot}$",
    )
    fraction_axis.set_ylabel(r"hot-component fraction $f_{\rm hot}$", color="#d97706")
    fraction_axis.tick_params(axis="y", labelcolor="#d97706")
    parameter_axis.grid(alpha=0.18)
    handles1, labels1 = parameter_axis.get_legend_handles_labels()
    handles2, labels2 = fraction_axis.get_legend_handles_labels()
    parameter_axis.legend(handles1 + handles2, labels1 + labels2, frameon=False, fontsize=7.0)

    membership_axis.hist(probability, bins=np.linspace(0.0, 1.0, 31), color="#2563eb", alpha=0.78)
    membership_axis.axvspan(0.0, 0.2, color="#bfdbfe", alpha=0.45)
    membership_axis.axvspan(0.8, 1.0, color="#fed7aa", alpha=0.45)
    membership_axis.set_xlabel(r"$P(\mathrm{hot}\mid Z,R,\phi)$")
    membership_axis.set_ylabel("quality-selected sources")
    membership_axis.grid(alpha=0.18, axis="y")
    figure.suptitle("Native vertical-component identifiability diagnostic", y=0.985)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    figure_path = outdir / "native_vertical_mixture_diagnostic.pdf"
    save_figure_pdf(figure, figure_path)
    plt.close(figure)

    status = {
        "version": NATIVE_VERTICAL_MIXTURE_DIAGNOSTIC_VERSION,
        "upstream_flare_version": flare_status["version"],
        "upstream_tail_version": tail_status["version"],
        "diagnostic_only": True,
        "scientific_gate": False,
        "reran_selection": False,
        "reran_nested": False,
        "age_inference": False,
        "models": list(MODEL_ORDER),
        "cross_validation_folds": folds,
        "standardization": (
            "signed residuals use each radial bin's converged local joint warp and "
            "single-sech2 reference height"
        ),
        "exploratory_thresholds": {
            "min_cv_gain_per_source": minimum_gain,
            "min_scale_ratio": minimum_ratio,
            "min_component_fraction": minimum_fraction,
            "min_decisive_membership_fraction": minimum_decisive,
        },
        "pooled_role_decisions": pooled_decisions,
        "quality_selected_membership": membership_summary,
        "full_parent_radial_log_scale_ratio_mad": radial_log_ratio_mad,
        "all_roles_two_component_identifiable": all_roles_identifiable,
        "membership_clarity_pass": membership_clear,
        "proceed_to_formal_selected_mixture_feasibility": proceed_to_formal,
        "assessment": assessment,
        "products": {
            "fit_table": fit_path.name,
            "cross_validation_table": comparison_path.name,
            "quality_selected_membership_table": membership_path.name,
            "figure": figure_path.name,
        },
        "interpretation_contract": (
            "A two-component geometric fit does not measure stellar age. Only a "
            "stable predictive advantage over both the single-sech2 and continuous-tail "
            "alternatives supports a later selection-corrected mixture feasibility stage."
        ),
    }
    status_path = outdir / "native_vertical_mixture_status.json"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status
