from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from .analysis_domain import restrict_radial_analysis
from .native_flare_diagnostics import (
    NATIVE_FLARE_DIAGNOSTIC_VERSION,
    _source_subset,
    _truth_coordinates,
)
from .native_morphology import require_native_case
from .native_vertical_mixture_diagnostics import (
    NATIVE_VERTICAL_MIXTURE_DIAGNOSTIC_VERSION,
    _fit_group,
    _hot_membership_probability,
    _log_sech2_pdf,
    _standardized_residual_groups,
)
from .quality import information_quality_mask
from .utils import save_figure_pdf


NATIVE_AGE_PROVENANCE_DIAGNOSTIC_VERSION = "native-simulation-truth-age-provenance-v1"
ROLE_ORDER = ("full_parent", "snr_detected_truth", "quality_selected_truth")
ROLE_LABELS = {
    "full_parent": "full parent",
    "snr_detected_truth": "SNR detected",
    "quality_selected_truth": "quality selected",
}
ROLE_COLOURS = {
    "full_parent": "#111827",
    "snr_detected_truth": "#d97706",
    "quality_selected_truth": "#2563eb",
}


def _age_lookup(parent: pd.DataFrame) -> pd.DataFrame:
    """Return unique finite simulation-truth ages keyed by persistent source ID."""
    if "source_id" not in parent:
        raise KeyError("Native age provenance requires source_id in the parent catalogue.")
    age_column = next(
        (
            name
            for name in ("age_Gyr", "age_gyr", "t_age_Gyr", "t_age_gyr", "age")
            if name in parent
        ),
        None,
    )
    if age_column is None:
        raise KeyError(
            "Native age provenance requires a simulation-truth age column; no age is "
            "measured from the LISA waveform."
        )
    result = parent[["source_id", age_column]].copy()
    result.columns = ["source_id", "simulation_truth_age_gyr"]
    result["source_id"] = result["source_id"].astype(str)
    result["simulation_truth_age_gyr"] = pd.to_numeric(
        result["simulation_truth_age_gyr"], errors="coerce"
    )
    if result["source_id"].duplicated().any():
        raise ValueError("Native age provenance requires unique parent source_id values.")
    age = result["simulation_truth_age_gyr"].to_numpy(dtype=float)
    if not np.all(np.isfinite(age)):
        raise ValueError("Simulation-truth ages must be finite for every parent source.")
    if len(np.unique(age)) < 10 or float(np.ptp(age)) <= 0.5:
        raise ValueError(
            "The parent age column is absent or effectively constant; it cannot support "
            "a simulation-truth provenance audit."
        )
    return result


def _quantile_age_edges(age, quantiles) -> np.ndarray:
    age = np.asarray(age, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    if (
        quantiles.ndim != 1
        or len(quantiles) < 4
        or quantiles[0] != 0.0
        or quantiles[-1] != 1.0
        or not np.all(np.diff(quantiles) > 0.0)
    ):
        raise ValueError(
            "native_recovery.age_provenance_diagnostic.age_quantiles must increase "
            "strictly from 0 to 1 and define at least three bins."
        )
    edges = np.unique(np.quantile(age[np.isfinite(age)], quantiles))
    if len(edges) < 4:
        raise ValueError("Simulation-truth ages do not define at least three distinct bins.")
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def _attach_age(frame: pd.DataFrame, lookup: pd.DataFrame, label: str) -> pd.DataFrame:
    result = frame.copy()
    result["source_id"] = result["source_id"].astype(str)
    result = result.merge(lookup, on="source_id", how="left", validate="one_to_one")
    if result["simulation_truth_age_gyr"].isna().any():
        raise ValueError(f"{label} could not match every source to a simulation-truth age.")
    return result


def _assign_age_bins(frame: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    result = frame.copy()
    age = result["simulation_truth_age_gyr"].to_numpy(dtype=float)
    index = np.searchsorted(edges, age, side="right") - 1
    if np.any((index < 0) | (index >= len(edges) - 1)):
        raise ValueError("At least one simulation-truth age lies outside the audit bins.")
    result["age_bin_index"] = index
    result["age_low_gyr"] = edges[index]
    result["age_high_gyr"] = edges[index + 1]
    return result


def _role_age_summary(role_frames, edges):
    rows = []
    association = {}
    full_counts = None
    full_fractions = None
    for role in ROLE_ORDER:
        frame = _assign_age_bins(role_frames[role], edges)
        age = frame["simulation_truth_age_gyr"].to_numpy(dtype=float)
        probability = frame["hot_component_probability"].to_numpy(dtype=float)
        result = spearmanr(age, probability)
        association[role] = {
            "n_sources": int(len(frame)),
            "spearman_rho_age_vs_hot_probability": float(result.statistic),
            "spearman_pvalue": float(result.pvalue),
        }
        role_rows = []
        for bin_index in range(len(edges) - 1):
            use = frame["age_bin_index"].to_numpy(dtype=int) == bin_index
            count = int(np.count_nonzero(use))
            if count == 0:
                continue
            selected = frame.loc[use]
            selected_probability = selected["hot_component_probability"].to_numpy(dtype=float)
            selected_residual = np.abs(
                selected["signed_standardized_residual"].to_numpy(dtype=float)
            )
            role_rows.append(
                {
                    "sample_role": role,
                    "age_bin_index": bin_index,
                    "age_low_gyr": float(edges[bin_index]),
                    "age_high_gyr": float(edges[bin_index + 1]),
                    "age_median_gyr": float(
                        np.median(selected["simulation_truth_age_gyr"])
                    ),
                    "n_sources": count,
                    "fraction_of_role": float(count / len(frame)),
                    "hot_probability_q16": float(np.quantile(selected_probability, 0.16)),
                    "hot_probability_median": float(np.median(selected_probability)),
                    "hot_probability_q84": float(np.quantile(selected_probability, 0.84)),
                    "fraction_hot_probability_ge_0p8": float(
                        np.mean(selected_probability >= 0.8)
                    ),
                    "median_absolute_standardized_residual": float(
                        np.median(selected_residual)
                    ),
                }
            )
        if role == "full_parent":
            full_counts = {row["age_bin_index"]: row["n_sources"] for row in role_rows}
            full_fractions = {
                row["age_bin_index"]: row["fraction_of_role"] for row in role_rows
            }
        for row in role_rows:
            reference_count = full_counts.get(row["age_bin_index"], 0)
            reference_fraction = full_fractions.get(row["age_bin_index"], np.nan)
            row["retention_fraction_vs_full_parent"] = (
                float(row["n_sources"] / reference_count) if reference_count else np.nan
            )
            row["age_composition_enrichment_vs_full_parent"] = (
                float(row["fraction_of_role"] / reference_fraction)
                if np.isfinite(reference_fraction) and reference_fraction > 0.0
                else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows), association


def _age_stratified_tail_models(
    role_frames,
    edges,
    *,
    folds,
    minimum_sources,
    workers,
    seed,
):
    tasks = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        task_index = 0
        for role in ROLE_ORDER:
            frame = _assign_age_bins(role_frames[role], edges)
            for bin_index in range(len(edges) - 1):
                use = frame["age_bin_index"].to_numpy(dtype=int) == bin_index
                values = frame.loc[use, "signed_standardized_residual"].to_numpy(
                    dtype=float
                )
                if len(values) < minimum_sources:
                    continue
                metadata = {
                    "sample_role": role,
                    "age_bin_index": bin_index,
                    "age_low_gyr": float(edges[bin_index]),
                    "age_high_gyr": float(edges[bin_index + 1]),
                    "age_median_gyr": float(
                        np.median(frame.loc[use, "simulation_truth_age_gyr"])
                    ),
                }
                group = {
                    "sample_role": role,
                    "radial_scope": "age_bin",
                    "R_low_kpc": np.nan,
                    "R_high_kpc": np.nan,
                    "R_kpc": np.nan,
                    "values": values,
                }
                tasks.append(
                    (
                        metadata,
                        executor.submit(
                            _fit_group,
                            group,
                            folds,
                            seed + 7919 * task_index,
                        ),
                    )
                )
                task_index += 1
    fit_rows = []
    comparison_rows = []
    for metadata, task in tasks:
        fits, comparisons, _ = task.result()
        for row in fits:
            row.update(metadata)
            fit_rows.append(row)
        for row in comparisons:
            row.update(metadata)
            comparison_rows.append(row)
    if not fit_rows or not comparison_rows:
        raise ValueError("No age bin contains enough sources for tail cross-validation.")
    return pd.DataFrame(fit_rows), pd.DataFrame(comparison_rows)


def _fit_fixed_scale_warp(Z, design, scale):
    initial, *_ = np.linalg.lstsq(design, Z, rcond=None)

    def objective(coefficient):
        return -float(np.mean(_log_sech2_pdf(Z - design @ coefficient, scale)))

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        options={"maxiter": 600, "ftol": 1.0e-12},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Age-dependent warp fit did not converge: {result.message}")
    return np.asarray(result.x, dtype=float)


def _warp_age_cv_one(
    role,
    population,
    mode,
    age_lookup,
    *,
    folds,
    seed,
):
    R, phi, Z = _truth_coordinates(population)
    ids = population["source_id"].astype(str).to_numpy()
    use = (
        np.isfinite(R)
        & np.isfinite(phi)
        & np.isfinite(Z)
        & (R >= float(mode.R_low_kpc))
        & (R < float(mode.R_high_kpc))
    )
    if int(np.count_nonzero(use)) != int(mode.n_parent):
        raise ValueError(
            f"Age-dependent warp count mismatch for {role} at "
            f"{mode.R_low_kpc:g}--{mode.R_high_kpc:g} kpc."
        )
    table = pd.DataFrame(
        {
            "source_id": ids[use],
            "phi": phi[use],
            "Z": Z[use],
        }
    ).merge(age_lookup, on="source_id", how="left", validate="one_to_one")
    if table["simulation_truth_age_gyr"].isna().any():
        raise ValueError("Age-dependent warp diagnostic could not match all source ages.")
    phi_use = table["phi"].to_numpy(dtype=float)
    Z_use = table["Z"].to_numpy(dtype=float)
    age = table["simulation_truth_age_gyr"].to_numpy(dtype=float)
    count = len(table)
    generator = np.random.default_rng(int(seed))
    order = generator.permutation(count)
    fold_index = np.empty(count, dtype=int)
    fold_index[order] = np.arange(count, dtype=int) % int(folds)
    baseline_scores = np.full(count, np.nan)
    age_scores = np.full(count, np.nan)
    scale = float(mode.joint_sech2_height_kpc)
    for fold in range(int(folds)):
        test = fold_index == fold
        train = ~test
        age_mean = float(np.mean(age[train]))
        age_std = float(np.std(age[train]))
        if not np.isfinite(age_std) or age_std <= 0.0:
            raise ValueError("An age/warp cross-validation fold has constant truth age.")
        age_standard = (age - age_mean) / age_std
        base_design = np.column_stack(
            (np.ones(count), np.cos(phi_use), np.sin(phi_use))
        )
        age_design = np.column_stack(
            (
                base_design,
                age_standard,
                age_standard * np.cos(phi_use),
                age_standard * np.sin(phi_use),
            )
        )
        base_coefficient = _fit_fixed_scale_warp(
            Z_use[train], base_design[train], scale
        )
        age_coefficient = _fit_fixed_scale_warp(
            Z_use[train], age_design[train], scale
        )
        baseline_scores[test] = _log_sech2_pdf(
            Z_use[test] - base_design[test] @ base_coefficient,
            scale,
        )
        age_scores[test] = _log_sech2_pdf(
            Z_use[test] - age_design[test] @ age_coefficient,
            scale,
        )
    if not np.all(np.isfinite(baseline_scores)) or not np.all(np.isfinite(age_scores)):
        raise RuntimeError("Age-dependent warp cross-validation produced non-finite scores.")
    difference = age_scores - baseline_scores
    standard_error = float(np.std(difference, ddof=1) / np.sqrt(count))
    full_age_mean = float(np.mean(age))
    full_age_std = float(np.std(age))
    full_age_standard = (age - full_age_mean) / full_age_std
    full_base = np.column_stack((np.ones(count), np.cos(phi_use), np.sin(phi_use)))
    full_design = np.column_stack(
        (
            full_base,
            full_age_standard,
            full_age_standard * np.cos(phi_use),
            full_age_standard * np.sin(phi_use),
        )
    )
    coefficient = _fit_fixed_scale_warp(Z_use, full_design, scale)
    return {
        "sample_role": role,
        "R_low_kpc": float(mode.R_low_kpc),
        "R_high_kpc": float(mode.R_high_kpc),
        "R_kpc": float(mode.R_kpc),
        "n_sources": count,
        "age_mean_gyr": full_age_mean,
        "age_standard_deviation_gyr": full_age_std,
        "reference_single_sech2_height_kpc": scale,
        "age_midplane_shift_kpc_per_age_sd": float(coefficient[3]),
        "age_m1_cos_kpc_per_age_sd": float(coefficient[4]),
        "age_m1_sin_kpc_per_age_sd": float(coefficient[5]),
        "age_m1_amplitude_kpc_per_age_sd": float(np.hypot(coefficient[4], coefficient[5])),
        "age_m1_amplitude_over_reference_height": float(
            np.hypot(coefficient[4], coefficient[5]) / scale
        ),
        "cv_delta_log_predictive_total": float(np.sum(difference)),
        "cv_delta_log_predictive_per_source": float(np.mean(difference)),
        "paired_se_per_source": standard_error,
        "paired_lower95_per_source": float(np.mean(difference) - 1.96 * standard_error),
        "paired_upper95_per_source": float(np.mean(difference) + 1.96 * standard_error),
        "_score_difference": difference,
    }


def _warp_age_cross_validation(
    populations,
    binwise_modes,
    age_lookup,
    *,
    folds,
    minimum_sources,
    workers,
    seed,
):
    tasks = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        task_index = 0
        for role in ROLE_ORDER:
            modes = binwise_modes.loc[
                binwise_modes["sample_role"] == role
            ].sort_values("R_low_kpc")
            for mode in modes.itertuples(index=False):
                if int(mode.n_parent) < minimum_sources:
                    continue
                tasks.append(
                    (
                        role,
                        executor.submit(
                            _warp_age_cv_one,
                            role,
                            populations[role],
                            mode,
                            age_lookup,
                            folds=folds,
                            seed=seed + 104729 * task_index,
                        ),
                    )
                )
                task_index += 1
    rows = []
    differences = {role: [] for role in ROLE_ORDER}
    for role, task in tasks:
        row = task.result()
        differences[role].append(row.pop("_score_difference"))
        rows.append(row)
    if not rows:
        raise ValueError("No radial bin contains enough sources for age/warp validation.")
    aggregate = {}
    for role in ROLE_ORDER:
        if not differences[role]:
            continue
        values = np.concatenate(differences[role])
        standard_error = float(np.std(values, ddof=1) / np.sqrt(len(values)))
        aggregate[role] = {
            "n_sources": int(len(values)),
            "cv_delta_log_predictive_per_source": float(np.mean(values)),
            "paired_lower95_per_source": float(np.mean(values) - 1.96 * standard_error),
            "paired_upper95_per_source": float(np.mean(values) + 1.96 * standard_error),
        }
    return pd.DataFrame(rows), aggregate


def _tail_gain_summary(comparisons, pooled_comparisons):
    summary = {}
    for role in ROLE_ORDER:
        role_rows = comparisons.loc[comparisons["sample_role"] == role].copy()
        if len(role_rows) == 0:
            continue
        versus_single = role_rows.loc[
            role_rows["reference_model"] == "single_sech2"
        ].copy()
        best_by_bin = (
            versus_single.sort_values("cv_delta_log_predictive_per_source")
            .groupby("age_bin_index", as_index=False)
            .tail(1)
        )
        within_gain = float(
            np.average(
                best_by_bin["cv_delta_log_predictive_per_source"],
                weights=best_by_bin["n_sources"],
            )
        )
        pooled = pooled_comparisons.loc[
            (pooled_comparisons["sample_role"] == role)
            & (pooled_comparisons["radial_scope"] == "pooled")
            & (pooled_comparisons["reference_model"] == "single_sech2")
        ]
        if len(pooled) != 2:
            raise ValueError(f"Expected two pooled tail alternatives for {role}.")
        pooled_gain = float(pooled["cv_delta_log_predictive_per_source"].max())
        attenuation = (
            float(1.0 - within_gain / pooled_gain) if pooled_gain > 0.0 else np.nan
        )
        summary[role] = {
            "pooled_best_tail_gain_per_source": pooled_gain,
            "age_stratified_best_tail_gain_per_source": within_gain,
            "age_stratification_attenuation_fraction": attenuation,
            "age_bins_tested": int(best_by_bin["age_bin_index"].nunique()),
        }
    return summary


def _plot_diagnostic(
    age_summary,
    tail_comparisons,
    pooled_comparisons,
    warp_table,
    outpath,
):
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.4))
    membership_axis, retention_axis, tail_axis, warp_axis = axes.ravel()
    for role in ROLE_ORDER:
        rows = age_summary.loc[age_summary["sample_role"] == role].sort_values(
            "age_median_gyr"
        )
        membership_axis.plot(
            rows["age_median_gyr"],
            rows["hot_probability_median"],
            color=ROLE_COLOURS[role],
            marker="o",
            label=ROLE_LABELS[role],
        )
        membership_axis.fill_between(
            rows["age_median_gyr"],
            rows["hot_probability_q16"],
            rows["hot_probability_q84"],
            color=ROLE_COLOURS[role],
            alpha=0.12,
        )
    membership_axis.set_xlabel("simulation-truth age [Gyr]")
    membership_axis.set_ylabel(r"$P(\mathrm{hot}\mid Z,R,\phi)$")
    membership_axis.set_ylim(-0.02, 1.02)
    membership_axis.grid(alpha=0.18)
    membership_axis.legend(frameon=False, fontsize=7.3)

    for role in ROLE_ORDER[1:]:
        rows = age_summary.loc[age_summary["sample_role"] == role].sort_values(
            "age_median_gyr"
        )
        retention_axis.plot(
            rows["age_median_gyr"],
            rows["retention_fraction_vs_full_parent"],
            color=ROLE_COLOURS[role],
            marker="o",
            label=ROLE_LABELS[role],
        )
    retention_axis.set_xlabel("simulation-truth age [Gyr]")
    retention_axis.set_ylabel("retained fraction of full parent")
    retention_axis.grid(alpha=0.18)
    retention_axis.legend(frameon=False, fontsize=7.3)

    for role in ("full_parent", "quality_selected_truth"):
        rows = tail_comparisons.loc[
            (tail_comparisons["sample_role"] == role)
            & (tail_comparisons["reference_model"] == "single_sech2")
        ].copy()
        rows = (
            rows.sort_values("cv_delta_log_predictive_per_source")
            .groupby("age_bin_index", as_index=False)
            .tail(1)
            .sort_values("age_median_gyr")
        )
        tail_axis.plot(
            rows["age_median_gyr"],
            rows["cv_delta_log_predictive_per_source"],
            color=ROLE_COLOURS[role],
            marker="o",
            label=f"{ROLE_LABELS[role]}: within age",
        )
        pooled = pooled_comparisons.loc[
            (pooled_comparisons["sample_role"] == role)
            & (pooled_comparisons["radial_scope"] == "pooled")
            & (pooled_comparisons["reference_model"] == "single_sech2")
        ]["cv_delta_log_predictive_per_source"].max()
        tail_axis.axhline(
            pooled,
            color=ROLE_COLOURS[role],
            ls="--",
            lw=1.0,
            alpha=0.7,
        )
    tail_axis.axhline(0.0, color="#64748b", lw=0.9)
    tail_axis.set_xlabel("simulation-truth age [Gyr]")
    tail_axis.set_ylabel(r"best held-out $\Delta\ln p$ per source vs single")
    tail_axis.grid(alpha=0.18)
    tail_axis.legend(frameon=False, fontsize=7.0)

    for role in ROLE_ORDER:
        rows = warp_table.loc[warp_table["sample_role"] == role].sort_values("R_kpc")
        warp_axis.plot(
            rows["R_kpc"],
            rows["cv_delta_log_predictive_per_source"],
            color=ROLE_COLOURS[role],
            marker="o",
            label=ROLE_LABELS[role],
        )
    warp_axis.axhline(0.0, color="#64748b", lw=0.9)
    warp_axis.set_xlabel(r"Galactocentric $R$ [kpc]")
    warp_axis.set_ylabel(r"age-interaction held-out $\Delta\ln p$ per source")
    warp_axis.grid(alpha=0.18)
    warp_axis.legend(frameon=False, fontsize=7.0)

    figure.suptitle("Simulation-truth age provenance of native vertical structure", y=0.985)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    save_figure_pdf(figure, outpath)
    plt.close(figure)


def make_native_age_provenance_diagnostic(
    parent,
    detected,
    cfg,
    flare_dir,
    mixture_dir,
    outdir,
):
    """Audit age provenance without treating simulation truth as a GW observable."""
    require_native_case(cfg)
    flare_dir = Path(flare_dir)
    mixture_dir = Path(mixture_dir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    audit_cfg = (
        ((cfg.get("native_recovery", {}) or {}).get("age_provenance_diagnostic", {}))
        or {}
    )
    if not bool(audit_cfg.get("enabled", True)):
        raise ValueError("Native simulation-truth age provenance diagnostic is disabled.")
    folds = int(audit_cfg.get("cross_validation_folds", 5))
    workers = int(audit_cfg.get("workers", 8))
    seed = int(audit_cfg.get("random_seed", 41903))
    minimum_age_bin = int(audit_cfg.get("minimum_sources_per_age_bin", 80))
    minimum_warp_bin = int(audit_cfg.get("minimum_sources_per_warp_bin", 60))
    quantiles = audit_cfg.get("age_quantiles", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    thresholds = audit_cfg.get("descriptive_thresholds", {}) or {}
    minimum_rho = float(thresholds.get("min_abs_spearman_rho", 0.10))
    maximum_pvalue = float(thresholds.get("max_spearman_pvalue", 0.01))
    minimum_attenuation = float(thresholds.get("min_tail_attenuation_fraction", 0.25))
    minimum_warp_gain = float(thresholds.get("min_warp_cv_gain_per_source", 0.001))
    if folds < 3 or workers < 1 or minimum_age_bin < 40 or minimum_warp_bin < 40:
        raise ValueError("Native age provenance diagnostic settings are invalid.")

    mode_path = flare_dir / "native_flare_binwise_sech2.csv"
    flare_status_path = flare_dir / "native_flare_diagnostic_status.json"
    mixture_fit_path = mixture_dir / "native_vertical_mixture_fits.csv"
    mixture_cv_path = mixture_dir / "native_vertical_mixture_cross_validation.csv"
    mixture_membership_path = mixture_dir / "native_vertical_mixture_membership.csv"
    mixture_status_path = mixture_dir / "native_vertical_mixture_status.json"
    required = (
        mode_path,
        flare_status_path,
        mixture_fit_path,
        mixture_cv_path,
        mixture_membership_path,
        mixture_status_path,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Native age provenance requires completed flare and vertical-mixture "
            f"diagnostics; missing {missing}."
        )
    flare_status = json.loads(flare_status_path.read_text(encoding="utf-8"))
    mixture_status = json.loads(mixture_status_path.read_text(encoding="utf-8"))
    if flare_status.get("version") != NATIVE_FLARE_DIAGNOSTIC_VERSION:
        raise ValueError("Native age provenance requires current v5 flare modes.")
    if mixture_status.get("version") != NATIVE_VERTICAL_MIXTURE_DIAGNOSTIC_VERSION:
        raise ValueError("Native age provenance requires current v1 mixture results.")

    age_lookup = _age_lookup(parent)
    binwise_modes = pd.read_csv(mode_path)
    mixture_fits = pd.read_csv(mixture_fit_path)
    pooled_comparisons = pd.read_csv(mixture_cv_path)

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
    groups, _ = _standardized_residual_groups(populations, binwise_modes)
    role_frames = {}
    for role in ROLE_ORDER:
        group = next(
            item
            for item in groups
            if item["sample_role"] == role and item["radial_scope"] == "pooled"
        )
        frame = _attach_age(group["metadata"], age_lookup, role)
        fitted = mixture_fits.loc[
            (mixture_fits["sample_role"] == role)
            & (mixture_fits["radial_scope"] == "pooled")
            & (mixture_fits["model"] == "double_sech2")
        ]
        if len(fitted) != 1:
            raise ValueError(f"Expected one pooled double-sech2 fit for {role}.")
        frame["hot_component_probability"] = _hot_membership_probability(
            frame["signed_standardized_residual"].to_numpy(dtype=float),
            fitted.iloc[0],
        )
        role_frames[role] = frame

    saved_membership = pd.read_csv(mixture_membership_path)
    saved_membership["source_id"] = saved_membership["source_id"].astype(str)
    rebuilt = role_frames["quality_selected_truth"][
        ["source_id", "hot_component_probability"]
    ].copy()
    check = saved_membership[["source_id", "hot_component_probability"]].merge(
        rebuilt,
        on="source_id",
        how="outer",
        validate="one_to_one",
        suffixes=("_saved", "_rebuilt"),
    )
    if len(check) != len(saved_membership) or not np.allclose(
        check["hot_component_probability_saved"],
        check["hot_component_probability_rebuilt"],
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise ValueError("Rebuilt hot membership does not reproduce the saved diagnostic.")

    edges = _quantile_age_edges(
        role_frames["full_parent"]["simulation_truth_age_gyr"], quantiles
    )
    age_summary, association = _role_age_summary(role_frames, edges)
    age_fits, age_comparisons = _age_stratified_tail_models(
        role_frames,
        edges,
        folds=folds,
        minimum_sources=minimum_age_bin,
        workers=workers,
        seed=seed,
    )
    warp_table, warp_summary = _warp_age_cross_validation(
        populations,
        binwise_modes,
        age_lookup,
        folds=folds,
        minimum_sources=minimum_warp_bin,
        workers=workers,
        seed=seed + 1000003,
    )
    tail_summary = _tail_gain_summary(age_comparisons, pooled_comparisons)

    quality_association = association["quality_selected_truth"]
    quality_tail = tail_summary["quality_selected_truth"]
    quality_warp = warp_summary["quality_selected_truth"]
    age_association_present = bool(
        abs(quality_association["spearman_rho_age_vs_hot_probability"])
        >= minimum_rho
        and quality_association["spearman_pvalue"] <= maximum_pvalue
    )
    age_mixing_material = bool(
        np.isfinite(quality_tail["age_stratification_attenuation_fraction"])
        and quality_tail["age_stratification_attenuation_fraction"]
        >= minimum_attenuation
    )
    age_dependent_warp_material = bool(
        quality_warp["paired_lower95_per_source"] > minimum_warp_gain
    )
    if age_association_present and age_mixing_material:
        assessment = "unresolved_age_mixing_is_a_material_tail_provenance"
    elif age_association_present:
        assessment = "age_association_present_but_within_age_tail_remains"
    else:
        assessment = "weak_age_association_tail_requires_other_provenance"

    age_summary_path = outdir / "native_age_provenance_summary.csv"
    age_fit_path = outdir / "native_age_provenance_age_stratified_fits.csv"
    age_cv_path = outdir / "native_age_provenance_age_stratified_cross_validation.csv"
    warp_path = outdir / "native_age_provenance_warp_cross_validation.csv"
    membership_path = outdir / "native_age_provenance_membership.csv"
    figure_path = outdir / "native_age_provenance_diagnostic.pdf"
    status_path = outdir / "native_age_provenance_status.json"
    age_summary.to_csv(age_summary_path, index=False)
    age_fits.to_csv(age_fit_path, index=False)
    age_comparisons.to_csv(age_cv_path, index=False)
    warp_table.to_csv(warp_path, index=False)
    role_frames["quality_selected_truth"].to_csv(membership_path, index=False)
    _plot_diagnostic(
        age_summary,
        age_comparisons,
        pooled_comparisons,
        warp_table,
        figure_path,
    )

    status = {
        "version": NATIVE_AGE_PROVENANCE_DIAGNOSTIC_VERSION,
        "upstream_flare_version": flare_status["version"],
        "upstream_mixture_version": mixture_status["version"],
        "diagnostic_only": True,
        "scientific_gate": False,
        "uses_simulation_truth_age": True,
        "gw_age_measurement": False,
        "formal_likelihood_changed": False,
        "reran_fisher": False,
        "reran_selection": False,
        "reran_nested": False,
        "age_bin_edges_gyr": [float(value) for value in edges],
        "age_association": association,
        "tail_gain_summary": tail_summary,
        "age_dependent_warp_summary": warp_summary,
        "descriptive_thresholds": {
            "min_abs_spearman_rho": minimum_rho,
            "max_spearman_pvalue": maximum_pvalue,
            "min_tail_attenuation_fraction": minimum_attenuation,
            "min_warp_cv_gain_per_source": minimum_warp_gain,
        },
        "quality_selected_age_association_present": age_association_present,
        "quality_selected_age_mixing_material": age_mixing_material,
        "quality_selected_age_dependent_warp_material": age_dependent_warp_material,
        "assessment": assessment,
        "products": {
            "age_summary_table": age_summary_path.name,
            "age_stratified_fit_table": age_fit_path.name,
            "age_stratified_cross_validation_table": age_cv_path.name,
            "warp_cross_validation_table": warp_path.name,
            "quality_selected_membership_table": membership_path.name,
            "figure": figure_path.name,
        },
        "interpretation_contract": (
            "This is a simulation-truth provenance audit, not a LISA stellar-age "
            "measurement. Age is never added to the Fisher or formal hierarchical "
            "likelihood. A correlation between age and geometric hot membership may "
            "explain an unresolved scale mixture but cannot identify chemical thin/thick disks."
        ),
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status
