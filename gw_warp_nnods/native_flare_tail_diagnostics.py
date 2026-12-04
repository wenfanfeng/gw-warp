from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis_domain import restrict_radial_analysis
from .native_flare_diagnostics import (
    NATIVE_FLARE_DIAGNOSTIC_VERSION,
    _source_subset,
    _truth_coordinates,
)
from .native_morphology import require_native_case
from .quality import information_quality_mask
from .utils import save_figure_pdf


NATIVE_FLARE_TAIL_DIAGNOSTIC_VERSION = "native-flare-residual-tail-v1"


def _sech2_absolute_survival(standardized_absolute_residual):
    value = np.maximum(np.asarray(standardized_absolute_residual, dtype=float), 0.0)
    return 1.0 - np.tanh(value)


def _tail_summary(standardized_absolute_residual, thresholds, quantiles):
    values = np.sort(np.asarray(standardized_absolute_residual, dtype=float))
    values = values[np.isfinite(values) & (values >= 0.0)]
    if len(values) == 0:
        raise ValueError("Native residual-tail summary received no finite residuals.")
    model_cdf = np.tanh(values)
    count = len(values)
    empirical_upper = np.arange(1, count + 1, dtype=float) / count
    empirical_lower = np.arange(count, dtype=float) / count
    ks_distance = float(
        max(
            np.max(empirical_upper - model_cdf),
            np.max(model_cdf - empirical_lower),
        )
    )
    result = {
        "n_sources": count,
        "ks_absolute_residual_cdf": ks_distance,
    }
    for threshold in thresholds:
        label = f"x{float(threshold):g}".replace(".", "p")
        empirical = float(np.mean(values > float(threshold)))
        expected = float(_sech2_absolute_survival(threshold))
        result[f"empirical_survival_{label}"] = empirical
        result[f"sech2_survival_{label}"] = expected
        result[f"tail_ratio_{label}"] = empirical / expected
    for probability in quantiles:
        label = f"q{100.0 * float(probability):g}".replace(".", "p")
        empirical = float(np.quantile(values, float(probability)))
        expected = float(np.arctanh(float(probability)))
        result[f"empirical_abs_standardized_{label}"] = empirical
        result[f"sech2_abs_standardized_{label}"] = expected
        result[f"quantile_ratio_{label}"] = empirical / expected
    return result


def _tail_curve(standardized_absolute_residual, grid):
    values = np.asarray(standardized_absolute_residual, dtype=float)
    values = values[np.isfinite(values) & (values >= 0.0)]
    grid = np.asarray(grid, dtype=float)
    counts = np.asarray([np.count_nonzero(values > value) for value in grid])
    empirical = counts / len(values)
    expected = _sech2_absolute_survival(grid)
    return counts, empirical, expected, empirical / expected


def _native_residual_tail_tables(
    populations,
    binwise_modes,
    *,
    curve_grid,
    thresholds,
    quantiles,
):
    summary_rows = []
    curve_rows = []
    standardized_by_role = {}

    def append_scope(role, scope, R_low, R_high, R_center, values):
        summary_rows.append(
            {
                "sample_role": role,
                "radial_scope": scope,
                "R_low_kpc": R_low,
                "R_high_kpc": R_high,
                "R_kpc": R_center,
                **_tail_summary(values, thresholds, quantiles),
            }
        )
        counts, empirical, expected, ratio = _tail_curve(values, curve_grid)
        for grid_value, count, observed, model, tail_ratio in zip(
            curve_grid,
            counts,
            empirical,
            expected,
            ratio,
        ):
            curve_rows.append(
                {
                    "sample_role": role,
                    "radial_scope": scope,
                    "R_low_kpc": R_low,
                    "R_high_kpc": R_high,
                    "R_kpc": R_center,
                    "standardized_absolute_residual": float(grid_value),
                    "empirical_tail_count": int(count),
                    "empirical_survival": float(observed),
                    "sech2_survival": float(model),
                    "tail_ratio": float(tail_ratio),
                }
            )

    required_mode_columns = {
        "sample_role",
        "R_low_kpc",
        "R_high_kpc",
        "R_kpc",
        "n_parent",
        "joint_z0_kpc",
        "joint_a1_cos_kpc",
        "joint_b1_sin_kpc",
        "joint_sech2_height_kpc",
    }
    if not required_mode_columns.issubset(binwise_modes.columns):
        missing = sorted(required_mode_columns.difference(binwise_modes.columns))
        raise KeyError(f"Native residual-tail diagnostic lacks binwise columns {missing}.")

    for role, population in populations.items():
        role_modes = binwise_modes.loc[
            binwise_modes["sample_role"] == role
        ].sort_values("R_low_kpc")
        if len(role_modes) == 0:
            raise ValueError(f"Native residual-tail diagnostic has no modes for {role}.")
        R, phi, Z = _truth_coordinates(population)
        finite = np.isfinite(R) & np.isfinite(phi) & np.isfinite(Z)
        pooled = []
        for mode in role_modes.itertuples(index=False):
            use = (
                finite
                & (R >= float(mode.R_low_kpc))
                & (R < float(mode.R_high_kpc))
            )
            count = int(np.count_nonzero(use))
            if count != int(mode.n_parent):
                raise ValueError(
                    f"Native residual-tail count mismatch for {role} at "
                    f"{mode.R_low_kpc:g}--{mode.R_high_kpc:g} kpc: "
                    f"{count} != {mode.n_parent}."
                )
            mu = (
                float(mode.joint_z0_kpc)
                + float(mode.joint_a1_cos_kpc) * np.cos(phi[use])
                + float(mode.joint_b1_sin_kpc) * np.sin(phi[use])
            )
            height = float(mode.joint_sech2_height_kpc)
            if not np.isfinite(height) or height <= 0.0:
                raise ValueError("Native residual-tail diagnostic found an invalid height.")
            standardized = np.abs(Z[use] - mu) / height
            pooled.append(standardized)
            append_scope(
                role,
                "radial_bin",
                float(mode.R_low_kpc),
                float(mode.R_high_kpc),
                float(mode.R_kpc),
                standardized,
            )
        pooled = np.concatenate(pooled)
        standardized_by_role[role] = pooled
        append_scope(role, "pooled", None, None, None, pooled)
    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows), standardized_by_role


def make_native_flare_tail_diagnostic(parent, detected, cfg, outdir):
    """Test fitted native vertical residuals against one sech2 distribution."""
    require_native_case(cfg)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    diagnostic_cfg = (
        ((cfg.get("native_recovery", {}) or {}).get("flare_diagnostic", {}) or {})
        .get("residual_tail", {})
        or {}
    )
    enabled = bool(diagnostic_cfg.get("enabled", True))
    curve_max = float(
        diagnostic_cfg.get("curve_max_standardized_absolute_residual", 4.0)
    )
    curve_points = int(diagnostic_cfg.get("curve_points", 121))
    thresholds = np.asarray(
        diagnostic_cfg.get("tail_thresholds", [1.0, 2.0, 3.0, 4.0]),
        dtype=float,
    )
    quantiles = np.asarray(
        diagnostic_cfg.get("absolute_residual_quantiles", [0.9, 0.95, 0.99]),
        dtype=float,
    )
    if not enabled:
        raise ValueError("Native residual-tail diagnostic requires residual_tail.enabled=true.")
    if curve_max <= 0.0 or curve_points < 41:
        raise ValueError("Native residual-tail curve settings are invalid.")
    if (
        thresholds.ndim != 1
        or len(thresholds) == 0
        or np.any(~np.isfinite(thresholds))
        or np.any(thresholds <= 0.0)
        or np.any(thresholds > curve_max)
        or np.any(np.diff(thresholds) <= 0.0)
    ):
        raise ValueError("Native residual-tail thresholds must be increasing within the grid.")
    if (
        quantiles.ndim != 1
        or len(quantiles) == 0
        or np.any(~np.isfinite(quantiles))
        or np.any(quantiles <= 0.0)
        or np.any(quantiles >= 1.0)
        or np.any(np.diff(quantiles) <= 0.0)
    ):
        raise ValueError("Native residual-tail quantiles must increase inside (0, 1).")

    mode_path = outdir / "native_flare_binwise_sech2.csv"
    upstream_status_path = outdir / "native_flare_diagnostic_status.json"
    if not mode_path.is_file() or not upstream_status_path.is_file():
        raise FileNotFoundError(
            "Native residual-tail diagnostic requires completed v5 flare products. "
            "Run cluster/submit_native_flare_diagnostic.sh first."
        )
    upstream_status = json.loads(upstream_status_path.read_text(encoding="utf-8"))
    if upstream_status.get("version") != NATIVE_FLARE_DIAGNOSTIC_VERSION:
        raise ValueError(
            "Native residual-tail diagnostic requires the current v5 flare diagnostic."
        )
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
    curve_grid = np.unique(
        np.r_[np.linspace(0.0, curve_max, curve_points), thresholds]
    )
    summary, curves, _ = _native_residual_tail_tables(
        populations,
        binwise_modes,
        curve_grid=curve_grid,
        thresholds=thresholds,
        quantiles=quantiles,
    )
    summary_path = outdir / "native_flare_residual_tail_summary.csv"
    curve_path = outdir / "native_flare_residual_tail_curves.csv"
    summary.to_csv(summary_path, index=False)
    curves.to_csv(curve_path, index=False)

    role_styles = {
        "full_parent": ("full parent", "#dc2626"),
        "snr_detected_truth": ("SNR-detected truth", "#7c3aed"),
        "quality_selected_truth": ("quality-selected truth", "#059669"),
    }
    figure, axes = plt.subplots(1, 3, figsize=(11.6, 4.2))
    survival_axis, bin_axis, quantile_axis = axes
    survival_axis.plot(
        curve_grid,
        _sech2_absolute_survival(curve_grid),
        color="#111827",
        lw=1.5,
        ls="--",
        label=r"single $\mathrm{sech}^2$ expectation",
    )
    for role, (label, color) in role_styles.items():
        curve = curves.loc[
            (curves["sample_role"] == role)
            & (curves["radial_scope"] == "pooled")
        ]
        positive = curve["empirical_survival"] > 0.0
        survival_axis.plot(
            curve.loc[positive, "standardized_absolute_residual"],
            curve.loc[positive, "empirical_survival"],
            color=color,
            lw=1.4,
            label=label,
        )
    survival_axis.set_yscale("log")
    survival_axis.set_xlabel(r"standardized $|Z-\mu|/h$")
    survival_axis.set_ylabel("survival probability")
    survival_axis.grid(alpha=0.18, which="both")
    survival_axis.legend(frameon=False, fontsize=6.7, loc="upper right")

    full_bin_curves = curves.loc[
        (curves["sample_role"] == "full_parent")
        & (curves["radial_scope"] == "radial_bin")
    ]
    colour_values = plt.cm.viridis(
        np.linspace(0.10, 0.90, full_bin_curves["R_low_kpc"].nunique())
    )
    for color, ((low, high), curve) in zip(
        colour_values,
        full_bin_curves.groupby(["R_low_kpc", "R_high_kpc"], sort=True),
    ):
        positive = (curve["tail_ratio"] > 0.0) & (
            curve["standardized_absolute_residual"] >= 0.25
        )
        bin_axis.plot(
            curve.loc[positive, "standardized_absolute_residual"],
            curve.loc[positive, "tail_ratio"],
            color=color,
            lw=1.05,
            alpha=0.78,
            label=rf"${low:g}\!\leq\!R\!<\!{high:g}$ kpc",
        )
    pooled_curve = curves.loc[
        (curves["sample_role"] == "full_parent")
        & (curves["radial_scope"] == "pooled")
    ]
    positive = (pooled_curve["tail_ratio"] > 0.0) & (
        pooled_curve["standardized_absolute_residual"] >= 0.25
    )
    bin_axis.plot(
        pooled_curve.loc[positive, "standardized_absolute_residual"],
        pooled_curve.loc[positive, "tail_ratio"],
        color="#111827",
        lw=1.8,
        label="all outer bins",
    )
    bin_axis.axhline(1.0, color="#6b7280", lw=1.0, ls="--")
    bin_axis.set_yscale("log")
    bin_axis.set_xlabel(r"standardized $|Z-\mu|/h$")
    bin_axis.set_ylabel(r"empirical / $\mathrm{sech}^2$ survival")
    bin_axis.grid(alpha=0.18, which="both")
    bin_axis.legend(frameon=False, fontsize=5.9, loc="best", ncol=2)

    full_bin_summary = summary.loc[
        (summary["sample_role"] == "full_parent")
        & (summary["radial_scope"] == "radial_bin")
    ].sort_values("R_kpc")
    quantile_styles = ((0.9, "o", "#f59e0b"), (0.95, "s", "#0891b2"), (0.99, "^", "#7c3aed"))
    for probability, marker, color in quantile_styles:
        label = f"q{100.0 * probability:g}".replace(".", "p")
        quantile_axis.plot(
            full_bin_summary["R_kpc"],
            full_bin_summary[f"quantile_ratio_{label}"],
            color=color,
            marker=marker,
            ms=4.2,
            lw=1.25,
            label=rf"$q_{{{100.0 * probability:g}}}$ ratio",
        )
    quantile_axis.axhline(1.0, color="#6b7280", lw=1.0, ls="--")
    quantile_axis.set_xlabel(r"Galactocentric $R$ [kpc]")
    quantile_axis.set_ylabel(r"empirical / $\mathrm{sech}^2$ $|u|$ quantile")
    quantile_axis.grid(alpha=0.18)
    quantile_axis.legend(frameon=False, fontsize=6.7, loc="best")
    figure.suptitle(
        r"Native vertical residual tails relative to the fitted single $\mathrm{sech}^2$ model"
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    figure_path = outdir / "native_flare_residual_tail_diagnostic.pdf"
    save_figure_pdf(figure, figure_path)
    plt.close(figure)

    pooled_status = {}
    for row in summary.loc[summary["radial_scope"] == "pooled"].itertuples(
        index=False
    ):
        pooled_status[row.sample_role] = {
            name: (
                int(value)
                if name == "n_sources"
                else float(value)
            )
            for name, value in row._asdict().items()
            if name
            not in {
                "sample_role",
                "radial_scope",
                "R_low_kpc",
                "R_high_kpc",
                "R_kpc",
            }
        }
    status = {
        "version": NATIVE_FLARE_TAIL_DIAGNOSTIC_VERSION,
        "upstream_version": upstream_status["version"],
        "diagnostic_only": True,
        "scientific_gate": False,
        "reran_selection": False,
        "reran_nested": False,
        "standardization": (
            "absolute residuals use each radial bin's converged joint unbinned "
            "sech2 mode for local z0, m=1 cosine/sine coefficients, and height"
        ),
        "single_sech2_absolute_survival": "P(|u|>x)=1-tanh(x)",
        "curve_max_standardized_absolute_residual": curve_max,
        "curve_points": len(curve_grid),
        "tail_thresholds": [float(value) for value in thresholds],
        "absolute_residual_quantiles": [float(value) for value in quantiles],
        "products": {
            "summary_table": summary_path.name,
            "curve_table": curve_path.name,
            "figure": figure_path.name,
        },
        "pooled_results": pooled_status,
        "interpretation_contract": (
            "Tail ratios above one and upper-quantile ratios above one indicate that "
            "the catalogue residuals are heavier-tailed than a single sech2 law after "
            "local warp and scale fitting. This is a model-adequacy diagnostic, not a "
            "parameter-recovery or evidence gate."
        ),
    }
    status_path = outdir / "native_flare_residual_tail_status.json"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status
