from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .catalogue import embedding_config_fingerprint, resolve_catalogue_source
from .fisher import fisher_config_fingerprint
from .figure_style import legend_above, paper_plot
from .likelihood import (
    SELECTION_CONTROL_VARIATE_VERSION,
    likelihood_config_fingerprint,
    matched_m3_reference_theta,
    parameter_names,
)
from .plots import (
    CONTROLLED_RECOVERY_PLOT_VERSION,
    POSTERIOR_CURVE_QUANTILE_METHOD,
    RECOVERY_RESIDUAL_DEFINITION,
    plot_resolved_tomography_summary,
)
from .selection import (
    SELECTION_RQMC_METHOD,
    SELECTION_VALIDATION_VERSION,
    selection_full_config_fingerprint,
)
from .selection_convergence import (
    DEFAULT_MAX_SUPPORT_LOGEVIDENCE_ERROR,
    DEFAULT_MIN_SELECTION_REWEIGHTED_ESS_FRACTION,
)
from .utils import load_config


ASIMOV_MODEL = "matched_static_warp_flare"
ASIMOV_CLOSURE_VERSION = "noiseless-asimov-hierarchical-closure-v9"
ASIMOV_CENTRE_TOLERANCE_KPC = 1.0e-7
SIGMA_QUANTILES = {
    "1sigma": (0.158655, 0.841345),
    "2sigma": (0.022750, 0.977250),
    "3sigma": (0.001350, 0.998650),
}

PARAMETER_PLOT_LABELS = {
    "z0": r"$z_0\;[\mathrm{kpc}]$",
    "ln_h_ref": r"$\ln(h_{\rm ref}/\mathrm{kpc})$",
    "A20": r"$A_{20}\;[\mathrm{kpc}]$",
    "beta": r"$\beta$",
    "Rw": r"$R_{\rm w}\;[\mathrm{kpc}]$",
    "phiw": r"$\phi_{\rm w}\;[\mathrm{rad}]$",
}


def _parameter_plot_label(parameter: str) -> str:
    """Return a publication-readable mathtext label for an M3 parameter."""
    return PARAMETER_PLOT_LABELS.get(str(parameter), rf"${parameter}$")


def _observed_truth_cartesian_separation(detected: pd.DataFrame) -> np.ndarray:
    """Return physical centre residuals without the cylindrical phi singularity."""
    required = {
        "R_true_kpc",
        "phi_true_rad",
        "Z_true_kpc",
        "R_observed_kpc",
        "phi_observed_rad",
        "Z_observed_kpc",
    }
    missing = required.difference(detected.columns)
    if missing:
        raise KeyError(f"Asimov centre audit is missing columns: {sorted(missing)}")
    R_true = detected["R_true_kpc"].to_numpy(dtype=float)
    phi_true = detected["phi_true_rad"].to_numpy(dtype=float)
    Z_true = detected["Z_true_kpc"].to_numpy(dtype=float)
    R_observed = detected["R_observed_kpc"].to_numpy(dtype=float)
    phi_observed = detected["phi_observed_rad"].to_numpy(dtype=float)
    Z_observed = detected["Z_observed_kpc"].to_numpy(dtype=float)
    truth = np.column_stack(
        (R_true * np.cos(phi_true), R_true * np.sin(phi_true), Z_true)
    )
    observed = np.column_stack(
        (
            R_observed * np.cos(phi_observed),
            R_observed * np.sin(phi_observed),
            Z_observed,
        )
    )
    return np.linalg.norm(observed - truth, axis=1)


def _observed_centres_within_numerical_tolerance(
    detected: pd.DataFrame,
    tolerance_kpc: float = ASIMOV_CENTRE_TOLERANCE_KPC,
) -> tuple[bool, float]:
    """Evaluate the deterministic-centre gate and return its maximum residual."""
    tolerance_kpc = float(tolerance_kpc)
    if not np.isfinite(tolerance_kpc) or tolerance_kpc <= 0.0:
        raise ValueError("Asimov centre tolerance must be finite and positive.")
    separation = _observed_truth_cartesian_separation(detected)
    finite = bool(len(separation) > 0 and np.all(np.isfinite(separation)))
    maximum = float(np.max(separation)) if finite else float("inf")
    return bool(finite and maximum <= tolerance_kpc), maximum


def asimov_root(cfg) -> Path:
    return Path(cfg["output_dir"]) / "asimov_hierarchical_closure"


def asimov_config_path(cfg) -> Path:
    return asimov_root(cfg) / "config.yaml"


def asimov_status_path(cfg) -> Path:
    return asimov_root(cfg) / "asimov_closure_status.json"


def _asimov_contract_payload(cfg, *, canonical_defaults=True) -> dict:
    """Describe the closure contract, independent of YAML default spelling."""
    nested = cfg.get("nested_sampling", {}) or {}
    validation = copy.deepcopy(
        ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    )
    # The Asimov member always validates M3 only.  Do not include the
    # data-dependent pilot-support fingerprint from the later noisy production
    # directory: creating those unrelated H0-H3 pilot files must not invalidate
    # an already accepted Asimov closure receipt.
    validation.pop("models", None)
    if canonical_defaults:
        # Historical Asimov configs omitted these two options. The evaluator
        # already used exactly these defaults, so writing them explicitly must
        # not invalidate a completed closure. Non-default values remain binding.
        for key, default in (
            ("max_support_logevidence_error", DEFAULT_MAX_SUPPORT_LOGEVIDENCE_ERROR),
            (
                "min_selection_reweighted_ess_fraction",
                DEFAULT_MIN_SELECTION_REWEIGHTED_ESS_FRACTION,
            ),
        ):
            if key in validation and validation[key] == default:
                validation.pop(key)
    return {
        "version": ASIMOV_CLOSURE_VERSION,
        "model": ASIMOV_MODEL,
        "embedding": embedding_config_fingerprint(cfg),
        "fisher": fisher_config_fingerprint(cfg),
        "likelihood": likelihood_config_fingerprint(cfg),
        "selection_pool": selection_full_config_fingerprint(cfg),
        "selection_validation": {
            "version": SELECTION_VALIDATION_VERSION,
            "estimator": SELECTION_CONTROL_VARIATE_VERSION,
            "rqmc_method": SELECTION_RQMC_METHOD,
            "target_models": [ASIMOV_MODEL],
            "settings": validation,
        },
        "nested": {
            key: nested.get(key)
            for key in ("nlive", "dlogz", "sample", "bound")
        },
    }


def _contract_payload_fingerprint(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def asimov_contract_fingerprint(cfg) -> str:
    """Fingerprint effective production settings, not omitted/explicit defaults."""
    return _contract_payload_fingerprint(_asimov_contract_payload(cfg))


def _asimov_member_config(cfg) -> dict:
    """Apply the intentional Asimov overrides without writing any files."""
    member = copy.deepcopy(cfg)
    base_root = Path(cfg["output_dir"]).resolve()
    member["output_dir"] = str(base_root / "asimov_hierarchical_closure")
    member.setdefault("inference", {})["simulate_measurement_noise"] = False
    nested = member.setdefault("nested_sampling", {})
    nested["models"] = [ASIMOV_MODEL]
    nested["run_prior_sensitivity"] = False
    nested.setdefault("likelihood_cache", {})["rebuild"] = False
    selection = member.setdefault("selection", {})
    selection["rebuild"] = False
    # Selection is independent of the observed measurement realization; share
    # its immutable shard dataset with the later noisy publication run.
    selection["injection_pool_path"] = str(
        base_root / "selection" / "injection_pool.parquet"
    )
    member.setdefault("paper", {})["require_calibration"] = False
    return member


def _require_matching_asimov_member(cfg, member_cfg) -> None:
    """Never restamp old scientific products for genuinely changed settings."""
    expected = _asimov_contract_payload(_asimov_member_config(cfg))
    recorded = _asimov_contract_payload(member_cfg)
    differences = [key for key in expected if expected[key] != recorded[key]]
    if differences:
        raise RuntimeError(
            "Cannot refresh the Asimov receipt: the saved Asimov config differs "
            "from the current production contract in "
            f"{', '.join(differences)}. Existing products and status are unchanged. "
            "Inspect the saved config.yaml and use scientifically matching "
            "settings; do not edit the status fingerprint by hand."
        )


def prepare_asimov_config(config_path, cfg=None) -> Path:
    """Create one production-resolution, selection-corrected Asimov run."""
    config_path = Path(config_path).resolve()
    cfg = copy.deepcopy(
        cfg if cfg is not None else resolve_catalogue_source(load_config(config_path))
    )
    member = _asimov_member_config(cfg)
    run_root = Path(member["output_dir"])
    member["asimov_closure"] = {
        "version": ASIMOV_CLOSURE_VERSION,
        "production_contract_fingerprint": asimov_contract_fingerprint(cfg),
        "base_config": str(config_path),
        "model": ASIMOV_MODEL,
        "scientific_name": "Noiseless Asimov hierarchical closure test",
        "formal_submission_prerequisite": True,
    }
    run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / "config.yaml"
    path.write_text(yaml.safe_dump(member, sort_keys=False), encoding="utf-8")
    return path


def _normalized_weights(samples: pd.DataFrame) -> np.ndarray:
    logw = samples["logwt"].to_numpy(dtype=float)
    finite = np.isfinite(logw)
    if not np.any(finite):
        raise ValueError("Asimov posterior contains no finite log weights.")
    weights = np.zeros(len(samples), dtype=float)
    weights[finite] = np.exp(logw[finite] - np.max(logw[finite]))
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Asimov posterior weights cannot be normalized.")
    return weights / total


def _weighted_quantile(values, weights, quantiles):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights >= 0.0)
    values, weights = values[valid], weights[valid]
    if len(values) == 0 or float(np.sum(weights)) <= 0.0:
        return np.full(len(quantiles), np.nan)
    order = np.argsort(values, kind="mergesort")
    values, weights = values[order], weights[order]
    cdf = (np.cumsum(weights) - 0.5 * weights) / np.sum(weights)
    return np.interp(quantiles, cdf, values, left=values[0], right=values[-1])


def _closure_table(samples: pd.DataFrame) -> pd.DataFrame:
    names = parameter_names(ASIMOV_MODEL)
    truth = matched_m3_reference_theta()
    weights = _normalized_weights(samples)
    probabilities = np.asarray(
        [
            SIGMA_QUANTILES["3sigma"][0],
            SIGMA_QUANTILES["2sigma"][0],
            0.025,
            SIGMA_QUANTILES["1sigma"][0],
            0.16,
            0.5,
            0.84,
            SIGMA_QUANTILES["1sigma"][1],
            0.975,
            SIGMA_QUANTILES["2sigma"][1],
            SIGMA_QUANTILES["3sigma"][1],
        ]
    )
    rows = []
    for index, (name, true_value) in enumerate(zip(names, truth)):
        column = name if name in samples else f"theta{index}"
        if column not in samples:
            raise KeyError(f"Asimov posterior is missing {name!r} / theta{index}.")
        quantiles = dict(
            zip(
                probabilities,
                _weighted_quantile(
                    samples[column].to_numpy(dtype=float),
                    weights,
                    probabilities,
                ),
            )
        )
        q3lo = quantiles[SIGMA_QUANTILES["3sigma"][0]]
        q2lo = quantiles[SIGMA_QUANTILES["2sigma"][0]]
        q1lo = quantiles[SIGMA_QUANTILES["1sigma"][0]]
        median = quantiles[0.5]
        q1hi = quantiles[SIGMA_QUANTILES["1sigma"][1]]
        q2hi = quantiles[SIGMA_QUANTILES["2sigma"][1]]
        q3hi = quantiles[SIGMA_QUANTILES["3sigma"][1]]
        q2p5, q16 = quantiles[0.025], quantiles[0.16]
        q84, q97p5 = quantiles[0.84], quantiles[0.975]
        sigma68 = 0.5 * (q1hi - q1lo)
        bias = median - true_value
        bias_sigma68 = bias / max(
            abs(sigma68), np.finfo(float).tiny
        )
        covered68 = bool(q16 <= true_value <= q84)
        covered95 = bool(q2p5 <= true_value <= q97p5)
        truth_in_3sigma = bool(q3lo <= true_value <= q3hi)
        if covered68:
            interpretation = "injected truth inside 68% credible interval"
        elif covered95:
            interpretation = "injected truth inside 95% credible interval"
        elif truth_in_3sigma:
            interpretation = (
                "injected truth outside 95% but inside 3-sigma credible interval; "
                "manual scientific review required"
            )
        else:
            interpretation = "injected truth outside 3-sigma credible interval"
        rows.append(
            {
                "model": ASIMOV_MODEL,
                "parameter": name,
                "truth": float(true_value),
                "median": float(median),
                "q0p135": float(q3lo),
                "q2p275": float(q2lo),
                "q15p865": float(q1lo),
                "q84p135": float(q1hi),
                "q97p725": float(q2hi),
                "q99p865": float(q3hi),
                # Legacy-compatible central intervals retained alongside the
                # exact Gaussian one/two/three-sigma quantiles.
                "q2p5": float(q2p5),
                "q16": float(q16),
                "q84": float(q84),
                "q97p5": float(q97p5),
                "sigma68": float(sigma68),
                "bias": float(bias),
                "bias_sigma68": float(bias_sigma68),
                "absolute_median_shift_sigma": float(abs(bias_sigma68)),
                "covered68": covered68,
                "covered95": covered95,
                "truth_in_1sigma": bool(q1lo <= true_value <= q1hi),
                "truth_in_2sigma": bool(q2lo <= true_value <= q2hi),
                "truth_in_3sigma": truth_in_3sigma,
                "interpretation": interpretation,
            }
        )
    return pd.DataFrame(rows)


def _standardized_closure_coordinates(table: pd.DataFrame):
    """Return median and central-68% interval in truth-centred sigma68 units."""
    sigma68 = np.maximum(
        np.abs(table["sigma68"].to_numpy(dtype=float)),
        np.finfo(float).tiny,
    )
    truth = table["truth"].to_numpy(dtype=float)
    median = table["median"].to_numpy(dtype=float)
    lower = table["q15p865"].to_numpy(dtype=float)
    upper = table["q84p135"].to_numpy(dtype=float)
    return (
        (median - truth) / sigma68,
        (lower - truth) / sigma68,
        (upper - truth) / sigma68,
    )


@paper_plot
def _plot_parameter_closure(
    table,
    outfile,
    *,
    title=r"Noiseless Asimov $M_3$ parameter closure",
):
    """Plot one ordered forest diagram in truth-centred sigma68 units."""
    centres, lower, upper = _standardized_closure_coordinates(table)
    y = np.arange(len(table), dtype=float)
    fig, axis = plt.subplots(figsize=(4.7, 3.6))
    axis.axvspan(-3.0, 3.0, color="#dbeafe", alpha=0.48, zorder=0)
    axis.axvspan(-2.0, 2.0, color="#93c5fd", alpha=0.34, zorder=0)
    axis.axvspan(-1.0, 1.0, color="#60a5fa", alpha=0.26, zorder=0)
    for index, (centre, lo, hi) in enumerate(zip(centres, lower, upper)):
        axis.errorbar(
            centre,
            y[index],
            xerr=np.asarray([[centre - lo], [hi - centre]]),
            fmt="o",
            ms=6.5,
            color="#111827",
            ecolor="#2563eb",
            elinewidth=1.6,
            capsize=3.5,
            capthick=1.3,
            zorder=3,
        )
    axis.axvline(
        0.0,
        color="#dc2626",
        ls="--",
        lw=1.5,
        zorder=2,
    )
    axis.set_xlim(-3.0, 3.0)
    axis.set_yticks(y)
    axis.set_yticklabels(
        [_parameter_plot_label(parameter) for parameter in table.parameter]
    )
    axis.set_ylim(len(table) - 0.5, -1.65)
    axis.set_xlabel(
        r"$(\widetilde{\theta}-\theta_{\rm true})/\sigma_{68}$"
    )
    if title:
        axis.set_title(title)
    axis.grid(axis="x", alpha=0.20)
    axis.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color="#111827",
                markersize=6.5,
                label="posterior median",
            ),
            Line2D(
                [],
                [],
                color="#dc2626",
                linestyle="--",
                linewidth=1.5,
                label="injected truth",
            ),
        ],
        frameon=False,
        fontsize=9.5,
        ncol=1,
        loc="upper right",
    )
    fig.tight_layout()
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)


@paper_plot
def _selection_products(member_cfg, run_root):
    """Copy the full M3 support audit and plot its three numerical errors."""
    selection_dir = Path(run_root) / "selection"
    table_path = selection_dir / "selection_convergence.csv"
    status_path = selection_dir / "selection_convergence.json"
    if not table_path.is_file() or not status_path.is_file():
        raise FileNotFoundError(
            f"Missing formal Asimov selection products in {selection_dir}."
        )
    table = pd.read_csv(table_path)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    support = table.loc[table.model.astype(str) == ASIMOV_MODEL].copy()
    if "is_reference" in support:
        support = support.loc[~support.is_reference.astype(bool)].copy()
    if len(support) == 0:
        raise ValueError("The Asimov selection audit contains no M3 support points.")
    support_path = Path(run_root) / "asimov_selection_support_points.csv"
    support.to_csv(support_path, index=False)
    table.to_csv(Path(run_root) / "asimov_selection_convergence.csv", index=False)
    (Path(run_root) / "asimov_selection_convergence.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )

    validation = member_cfg["selection"]["validation"]
    metrics = (
        (
            "node_doubling_absolute_shift",
            float(validation["max_loglike_error"]),
            r"$|\Delta\ln\mathcal{L}_{\rm sel}|_{\rm node}$",
        ),
        (
            "time_grid_absolute_shift",
            float(validation["max_loglike_error"]),
            r"$|\Delta\ln\mathcal{L}_{\rm sel}|_{\rm time}$",
        ),
        (
            "rqmc_95_halfwidth",
            float(validation["max_rqmc_loglike_error"]),
            r"$H_{95}^{\rm RQMC}(\ln\mathcal{L}_{\rm sel})$",
        ),
    )
    x = (
        support.point_index.to_numpy(dtype=int)
        if "point_index" in support
        else np.arange(1, len(support) + 1)
    )
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.8), sharex=True)
    for axis, (column, tolerance, label) in zip(axes, metrics):
        if column not in support:
            raise KeyError(f"Selection audit is missing {column!r}.")
        values = support[column].to_numpy(dtype=float)
        failed = np.isfinite(values) & (values > tolerance)
        axis.plot(x, values, "o-", ms=3.0, lw=0.8, color="#2563eb")
        axis.scatter(x[failed], values[failed], marker="x", s=28, color="#dc2626", zorder=3)
        axis.axhline(
            tolerance,
            color="#dc2626",
            ls="--",
            lw=1.0,
            label=rf"$\epsilon_{{\rm max}}={tolerance:g}$",
        )
        axis.set_ylabel(label)
        axis.grid(alpha=0.18)
        axis.legend(frameon=False, fontsize=8, loc="upper right")
    axes[-1].set_xlabel(r"$M_3$ posterior-support point")
    axes[0].set_title(
        r"Noiseless Asimov $M_3$ selection-convergence audit"
    )
    fig.tight_layout()
    figure_path = Path(run_root) / "asimov_selection_convergence.pdf"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return support_path, figure_path, status


def _closure_gate_fields(all_contracts, all_in_2sigma, all_in_3sigma):
    """Return the formal two-sigma gate and the diagnostic three-sigma tier."""
    hard_3sigma = bool(all_contracts and all_in_3sigma)
    formal_2sigma = bool(all_contracts and all_in_2sigma)
    return {
        "hard_3sigma_gate_pass": hard_3sigma,
        "formal_2sigma_gate_pass": formal_2sigma,
        # Retain the previous review-field name as an explicit alias in the
        # machine-readable status, but it now has formal-gate semantics.
        "two_sigma_review_pass": formal_2sigma,
        "two_to_three_sigma_displacement": bool(
            hard_3sigma and not formal_2sigma
        ),
        "manual_scientific_review_required": bool(
            hard_3sigma and not formal_2sigma
        ),
        "closure_assessment": (
            "formal_pass_within_2sigma"
            if formal_2sigma
            else (
                "formal_fail_2to3sigma_displacement"
                if hard_3sigma
                else "formal_fail_outside_3sigma_or_contract"
            )
        ),
        "all_closure_gates_pass": formal_2sigma,
    }


@paper_plot
def _plot_marginals(
    samples,
    table,
    outfile,
    *,
    title=r"Noiseless Asimov $M_3$ posterior marginals",
):
    weights = _normalized_weights(samples)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4))
    for index, (axis, row) in enumerate(zip(axes.flat, table.itertuples())):
        column = row.parameter if row.parameter in samples else f"theta{index}"
        values = samples[column].to_numpy(dtype=float)
        lo = min(row.q0p135, row.truth, row.median)
        hi = max(row.q99p865, row.truth, row.median)
        padding = 0.06 * max(hi - lo, np.finfo(float).eps)
        plot_lo, plot_hi = lo - padding, hi + padding
        axis.axvspan(
            row.q0p135,
            row.q99p865,
            color="#dbeafe",
            alpha=0.48,
            zorder=0,
        )
        axis.axvspan(
            row.q2p275,
            row.q97p725,
            color="#93c5fd",
            alpha=0.34,
            zorder=0,
        )
        axis.axvspan(
            row.q15p865,
            row.q84p135,
            color="#60a5fa",
            alpha=0.26,
            zorder=0,
        )
        density, bin_edges = np.histogram(
            values,
            bins=48,
            range=(plot_lo, plot_hi),
            weights=weights,
            density=True,
        )
        axis.stairs(
            density,
            bin_edges,
            fill=True,
            color="#2563eb",
            alpha=0.16,
            linewidth=0.0,
            zorder=1,
        )
        axis.stairs(
            density,
            bin_edges,
            fill=False,
            color="#1d4ed8",
            linewidth=1.45,
            zorder=2,
        )
        axis.axvline(
            row.truth,
            color="#dc2626",
            linestyle="--",
            linewidth=1.4,
            label="injected truth",
        )
        axis.axvline(
            row.median,
            color="#111827",
            linewidth=1.2,
            label="posterior median",
        )
        axis.set_xlim(plot_lo, plot_hi)
        axis.set_xlabel(_parameter_plot_label(row.parameter), labelpad=5)
        axis.set_axisbelow(True)
        axis.grid(alpha=0.15)
    if title:
        axes[0, 1].set_title(title)
    fig.tight_layout(h_pad=2.0)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend_above(fig, handles=handles, labels=labels, frameon=False,
                 fontsize=9.5, ncol=2)
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _weighted_credible_rank_2d(x, y, weights, x_range, y_range, bins=56):
    """Return a gridded highest-posterior-density probability rank."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(weights)
        & (weights >= 0.0)
    )
    histogram, x_edges, y_edges = np.histogram2d(
        x[valid],
        y[valid],
        bins=int(bins),
        range=(x_range, y_range),
        weights=weights[valid],
    )
    total = float(np.sum(histogram))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Joint posterior contains no finite probability mass.")
    # A fixed two-pass binomial kernel suppresses histogram pixelation in the
    # displayed HPD boundary. It is a plotting operation only: all parameter
    # summaries and closure gates continue to use the unsmoothed sample weights.
    kernel = np.asarray(
        [
            [1.0, 2.0, 1.0],
            [2.0, 4.0, 2.0],
            [1.0, 2.0, 1.0],
        ]
    ) / 16.0
    for _ in range(2):
        padded = np.pad(histogram, 1, mode="edge")
        histogram = sum(
            kernel[i, j]
            * padded[i : i + histogram.shape[0], j : j + histogram.shape[1]]
            for i in range(3)
            for j in range(3)
        )
    total = float(np.sum(histogram))
    flat = histogram.ravel()
    order = np.argsort(flat, kind="mergesort")[::-1]
    cumulative = np.cumsum(flat[order]) / total
    rank = np.ones_like(flat, dtype=float)
    rank[order] = cumulative
    rank[flat <= 0.0] = 1.0
    x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
    return x_centres, y_centres, rank.reshape(histogram.shape).T


def _joint_parameter_limits(row):
    """Use the weighted three-sigma range while retaining truth and median."""
    lower = min(float(row["q0p135"]), float(row["truth"]), float(row["median"]))
    upper = max(float(row["q99p865"]), float(row["truth"]), float(row["median"]))
    padding = 0.06 * max(upper - lower, np.finfo(float).eps)
    return lower - padding, upper + padding


@paper_plot
def _plot_joint_posteriors(
    samples,
    table,
    outfile,
    *,
    title=r"Noiseless Asimov $M_3$ joint posteriors",
):
    """Plot the two requested M3 joint-posterior correlation groups."""
    weights = _normalized_weights(samples)
    table_by_name = table.set_index("parameter")
    names = parameter_names(ASIMOV_MODEL)
    column_by_name = {
        name: name if name in samples else f"theta{index}"
        for index, name in enumerate(names)
    }
    pairs = (
        ("z0", "ln_h_ref", r"$z_0$ - $\ln h_{\rm ref}$"),
        ("A20", "beta", r"$A_{20}$ - $\beta$"),
        ("A20", "Rw", r"$A_{20}$ - $R_{\rm w}$"),
        ("beta", "Rw", r"$\beta$ - $R_{\rm w}$"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(8.0, 2.9))
    for axis, (x_name, y_name, panel_title) in zip(axes, pairs):
        x_row = table_by_name.loc[x_name]
        y_row = table_by_name.loc[y_name]
        x_range = _joint_parameter_limits(x_row)
        y_range = _joint_parameter_limits(y_row)
        x = samples[column_by_name[x_name]].to_numpy(dtype=float)
        y = samples[column_by_name[y_name]].to_numpy(dtype=float)
        x_centres, y_centres, rank = _weighted_credible_rank_2d(
            x,
            y,
            weights,
            x_range,
            y_range,
        )
        axis.contourf(
            x_centres,
            y_centres,
            rank,
            levels=(0.0, 0.68, 0.95),
            colors=("#60a5fa", "#dbeafe"),
            alpha=0.82,
            antialiased=True,
            zorder=1,
        )
        axis.contour(
            x_centres,
            y_centres,
            rank,
            levels=(0.68, 0.95),
            colors=("#2563eb", "#60a5fa"),
            linewidths=(1.15, 0.9),
            zorder=2,
        )
        axis.axvline(
            float(x_row["truth"]),
            color="#dc2626",
            linestyle="--",
            linewidth=1.25,
            zorder=3,
        )
        axis.axhline(
            float(y_row["truth"]),
            color="#dc2626",
            linestyle="--",
            linewidth=1.25,
            zorder=3,
        )
        axis.axvline(
            float(x_row["median"]),
            color="#111827",
            linewidth=1.0,
            zorder=3,
        )
        axis.axhline(
            float(y_row["median"]),
            color="#111827",
            linewidth=1.0,
            zorder=3,
        )
        axis.plot(
            float(x_row["truth"]),
            float(y_row["truth"]),
            marker="o",
            ms=3.5,
            color="#dc2626",
            zorder=4,
        )
        axis.plot(
            float(x_row["median"]),
            float(y_row["median"]),
            marker="o",
            ms=3.5,
            color="#111827",
            zorder=4,
        )
        axis.set_xlim(*x_range)
        axis.set_ylim(*y_range)
        axis.set_xlabel(_parameter_plot_label(x_name), labelpad=5)
        axis.set_ylabel(_parameter_plot_label(y_name), labelpad=5)
        if x_name == "z0":
            axis.xaxis.set_major_locator(MaxNLocator(nbins=3))
        if panel_title:
            axis.set_title(panel_title, fontsize=9)
        axis.set_axisbelow(True)
        axis.grid(alpha=0.14)
    fig.tight_layout(w_pad=1.15)
    legend = legend_above(
        fig,
        handles=[
            Line2D(
                [],
                [],
                color="#dc2626",
                linestyle="--",
                linewidth=1.25,
                label="injected truth",
            ),
            Line2D(
                [],
                [],
                color="#111827",
                linewidth=1.0,
                label="posterior median",
            ),
            Patch(
                facecolor="#60a5fa",
                edgecolor="#2563eb",
                alpha=0.82,
                label="68% credible",
            ),
            Patch(
                facecolor="#dbeafe",
                edgecolor="#60a5fa",
                alpha=0.82,
                label="95% credible",
            ),
        ],
        frameon=False,
        fontsize=9.5,
        ncol=4,
    )
    if title:
        fig.canvas.draw()
        top = legend.get_window_extent(fig.canvas.get_renderer()).y1
        title_y = fig.transFigure.inverted().transform((0.0, top))[1]
        fig.suptitle(
            title, fontsize=11, y=title_y + 6 / (72 * fig.get_figheight()),
            va="bottom",
        )
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)


def analyze_asimov_closure(cfg) -> dict:
    run_root = asimov_root(cfg)
    member_cfg = resolve_catalogue_source(load_config(asimov_config_path(cfg)))
    _require_matching_asimov_member(cfg, member_cfg)
    nested_dir = run_root / "nested"
    samples_path = nested_dir / f"nested_samples_{ASIMOV_MODEL}.csv"
    summary_path = nested_dir / f"nested_summary_{ASIMOV_MODEL}.json"
    detected_path = run_root / "detected_with_errors.parquet"
    for path in (samples_path, summary_path, detected_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    samples = pd.read_csv(samples_path)
    nested_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_nested = member_cfg.get("nested_sampling", {}) or {}
    expected_nlive = int(expected_nested.get("nlive", -1))
    expected_dlogz = float(expected_nested.get("dlogz", np.nan))
    table = _closure_table(samples)
    table_path = run_root / "asimov_M3_parameter_closure.csv"
    table.to_csv(table_path, index=False)
    parameter_figure = run_root / "asimov_M3_parameter_closure.pdf"
    _plot_parameter_closure(table, parameter_figure)
    marginal_figure = run_root / "asimov_M3_posterior_marginals.pdf"
    _plot_marginals(
        samples,
        table,
        marginal_figure,
    )
    joint_figure = run_root / "asimov_M3_joint_posteriors.pdf"
    _plot_joint_posteriors(
        samples,
        table,
        joint_figure,
    )

    detected = pd.read_parquet(
        detected_path,
        columns=[
            "R_true_kpc",
            "phi_true_rad",
            "Z_true_kpc",
            "R_observed_kpc",
            "phi_observed_rad",
            "Z_observed_kpc",
            "measurement_realisation",
        ],
    )
    phi_residual = np.angle(
        np.exp(
            1j
            * (
                detected.phi_observed_rad.to_numpy(dtype=float)
                - detected.phi_true_rad.to_numpy(dtype=float)
            )
        )
    )
    position_residual = np.column_stack(
        (
            detected.R_observed_kpc.to_numpy(dtype=float)
            - detected.R_true_kpc.to_numpy(dtype=float),
            phi_residual,
            detected.Z_observed_kpc.to_numpy(dtype=float)
            - detected.Z_true_kpc.to_numpy(dtype=float),
        )
    )
    deterministic = bool(
        detected.measurement_realisation.astype(str).str.startswith("deterministic_").all()
    )
    centres_within_numerical_tolerance, max_cartesian_separation = (
        _observed_centres_within_numerical_tolerance(detected)
    )
    recovery_cfg = copy.deepcopy(member_cfg)
    recovery_cfg.setdefault("paper", {})[
        "posterior_recovery_model"
    ] = ASIMOV_MODEL
    recovery_figure = run_root / "asimov_M3_warp_flare_recovery.pdf"
    recovery_table = plot_resolved_tomography_summary(
        detected,
        recovery_cfg,
        recovery_figure,
        model_name=recovery_cfg["spatial_model"]["fiducial_warp"],
        nested_dir=nested_dir,
    )
    support_path, selection_figure, selection_status = _selection_products(
        member_cfg, run_root
    )
    contracts = {
        "model_is_M3": nested_summary.get("model") == ASIMOV_MODEL,
        "selection_used": bool(nested_summary.get("selection_used_in_likelihood", False)),
        "scientific_nested_result": bool(nested_summary.get("scientific_valid", False)),
        "measurement_likelihood_covariance": (
            nested_summary.get("coordinate_covariance_semantics")
            == "measurement_likelihood"
        ),
        "production_coordinate_nodes": int(
            nested_summary.get("coordinate_integration_nodes", -1)
        )
        == 1024,
        "production_nlive": (
            int(nested_summary.get("nlive", -1)) == expected_nlive
        ),
        "production_dlogz": np.isclose(
            float(nested_summary.get("dlogz", np.nan)), expected_dlogz
        ),
        "deterministic_measurement_centres": deterministic,
        "observed_centres_equal_truth_within_numerical_tolerance": (
            centres_within_numerical_tolerance
        ),
    }
    status = {
        "version": ASIMOV_CLOSURE_VERSION,
        "production_contract_fingerprint": asimov_contract_fingerprint(cfg),
        "scientific_name": "Noiseless Asimov hierarchical closure test",
        "model": ASIMOV_MODEL,
        "expected_nested_sampler": {
            "nlive": expected_nlive,
            "dlogz": expected_dlogz,
        },
        "posterior_curve_quantile_method": POSTERIOR_CURVE_QUANTILE_METHOD,
        "recovery_plot_version": CONTROLLED_RECOVERY_PLOT_VERSION,
        "recovery_residual_definition": RECOVERY_RESIDUAL_DEFINITION,
        "joint_posterior_region_method": (
            "weighted_2d_histogram_hpd_fixed_binomial_kernel_v1"
        ),
        "products": {
            "parameter_closure_table": table_path.name,
            "parameter_closure_figure": parameter_figure.name,
            "posterior_marginals_figure": marginal_figure.name,
            "joint_posteriors_figure": joint_figure.name,
            "warp_flare_recovery_table": recovery_figure.with_suffix(".csv").name,
            "warp_flare_recovery_figure": recovery_figure.name,
            "selection_convergence_table": "asimov_selection_convergence.csv",
            "selection_convergence_status": "asimov_selection_convergence.json",
            "selection_convergence_figure": selection_figure.name,
            "selection_support_table": support_path.name,
        },
        "contracts": {key: bool(value) for key, value in contracts.items()},
        "all_contracts_pass": bool(all(contracts.values())),
        "parameter_count": int(len(table)),
        "recovery_radius_points": int(len(recovery_table)),
        "selection_support_points": int(len(pd.read_csv(support_path))),
        "selection_publication_gates_pass": bool(
            selection_status.get("publication_selection_gates_pass", False)
        ),
        "all_parameters_covered68": bool(table.covered68.all()),
        "all_parameters_covered95": bool(table.covered95.all()),
        "all_parameters_truth_in_1sigma": bool(table.truth_in_1sigma.all()),
        "all_parameters_truth_in_2sigma": bool(table.truth_in_2sigma.all()),
        "all_parameters_truth_in_3sigma": bool(table.truth_in_3sigma.all()),
        "max_absolute_median_shift_sigma": float(
            table.absolute_median_shift_sigma.max()
        ),
        "observed_truth_cartesian_tolerance_kpc": ASIMOV_CENTRE_TOLERANCE_KPC,
        "max_observed_truth_cartesian_separation_kpc": max_cartesian_separation,
        # Retain the previous mixed cylindrical-component diagnostic for
        # comparison only. It is not a physical distance and no longer gates
        # closure because phi is singular near the Galactic centre.
        "max_absolute_observed_truth_coordinate_residual": float(
            np.max(np.abs(position_residual))
        ),
    }
    status.update(
        _closure_gate_fields(
            status["all_contracts_pass"],
            status["all_parameters_truth_in_2sigma"],
            status["all_parameters_truth_in_3sigma"],
        )
    )
    asimov_status_path(cfg).write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status


def require_asimov_closure_pass(cfg) -> dict:
    path = asimov_status_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run and inspect the Noiseless Asimov hierarchical "
            "closure test before formal publication inference."
        )
    status = json.loads(path.read_text(encoding="utf-8"))
    current_fingerprint = asimov_contract_fingerprint(cfg)
    # v0.29.0 included explicitly written default values in its hash. Accept
    # that exact legacy representation too, not arbitrary historical hashes.
    equivalent_fingerprints = {
        current_fingerprint,
        _contract_payload_fingerprint(
            _asimov_contract_payload(cfg, canonical_defaults=False)
        ),
    }
    failed_checks = []
    if status.get("version") != ASIMOV_CLOSURE_VERSION:
        failed_checks.append(
            f"version={status.get('version')!r}, expected={ASIMOV_CLOSURE_VERSION!r}"
        )
    if status.get("production_contract_fingerprint") not in equivalent_fingerprints:
        failed_checks.append(
            "production_contract_fingerprint="
            f"{status.get('production_contract_fingerprint')!r}, "
            f"expected={current_fingerprint!r}"
        )
    if not bool(status.get("all_closure_gates_pass", False)):
        failed_checks.append("all_closure_gates_pass is not true")
    if failed_checks:
        raise RuntimeError(
            "The Noiseless Asimov hierarchical closure gate is not current: "
            f"{'; '.join(failed_checks)}. Inspect {path}. If the completed "
            "scientific products are unchanged, rerun only the Asimov analysis "
            "job to refresh the receipt."
        )
    return status


def main():
    parser = argparse.ArgumentParser(
        description="Prepare, analyze, or validate the one-time Asimov closure run."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--action",
        choices=("prepare", "config", "analyze", "require-pass"),
        required=True,
    )
    args = parser.parse_args()
    cfg = resolve_catalogue_source(load_config(args.config))
    if args.action == "prepare":
        print(prepare_asimov_config(args.config, cfg))
    elif args.action == "config":
        path = asimov_config_path(cfg)
        if not path.is_file():
            raise FileNotFoundError(path)
        print(path)
    elif args.action == "analyze":
        print(json.dumps(analyze_asimov_closure(cfg), indent=2))
    else:
        print(json.dumps(require_asimov_closure_pass(cfg), indent=2))


if __name__ == "__main__":
    main()
