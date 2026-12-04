from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .analysis_domain import radial_analysis_domain
from .coordinates import cyl_to_cart, galactocentric_to_heliocentric, sun_position_from_config
from .figure_style import legend_above, legend_inside, panel_label, paper_plot
from .likelihood import (
    OUTER_WARP_REFERENCE_RADIUS_KPC,
    STRICT_2X2_MODELS,
    native_twisted_components,
    parameter_names,
)
from .model_registry import CONTROLLED_HYPOTHESIS_MODELS, inference_case
from .observed_sources import overlay_observed_rz
from .quality import information_quality_config, information_quality_mask
from .utils import save_figure_pdf
from .warp_models import FLARE_REGISTRY, WARP_REGISTRY, uppal2024_flare_polynomial, uppal2024_flare_shape

__PLOTS_PATCH_VERSION__ = "controlled-H0-H3-native8-curves-full-quality-integer-labels-v34"
CONTROLLED_RECOVERY_PLOT_VERSION = "controlled-warp-flare-signed-residuals-v2"
RECOVERY_RESIDUAL_HSPACE = 0.04
RECOVERY_RESIDUAL_DEFINITION = "posterior_minus_injected_truth_kpc"
POSTERIOR_CURVE_QUANTILE_METHOD = (
    "direct_all_nested_samples_logwt_midpoint_cdf_v1"
)
POSTERIOR_CURVE_QUANTILES = np.asarray([0.025, 0.16, 0.5, 0.84, 0.975])
POSTERIOR_CREDIBLE_95_COLOUR = "#dbeafe"
POSTERIOR_CREDIBLE_68_COLOUR = "#60a5fa"
POSTERIOR_MEDIAN_COLOUR = "#1d4ed8"
INJECTED_TRUTH_COLOUR = "#dc2626"
LIMITED_SUPPORT_COLOUR = "#d1d5db"
DEFAULT_ANALYSIS_R_EDGES_KPC = np.asarray(
    [7.4, 8.9, 10.4, 11.9, 13.4, 14.9, 16.0],
    dtype=float,
)
DEFAULT_NETWORK_GAIN_R_EDGES_KPC = np.asarray(
    [0.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 16.0],
    dtype=float,
)


# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------


def _chirp_mass_column(df):
    for c in ("chirp_mass_msun", "chirp_mass", "Mc", "Mchirp"):
        if c in df:
            return c
    return None


def _analysis_rmax(cfg):
    domain = radial_analysis_domain(cfg or {})
    return (
        float(domain["R_max_kpc"])
        if domain["enabled"]
        else float((cfg or {}).get("spatial_model", {}).get("R_max_kpc", 20.0))
    )


def _safe_sample(df, n=5000, seed=1):
    if df is None or len(df) == 0:
        return df
    return df.sample(min(len(df), n), random_state=seed) if len(df) > n else df


def _panel_label(ax, label, x=-0.14, y=1.04):
    return panel_label(ax, label, x=x, y=y)


def _warp_amplitude(model_name, R):
    R = np.asarray(R, dtype=float)
    phi = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    func = WARP_REGISTRY[model_name]
    out = np.empty_like(R)
    for i, r in enumerate(R):
        z = func(np.full_like(phi, r), phi)
        out[i] = 0.5 * (np.nanmax(z) - np.nanmin(z))
    return out


def observed_coordinate_view(df):
    """Return a fitting view centred on one Fisher measurement realization."""
    out = df.copy()
    mapping = {
        "R_kpc": "R_observed_kpc",
        "phi_rad": "phi_observed_rad",
        "Z_kpc": "Z_observed_kpc",
    }
    missing = [source for source in mapping.values() if source not in out]
    if missing:
        raise KeyError(f"Observed-coordinate view is missing columns: {missing}")
    for target, source in mapping.items():
        out[target] = out[source].to_numpy(dtype=float)
    # Coordinates have already been perturbed in this realization. Adding the
    # Fisher sigma to cell weights here and then repeating Fisher draws would
    # count measurement uncertainty twice.
    out["sigma_Z_kpc"] = 0.0
    return out


def _publication_support_boundary(cfg):
    """Fixed claim boundary; bins beyond it are extrapolation, not recovery."""
    return float((cfg.get("paper", {}) or {}).get("recovery", {}).get("support_boundary_kpc", 14.9))


def _posterior_weighted_samples(nested_dir, model):
    """Load every finite nested sample and its normalized posterior weight."""
    nested_dir = Path(nested_dir)
    path = nested_dir / f"nested_samples_{model}.csv"
    if not path.exists():
        return None, None, None
    tab = pd.read_csv(path)
    theta_cols = [f"theta{i}" for i in range(len(parameter_names(model)))]
    if not set(theta_cols + ["logwt"]).issubset(tab.columns):
        return None, None, None
    samples = tab[theta_cols].to_numpy(dtype=float)
    logw = tab.logwt.to_numpy(dtype=float)
    valid = np.isfinite(logw) & np.all(np.isfinite(samples), axis=1)
    if not np.any(valid):
        raise ValueError(f"Nested samples {path} contain no finite weighted rows.")
    samples = samples[valid]
    logw = logw[valid]
    weights = np.exp(logw - np.max(logw))
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise FloatingPointError(f"Nested posterior weights cannot be normalized: {path}")
    weights /= total
    summary_path = nested_dir / f"nested_summary_{model}.json"
    meta = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    meta = dict(meta)
    meta.update(
        {
            "posterior_curve_quantile_method": POSTERIOR_CURVE_QUANTILE_METHOD,
            "posterior_curve_samples_used": int(len(samples)),
            "posterior_curve_weighted_effective_sample_size": float(
                1.0 / np.sum(weights**2)
            ),
        }
    )
    return samples, weights, meta


def _weighted_quantile_matrix(values, weights, quantiles=POSTERIOR_CURVE_QUANTILES):
    """Return deterministic weighted quantiles for each column of a matrix."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or weights.ndim != 1 or len(values) != len(weights):
        raise ValueError("Weighted curve quantiles require values[N,M] and weights[N].")
    if np.any((quantiles < 0.0) | (quantiles > 1.0)):
        raise ValueError("Weighted curve quantiles must lie in [0, 1].")

    out = np.full((len(quantiles), values.shape[1]), np.nan, dtype=float)
    finite_weight = np.isfinite(weights) & (weights >= 0.0)
    for column in range(values.shape[1]):
        valid = finite_weight & np.isfinite(values[:, column])
        column_weights = weights[valid]
        if not len(column_weights) or np.sum(column_weights) <= 0.0:
            continue
        column_values = values[valid, column]
        order = np.argsort(column_values, kind="mergesort")
        column_values = column_values[order]
        column_weights = column_weights[order]
        cdf = (
            np.cumsum(column_weights) - 0.5 * column_weights
        ) / np.sum(column_weights)
        out[:, column] = np.interp(
            quantiles,
            cdf,
            column_values,
            left=column_values[0],
            right=column_values[-1],
        )
    return out


def _controlled_warp_amplitude(draws, R):
    A20, beta, Rw = draws[:, 2:5].T
    radial_fraction = np.maximum(R[None, :] - Rw[:, None], 0.0) / np.maximum(
        OUTER_WARP_REFERENCE_RADIUS_KPC - Rw[:, None], 1.0e-12,
    )
    return A20[:, None] * radial_fraction ** beta[:, None]


def _posterior_curves(nested_dir, model, R):
    draws, weights, meta = _posterior_weighted_samples(nested_dir, model)
    if draws is None:
        return None
    R = np.asarray(R, dtype=float)

    # Vectorized branches for the four controlled hypotheses and native model.
    if model == "flat":
        A = np.zeros((len(draws), len(R)), dtype=float)
        H = np.broadcast_to(np.exp(draws[:, 1])[:, None], A.shape)
    elif model == "matched_flare_only":
        A = np.zeros((len(draws), len(R)), dtype=float)
        H = np.exp(draws[:, 1])[:, None] * uppal2024_flare_shape(R)[None, :]
    elif model in {"matched_warp_only", "matched_static_warp_flare"}:
        ln_sh = draws[:, 1]
        A = _controlled_warp_amplitude(draws, R)
        if model == "matched_warp_only":
            H = np.broadcast_to(np.exp(ln_sh)[:, None], A.shape)
        else:
            H = np.exp(ln_sh)[:, None] * uppal2024_flare_shape(R)[None, :]
    elif model == "native_twisted_warp_flare":
        A, H, phase = [], [], []
        for th in draws:
            amplitude, warp_phase, h = native_twisted_components(th, R)
            A.append(amplitude)
            phase.append(warp_phase)
            H.append(h)
        A, H, phase = map(np.asarray, (A, H, phase))
    else:
        raise ValueError(f"Unsupported paper posterior model: {model!r}")
    result = {
        "A": _weighted_quantile_matrix(A, weights),
        "h": _weighted_quantile_matrix(H, weights),
        "meta": meta,
    }
    if model == "native_twisted_warp_flare":
        result["phase"] = _weighted_quantile_matrix(
            np.unwrap(phase, axis=1), weights
        )
    return result


# -----------------------------------------------------------------------------
# Main Figure 1
# -----------------------------------------------------------------------------


def _project_warp_extrema_tracks(ax, cfg, model_name):
    sun_position = sun_position_from_config(cfg)
    R = np.linspace(7.4, _analysis_rmax(cfg), 240)
    for phideg, ls in ((90.0, "-"), (270.0, "--")):
        phi = np.full_like(R, np.deg2rad(phideg))
        Z = WARP_REGISTRY[model_name](R, phi)
        X, Y, _ = cyl_to_cart(R, phi, Z)
        _, l, b = galactocentric_to_heliocentric(X, Y, Z, sun_position)
        ldeg = np.degrees(l) % 360.0
        order = np.argsort(ldeg)
        ax.plot(ldeg[order], np.degrees(b)[order], ls=ls, lw=1.3, label=f"injected warp, $\\phi={int(phideg)}^\\circ$")


@paper_plot
def plot_detection_recovery_overview(parent_warp, det, cfg, outfile, nested_dir=None):
    """Main Figure 1: injected geometry, network sample and posterior recovery."""
    _require_controlled_recovery(cfg)
    nested_dir = Path(nested_dir or Path(outfile).parents[2] / "nested")
    model = cfg.get("spatial_model", {}).get("fiducial_warp", "uppal2024_old_rc")
    posterior_model = cfg.get("paper", {}).get("posterior_recovery_model", "matched_static_warp_flare")
    flare_name = cfg.get("spatial_model", {}).get("fiducial_flare", "uppal2024_polynomial")
    flare_func = FLARE_REGISTRY.get(flare_name, uppal2024_flare_polynomial)
    rmax = _analysis_rmax(cfg)
    R = np.linspace(7.0, rmax, 240)
    curves = _posterior_curves(nested_dir, posterior_model, R)
    constant_curves = _posterior_curves(nested_dir, "flat", R)
    analysis_det = det.loc[information_quality_mask(det, cfg, require_columns=True)].copy()
    support = _publication_support_boundary(cfg)
    pw = _safe_sample(parent_warp, 9000, 12)
    ds = _safe_sample(analysis_det, 7000, 13)

    fig = plt.figure(figsize=(7.2, 7.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.04, wspace=0.06, hspace=0.08)
    grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.35))
    axs = np.empty((2, 2), dtype=object)
    residual_axes = []
    for column in range(2):
        axs[0, column] = fig.add_subplot(grid[0, column])
        recovery_grid = grid[1, column].subgridspec(
            2, 1, height_ratios=(3.2, 1.1), hspace=RECOVERY_RESIDUAL_HSPACE
        )
        axs[1, column] = fig.add_subplot(recovery_grid[0])
        residual_axes.append(
            fig.add_subplot(recovery_grid[1], sharex=axs[1, column])
        )

    # (a) Physical signal: warp mid-planes and flare envelopes.
    ax = axs[0, 0]
    if pw is not None and len(pw):
        show = pw[(pw.R_kpc >= 6.0) & (np.abs(pw.Z_kpc) <= 6.0)]
        ax.scatter(show.R_kpc, show.Z_kpc, s=2, color="0.45", alpha=0.13, rasterized=True)
    Rg = np.linspace(6.0, rmax, 320)
    hg = flare_func(Rg)
    colours = ("tab:blue", "tab:orange")
    for i, (phideg, ls, colour) in enumerate(zip((90.0, 270.0), ("-", "--"), colours)):
        zw = WARP_REGISTRY[model](Rg, np.full_like(Rg, np.deg2rad(phideg)))
        ax.fill_between(Rg, zw - hg, zw + hg, color=colour, alpha=0.10, label=r"$Z_{\rm w}\pm h_z$" if i == 0 else None)
        ax.plot(Rg, zw, ls=ls, color=colour, lw=1.5, label=rf"$Z_{{\rm w}}$, $\phi={phideg:.0f}^\circ$")
    ax.set_xlim(6.0, rmax)
    ax.set_ylim(-6.0, 6.0)
    ax.set_title("injected warp and flare", fontsize=9)
    ax.set_xlabel("R [kpc]")
    ax.set_ylabel("Z [kpc]")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=6.2, frameon=False, loc="upper left")
    _panel_label(ax, "a")

    # (b) What the detector network resolves, with radius encoded explicitly.
    ax = axs[0, 1]
    if ds is not None and len(ds):
        lcol = "l_observed_deg" if "l_observed_deg" in ds else "l_deg"
        bcol = "b_observed_deg" if "b_observed_deg" in ds else "b_deg"
        rcol = "R_observed_kpc" if "R_observed_kpc" in ds else "R_kpc"
        sc = ax.scatter(
            ds[lcol].to_numpy(float) % 360.0,
            ds[bcol].to_numpy(float),
            c=ds[rcol].to_numpy(float),
            s=4,
            alpha=0.36,
            cmap="viridis",
            vmin=0.0,
            vmax=rmax,
            rasterized=True,
        )
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("R [kpc]")
        n_outer = int(np.sum(analysis_det[rcol].to_numpy(float) >= 10.0))
        sigma_pos = analysis_det.get("sigma_pos3d_kpc", pd.Series(np.full(len(analysis_det), np.nan))).to_numpy(dtype=float)
        ax.text(
            0.03,
            0.04,
            f"quality-selected N={len(analysis_det):,}; R≥10 kpc: {n_outer:,}\n"
            + (f"median $\\sigma_{{3D}}$={np.nanmedian(sigma_pos):.2f} kpc" if np.any(np.isfinite(sigma_pos)) else ""),
            transform=ax.transAxes,
            fontsize=5.5,
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )
    _project_warp_extrema_tracks(ax, cfg, model)
    ax.set_title("Network-Fisher information-selected sample", fontsize=9, pad=12)
    ax.set_xlabel(r"$l$ [deg]")
    ax.set_ylabel(r"$b$ [deg]")
    ax.set_xlim(0.0, 360.0)
    ax.set_ylim(-45.0, 45.0)
    ax.set_xticks(np.arange(0, 361, 90))
    ax.grid(alpha=0.18)
    ax.legend(fontsize=5.8, frameon=False, loc="upper right")
    _panel_label(ax, "b", x=-0.12, y=1.13)

    # (c) Direct reconstruction of the free first-harmonic coefficients.
    ax = axs[1, 0]
    injA = _warp_amplitude(model, R)
    injected_a1 = 0.5 * (
        WARP_REGISTRY[model](R, np.zeros_like(R))
        - WARP_REGISTRY[model](R, np.full_like(R, np.pi))
    )
    injected_b1 = 0.5 * (
        WARP_REGISTRY[model](R, np.full_like(R, 0.5 * np.pi))
        - WARP_REGISTRY[model](R, np.full_like(R, 1.5 * np.pi))
    )
    if np.isfinite(support) and support < R.max():
        ax.axvspan(
            max(support, R.min()),
            R.max(),
            facecolor=LIMITED_SUPPORT_COLOUR,
            edgecolor="#9ca3af",
            alpha=0.24,
            hatch="//",
            linewidth=0.0,
            label="limited support",
            zorder=0,
        )
    ax.plot(
        R,
        injA,
        "--",
        color=INJECTED_TRUTH_COLOUR,
        lw=1.4,
        label="injected truth",
        zorder=4,
    )
    if curves is not None:
        q = curves["A"]
        ax.fill_between(
            R,
            q[0],
            q[4],
            color=POSTERIOR_CREDIBLE_95_COLOUR,
            alpha=0.82,
            label=r"95% credible ($2\sigma$)",
            zorder=1,
        )
        ax.fill_between(
            R,
            q[1],
            q[3],
            color=POSTERIOR_CREDIBLE_68_COLOUR,
            alpha=0.52,
            label=r"68% credible ($1\sigma$)",
            zorder=2,
        )
        ax.plot(
            R,
            q[2],
            color=POSTERIOR_MEDIAN_COLOUR,
            lw=1.6,
            label="selection-corrected median",
            zorder=3,
        )
    else:
        ax.text(0.04, 0.80, f"Run nested model\n{posterior_model}", transform=ax.transAxes, fontsize=7)
    ax.set_title("controlled warp-amplitude reconstruction", fontsize=8.3, pad=11)
    ax.set_xlabel("R [kpc]")
    ax.set_ylabel(r"$A(R)\;[\mathrm{kpc}]$")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", ncol=2)
    _panel_label(ax, "c", x=-0.14, y=1.12)

    # (d) Network posterior recovery of the flare scale height.
    ax = axs[1, 1]
    injh = flare_func(R)
    h_const = float(flare_func(np.asarray([8.178]))[0])
    if constant_curves is not None:
        qc = constant_curves["h"]
        ax.fill_between(R, qc[0], qc[4], color="0.55", alpha=0.10, label="constant-height disk (95%)")
        ax.fill_between(R, qc[1], qc[3], color="0.55", alpha=0.20, label="constant-height disk (68%)")
        ax.plot(R, qc[2], color="0.40", ls=":", lw=1.1)
    else:
        ax.axhline(h_const, color="0.45", ls=":", lw=1.1, label="constant-height disk")
    if np.isfinite(support) and support < R.max():
        ax.axvspan(
            max(support, R.min()),
            R.max(),
            facecolor=LIMITED_SUPPORT_COLOUR,
            edgecolor="#9ca3af",
            alpha=0.24,
            hatch="//",
            linewidth=0.0,
            label="limited support",
            zorder=0,
        )
    ax.plot(
        R,
        injh,
        "--",
        color=INJECTED_TRUTH_COLOUR,
        lw=1.4,
        label="injected truth",
        zorder=4,
    )
    if curves is not None:
        q = curves["h"]
        ax.fill_between(
            R,
            q[0],
            q[4],
            color=POSTERIOR_CREDIBLE_95_COLOUR,
            alpha=0.82,
            label=r"95% credible ($2\sigma$)",
            zorder=1,
        )
        ax.fill_between(
            R,
            q[1],
            q[3],
            color=POSTERIOR_CREDIBLE_68_COLOUR,
            alpha=0.52,
            label=r"68% credible ($1\sigma$)",
            zorder=2,
        )
        ax.plot(
            R,
            q[2],
            color=POSTERIOR_MEDIAN_COLOUR,
            lw=1.6,
            label="selection-corrected median",
            zorder=3,
        )
    ax.set_title("controlled flare-profile reconstruction", fontsize=8.7, pad=11)
    ax.set_xlabel(r"$R\;[\mathrm{kpc}]$")
    ax.set_ylabel(r"$h_z(R)\;[\mathrm{kpc}]$")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=5.1, frameon=False, loc="upper left", ncol=2)
    _panel_label(ax, "d", x=-0.14, y=1.12)

    for name, truth, ax, residual_ax, label in (
        ("A", injA, axs[1, 0], residual_axes[0], r"$\Delta A$ [kpc]"),
        ("h", injh, axs[1, 1], residual_axes[1], r"$\Delta h_z$ [kpc]"),
    ):
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlim(R.min(), R.max())
        _plot_recovery_residual(
            residual_ax,
            R,
            truth,
            None if curves is None else curves[name],
            support,
            label,
        )
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)

    data = pd.DataFrame(
        {
            "R_kpc": R,
            "A_injected_kpc": injA,
            "a1_injected_kpc": injected_a1,
            "b1_injected_kpc": injected_b1,
            "h_injected_kpc": injh,
        }
    )
    if curves is not None:
        curve_names = ["A", "h"]
        for name in curve_names:
            arr = curves[name]
            for lab, row in zip(("q2p5", "q16", "median", "q84", "q97p5"), arr):
                data[f"{name}_{lab}_kpc"] = row
        data["coordinate_marginalization_method"] = curves.get("meta", {}).get(
            "coordinate_marginalization_method", "unknown"
        )
    data["direct_recovery_support_Rmax_kpc"] = support
    data["outside_support_interpretation"] = np.where(
        data.R_kpc >= support,
        "limited support / model-dependent extrapolation",
        "data-supported reconstruction",
    )
    data = _append_recovery_residuals(data)
    data.to_csv(Path(outfile).with_suffix(".csv"), index=False)
    return data


# -----------------------------------------------------------------------------
# Standalone recovery diagnostic retained for the Supplement
# -----------------------------------------------------------------------------


def _require_controlled_recovery(cfg):
    model = cfg.get("paper", {}).get(
        "posterior_recovery_model", "matched_static_warp_flare"
    )
    if inference_case(cfg) != "controlled" or model not in CONTROLLED_HYPOTHESIS_MODELS:
        raise ValueError(
            "Injected-truth residuals are only defined for controlled recovery; "
            "use the native effective-morphology plots for a native catalogue."
        )


def _append_recovery_residuals(table):
    """Translate pointwise posterior quantiles by a fixed injected truth.

    These are signed differences in kpc, not fractional or sigma-normalized
    errors. The absolute median difference is a separate descriptive column,
    not the posterior median of an absolute-valued random variable.
    """
    table = table.copy()
    labels = ("q2p5", "q16", "median", "q84", "q97p5")
    for name in ("A", "h"):
        truth = table[f"{name}_injected_kpc"].to_numpy(dtype=float)
        columns = [f"{name}_{label}_kpc" for label in labels]
        present = [column in table for column in columns]
        if any(present) and not all(present):
            raise ValueError(f"Incomplete {name} posterior curve quantiles.")
        if not all(present):
            continue
        quantiles = table[columns].to_numpy(dtype=float)
        if not np.all(np.isfinite(quantiles)) or np.any(np.diff(quantiles, axis=1) < 0.0):
            raise ValueError(f"{name} posterior quantiles must be finite and ordered.")
        for label, column in zip(labels, columns):
            table[f"{name}_residual_{label}_kpc"] = (
                table[column].to_numpy(dtype=float) - truth
            )
        table[f"{name}_abs_median_residual_kpc"] = np.abs(
            table[f"{name}_residual_median_kpc"].to_numpy(dtype=float)
        )
    table["recovery_residual_definition"] = RECOVERY_RESIDUAL_DEFINITION
    table["recovery_plot_version"] = CONTROLLED_RECOVERY_PLOT_VERSION
    return table


def _shade_recovery_support(ax, radii, support):
    if np.isfinite(support) and support < np.max(radii):
        ax.axvspan(
            max(support, np.min(radii)),
            np.max(radii),
            facecolor=LIMITED_SUPPORT_COLOUR,
            edgecolor="#9ca3af",
            alpha=0.24,
            hatch="//",
            linewidth=0.0,
            zorder=0,
        )


def _plot_recovery_residual(ax, radii, truth, quantiles, support, ylabel):
    """A subordinate panel with the same posterior bands, shifted by truth."""
    _shade_recovery_support(ax, radii, support)
    ax.axhline(
        0.0,
        color=INJECTED_TRUTH_COLOUR,
        linestyle="--",
        linewidth=1.0,
        zorder=4,
    )
    if quantiles is not None:
        residuals = np.asarray(quantiles, dtype=float) - np.asarray(truth)[None, :]
        ax.fill_between(
            radii, residuals[0], residuals[4],
            color=POSTERIOR_CREDIBLE_95_COLOUR, alpha=0.82, zorder=1,
        )
        ax.fill_between(
            radii, residuals[1], residuals[3],
            color=POSTERIOR_CREDIBLE_68_COLOUR, alpha=0.52, zorder=2,
        )
        ax.plot(
            radii, residuals[2], color=POSTERIOR_MEDIAN_COLOUR,
            linewidth=1.4, zorder=3,
        )
    else:
        ax.text(
            0.03, 0.78, "posterior unavailable", transform=ax.transAxes,
            fontsize=6, va="top",
        )
    ax.set_xlabel(r"$R$ [kpc]")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.18)
    # Use the same active tick-label style as the profile above, including the
    # manuscript's rc_context. Residuals must not force a smaller fixed size.
    for axis in (ax.xaxis, ax.yaxis):
        axis.get_offset_text().set_fontsize(
            axis.get_major_ticks()[0].label1.get_fontsize()
        )
    ax.margins(x=0.0)


def plot_controlled_recovery_curves(table, outfile, *, legend_fontsize=5.7,
                                    legend_ncol=2, shared_legend=False, inset_legend=False,
                                    amplitude_ylim_max=None):
    """Plot saved controlled curves with signed kpc residuals below each profile.

    Accepting the existing curve table also permits a plot-only redraw without
    reading Fisher catalogues, selection pools or nested checkpoints. Native
    descriptive/effective-reference tables deliberately have no injected-truth
    columns and cannot be used as injection-closure data here.

    The public Main Figure 2 uses one larger, single-column inset legend in its
    left profile panel; the same style key applies to both profiles.
    The optional amplitude limit changes only the display, including any
    clipping of an outer credible band; callers must describe that in captions.
    Defaults retain the legacy presentation for independent diagnostic calls.
    """
    required = ("R_kpc", "A_injected_kpc", "h_injected_kpc")
    missing = [column for column in required if column not in table]
    if missing:
        raise ValueError(f"Controlled recovery requires injected truth columns: {missing}")
    data = _append_recovery_residuals(table)
    R = data.R_kpc.to_numpy(dtype=float)
    if (
        len(R) < 2
        or not np.all(np.isfinite(data[list(required)].to_numpy(dtype=float)))
        or not np.all(np.diff(R) > 0.0)
    ):
        raise ValueError("Recovery curves require finite truths and increasing radii.")
    support_column = next(
        (name for name in ("common_support_Rmax_kpc", "direct_recovery_support_Rmax_kpc")
         if name in data),
        None,
    )
    support = float(data[support_column].iloc[0]) if support_column else np.nan

    legend_handles = [
        Line2D(
            [],
            [],
            color=INJECTED_TRUTH_COLOUR,
            linestyle="--",
            linewidth=1.5,
            label="injected truth",
        ),
        Line2D(
            [],
            [],
            color=POSTERIOR_MEDIAN_COLOUR,
            linewidth=1.7,
            label="selection-corrected median",
        ),
        Patch(
            facecolor=POSTERIOR_CREDIBLE_68_COLOUR,
            edgecolor="none",
            alpha=0.52,
            label="68% credible",
        ),
        Patch(
            facecolor=POSTERIOR_CREDIBLE_95_COLOUR,
            edgecolor="none",
            alpha=0.82,
            label="95% credible",
        ),
        Patch(
            facecolor=LIMITED_SUPPORT_COLOUR,
            edgecolor="#9ca3af",
            hatch="//",
            alpha=0.24,
            label="limited support",
        ),
    ]

    fig, axs = plt.subplots(
        2, 2, figsize=(7.2, 4.8 if inset_legend else 4.4), sharex="col",
        layout="constrained",
        gridspec_kw={"height_ratios": (3.2, 1.1), "hspace": RECOVERY_RESIDUAL_HSPACE},
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.02, wspace=0.06)
    for column, (name, ylabel, residual_label) in enumerate((
        ("A", r"$A(R)$ [kpc]", r"$\Delta A$ [kpc]"),
        ("h", r"$h_z(R)$ [kpc]", r"$\Delta h_z$ [kpc]"),
    )):
        ax = axs[0, column]
        truth = data[f"{name}_injected_kpc"].to_numpy(dtype=float)
        qcols = [f"{name}_{label}_kpc" for label in ("q2p5", "q16", "median", "q84", "q97p5")]
        q = data[qcols].to_numpy(dtype=float).T if all(c in data for c in qcols) else None
        _shade_recovery_support(ax, R, support)
        ax.plot(R, truth, "--", color=INJECTED_TRUTH_COLOUR, lw=1.5, zorder=4)
        if q is not None:
            ax.fill_between(R, q[0], q[4], color=POSTERIOR_CREDIBLE_95_COLOUR, alpha=0.82, zorder=1)
            ax.fill_between(R, q[1], q[3], color=POSTERIOR_CREDIBLE_68_COLOUR, alpha=0.52, zorder=2)
            ax.plot(R, q[2], color=POSTERIOR_MEDIAN_COLOUR, lw=1.7, zorder=3)
        else:
            ax.text(0.04, 0.68, "posterior unavailable", transform=ax.transAxes, fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_xlim(R.min(), R.max())
        ax.grid(alpha=0.18)
        if inset_legend:
            ax.margins(y=0.03)
        ax.tick_params(axis="x", labelbottom=False)
        if inset_legend and column == 0:
            envelope = truth if q is None else np.maximum(truth, q[4])
            inset_series = [(R, envelope)]
        elif not shared_legend and not inset_legend:
            ax.legend(handles=legend_handles, fontsize=legend_fontsize, frameon=False,
                      loc="upper left", ncol=legend_ncol)
        _panel_label(ax, "a" if column == 0 else "b")
        _plot_recovery_residual(axs[1, column], R, truth, q, support, residual_label)

    if inset_legend:
        legend_inside(axs[0, 0], series=inset_series, handles=legend_handles,
                      fontsize=legend_fontsize)
    elif shared_legend:
        legend_above(fig, handles=legend_handles, fontsize=legend_fontsize,
                     frameon=False, ncol=legend_ncol, labelspacing=0.35,
                     handlelength=2.1)
    if amplitude_ylim_max is not None:
        lower = axs[0, 0].get_ylim()[0]
        if not np.isfinite(amplitude_ylim_max) or amplitude_ylim_max <= lower:
            raise ValueError("Amplitude display limit must be finite and above the lower limit.")
        axs[0, 0].set_ylim(lower, float(amplitude_ylim_max))
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(Path(outfile).with_suffix(".csv"), index=False)
    return data


@paper_plot
def plot_resolved_tomography_summary(det, cfg, outfile, model_name="uppal2024_old_rc", observed=None, nested_dir=None):
    """Controlled warp/flare profiles with a signed residual strip below each."""
    _require_controlled_recovery(cfg)
    nested_dir = Path(nested_dir or Path(outfile).parents[2] / "nested")
    posterior_model = cfg.get("paper", {}).get("posterior_recovery_model", "matched_static_warp_flare")
    R = np.linspace(7.0, _analysis_rmax(cfg), 220)
    curves = _posterior_curves(nested_dir, posterior_model, R)
    flare_name = cfg.get("spatial_model", {}).get("fiducial_flare", "uppal2024_polynomial")
    flare_func = FLARE_REGISTRY.get(flare_name, uppal2024_flare_polynomial)
    data = pd.DataFrame({
        "R_kpc": R,
        "A_injected_kpc": _warp_amplitude(model_name, R),
        "h_injected_kpc": flare_func(R),
    })
    if curves is not None:
        for name, arr in (("A", curves["A"]), ("h", curves["h"])):
            for lab, row in zip(("q2p5", "q16", "median", "q84", "q97p5"), arr):
                data[f"{name}_{lab}_kpc"] = row
        data["posterior_curve_quantile_method"] = curves["meta"]["posterior_curve_quantile_method"]
    data["common_support_Rmax_kpc"] = _publication_support_boundary(cfg)
    return plot_controlled_recovery_curves(data, outfile)


@paper_plot
def _redraw_controlled_recovery_main():
    """Plot-only entry point: never invokes inference or scientific gates."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Redraw a saved controlled warp/flare curve CSV with kpc residual panels."
    )
    parser.add_argument("--recovery-table", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output PDF path")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must have the .pdf suffix")
    plot_controlled_recovery_curves(pd.read_csv(args.recovery_table), args.output)
    print(f"Saved {args.output} and {args.output.with_suffix('.csv')}; inference unchanged.")


# -----------------------------------------------------------------------------
# Evidence forest plots
# -----------------------------------------------------------------------------


SUPPLEMENT_EVIDENCE_LABELS = {
    "flat": "H0:\nflat + constant",
    "matched_flare_only": "H1:\nflat + flare",
    "matched_warp_only": "H2:\nwarp + constant",
    "matched_static_warp_flare": "H3/M3:\nwarp + flare",
}


EVIDENCE_DECISION_COMPONENT_COLUMNS = (
    "rqmc_95_halfwidth_logB",
    "pilot_nested_95_halfwidth_logB",
    "node_doubling_absolute_logB_shift",
    "time_grid_absolute_logB_shift",
    "support_quadrature_absolute_logB_shift",
)


def _selection_decision_audit_path(evidence_csv, requested_path=None):
    """Locate the repaired pairwise decision audit used by paper figures."""
    if requested_path is not None:
        path = Path(requested_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    evidence_csv = Path(evidence_csv)
    candidates = (
        evidence_csv.parent.parent
        / "selection"
        / "selection_evidence_decision_audit.csv",
        evidence_csv.parent / "selection_evidence_decision_audit.csv",
    )
    return next((path for path in candidates if path.is_file()), None)


def _attach_evidence_decision_budget(
    table,
    evidence_csv,
    reference_model,
    selection_audit_csv=None,
):
    """Attach the conservative decision-gate Delta95 and all contributions."""
    table = table.copy()
    table["dynesty_pair_sigma_logB"] = table.delta_logZ_err.to_numpy(float)
    for column in EVIDENCE_DECISION_COMPONENT_COLUMNS:
        table[column] = np.nan
    table["full_conservative_95_allowance_logB"] = table.delta_logZ_err.to_numpy(float)
    table["evidence_error_method"] = "dynesty_pair_sigma_only"

    audit_path = _selection_decision_audit_path(
        evidence_csv,
        requested_path=selection_audit_csv,
    )
    if audit_path is None:
        return table

    audit = pd.read_csv(audit_path)
    required = {
        "left_model",
        "right_model",
        "resolution_metrics_valid",
        *EVIDENCE_DECISION_COMPONENT_COLUMNS,
    }
    missing = sorted(required - set(audit.columns))
    if missing:
        raise KeyError(
            "Selection evidence decision audit is missing required columns: "
            + ", ".join(missing)
        )

    for index, row in table.iterrows():
        model = str(row.model)
        if model == reference_model:
            for column in EVIDENCE_DECISION_COMPONENT_COLUMNS:
                table.loc[index, column] = 0.0
            table.loc[index, "full_conservative_95_allowance_logB"] = 0.0
            table.loc[index, "evidence_error_method"] = "reference_identity"
            continue
        pair = audit.loc[
            (
                (audit.left_model.astype(str) == model)
                & (audit.right_model.astype(str) == reference_model)
            )
            | (
                (audit.left_model.astype(str) == reference_model)
                & (audit.right_model.astype(str) == model)
            )
        ]
        if len(pair) != 1:
            raise ValueError(
                f"Expected one selection decision-audit row for {model} versus "
                f"{reference_model}; found {len(pair)}."
            )
        pair = pair.iloc[0]
        if not bool(pair.resolution_metrics_valid):
            raise ValueError(
                "The selection decision audit still contains invalid legacy node-half "
                "metrics; run the analytic node-half repair before drawing evidence errors."
            )
        components = {
            column: abs(float(pair[column]))
            for column in EVIDENCE_DECISION_COMPONENT_COLUMNS
        }
        total = float(sum(components.values()))
        if "full_conservative_95_allowance_logB" in audit.columns:
            recorded = float(pair.full_conservative_95_allowance_logB)
            if not np.isfinite(recorded) or not np.isclose(
                total,
                recorded,
                rtol=1.0e-10,
                atol=1.0e-10,
            ):
                raise ValueError(
                    f"Selection decision-audit Delta95 mismatch for {model} versus "
                    f"{reference_model}: components sum to {total}, recorded {recorded}."
                )
        for column, value in components.items():
            table.loc[index, column] = value
        table.loc[index, "full_conservative_95_allowance_logB"] = total
        table.loc[index, "evidence_error_method"] = (
            "rqmc95_plus_pilot95_plus_absolute_node_time_support"
        )
    table["delta_logZ_err"] = table.full_conservative_95_allowance_logB.to_numpy(float)
    return table


def _prepare_evidence(
    evidence_csv,
    models=None,
    reference_model="matched_static_warp_flare",
    selection_audit_csv=None,
):
    tab = pd.read_csv(evidence_csv)
    if "model_label" not in tab:
        tab["model_label"] = tab.model
    if models is not None:
        tab = tab[tab.model.isin(models)].copy()
    else:
        tab = tab.copy()
    if len(tab) == 0:
        return tab
    if "logzerr" not in tab:
        tab["logzerr"] = 0.0
    reference = tab[tab.model == reference_model]
    if len(reference) == 1:
        reference_logz = float(reference.logz.iloc[0])
        reference_error = float(reference.logzerr.iloc[0])
    else:
        reference_logz = float(tab.logz.max())
        reference_error = float(tab.loc[tab.logz.idxmax(), "logzerr"])
        reference_model = str(tab.loc[tab.logz.idxmax(), "model"])
    tab["delta_logZ"] = tab.logz - reference_logz
    tab["delta_logZ_err"] = np.sqrt(tab.logzerr.to_numpy(float) ** 2 + reference_error**2)
    tab.loc[tab.model == reference_model, ["delta_logZ", "delta_logZ_err"]] = 0.0
    order_models = list(models) if models is not None else list(dict.fromkeys(tab.model.astype(str)))
    order = {m: i for i, m in enumerate(order_models)}
    tab["_order"] = tab.model.map(order)
    tab["reference_model"] = reference_model
    tab = tab.sort_values("_order")
    return _attach_evidence_decision_budget(
        tab,
        evidence_csv,
        reference_model,
        selection_audit_csv=selection_audit_csv,
    )


MAIN_EVIDENCE_MODELS = [
    *STRICT_2X2_MODELS,
]

MAIN_EVIDENCE_LABELS = {
    "flat": "H0:\nflat + constant",
    "matched_flare_only": "H1:\nflat + flare",
    "matched_warp_only": "H2:\nwarp + constant",
    "matched_static_warp_flare": "H3:\nwarp + flare",
}


# A matched 2x2 factorial design separates the evidence for adding warp or
# flare from the evidence for a complete model relative to one reference.
# Keep these contrasts in one registry so the main and supplementary figures
# use exactly the same numerator/denominator definitions.
FACTORIAL_EVIDENCE_CONTRAST_SPECS = [
    (
        "flare_given_flat",
        r"flare $\mid$ no warp  ($H_1/H_0$)",
        "matched_flare_only",
        "flat",
    ),
    (
        "warp_given_flat",
        r"warp $\mid$ no flare  ($H_2/H_0$)",
        "matched_warp_only",
        "flat",
    ),
    (
        "warp_given_flare",
        r"warp $\mid$ flare  ($H_3/H_1$)",
        "matched_static_warp_flare",
        "matched_flare_only",
    ),
    (
        "flare_given_warp",
        r"flare $\mid$ warp  ($H_3/H_2$)",
        "matched_static_warp_flare",
        "matched_warp_only",
    ),
]


def _factorial_evidence_contrasts(table):
    """Return every factorial contrast supported by the available models."""
    columns = [
        "key",
        "label",
        "numerator",
        "denominator",
        "lnB",
        "lnB_error",
    ]
    if table is None or len(table) == 0:
        return pd.DataFrame(columns=columns)
    required = {"model", "logz"}
    if not required.issubset(table.columns):
        missing = ", ".join(sorted(required - set(table.columns)))
        raise KeyError(f"Evidence table is missing required columns: {missing}")
    data = table.copy()
    if "logzerr" not in data:
        data["logzerr"] = 0.0
    lookup = data.drop_duplicates("model", keep="last").set_index("model")
    rows = []
    for key, label, numerator, denominator in FACTORIAL_EVIDENCE_CONTRAST_SPECS:
        if numerator not in lookup.index or denominator not in lookup.index:
            continue
        rows.append(
            {
                "key": key,
                "label": label,
                "numerator": numerator,
                "denominator": denominator,
                "lnB": float(lookup.loc[numerator, "logz"] - lookup.loc[denominator, "logz"]),
                "lnB_error": float(
                    np.hypot(
                        lookup.loc[numerator, "logzerr"],
                        lookup.loc[denominator, "logzerr"],
                    )
                ),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _format_log_b(value):
    if not np.isfinite(value):
        return "n/a"
    value = float(value)
    magnitude = abs(value)
    if magnitude < 5.0e-12:
        return "0"
    if magnitude >= 1.0e4:
        exponent = int(np.floor(np.log10(magnitude)))
        mantissa = value / 10.0**exponent
        return rf"${mantissa:.2f}\times10^{{{exponent}}}$"
    if magnitude >= 100.0:
        return f"{value:.0f}"
    if magnitude >= 10.0:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _format_evidence_uncertainty(value):
    """Format the conservative evidence half-width with one decimal place."""
    if not np.isfinite(value):
        return "n/a"
    return f"{abs(float(value)):.1f}"


def _deferred_robustness_table(cfg):
    directory = Path(cfg.get("output_dir", ".")) / "robustness"
    robustness_path = directory / "evidence_robustness_values.csv"
    return (
        pd.read_csv(robustness_path)
        if robustness_path.exists()
        else pd.DataFrame()
    )


def _draw_end_to_end_evidence(ax, display, robustness, colour):
    """Draw fiducial numerical error and the one paired robustness run."""
    if len(display) == 0:
        return
    y = np.arange(len(display))
    ax.errorbar(
        display.fiducial_lnB,
        y,
        xerr=display.dynesty_error,
        fmt="none",
        ecolor="black",
        elinewidth=0.75,
        capsize=2.0,
        zorder=4,
        label="Dynesty numerical error",
    )
    ax.scatter(
        display.fiducial_lnB,
        y,
        s=26,
        color=colour,
        edgecolor="black",
        linewidth=0.35,
        zorder=5,
        label="fiducial catalogue + Fisher noise",
    )
    if len(robustness):
        for yi, key in zip(y, display.key.astype(str)):
            values = robustness.loc[robustness.key.astype(str) == key, "lnB"].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                offsets = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else np.zeros(1)
                ax.scatter(
                    values,
                    yi + offsets,
                    s=22,
                    marker="D",
                    facecolors="none",
                    edgecolors="0.45",
                    linewidths=0.8,
                    zorder=3,
                    label=r"conservative $\sigma_D/D<0.2$" if yi == 0 else None,
                )
    finite = []
    for name in ("fiducial_lnB",):
        if name in display:
            finite.extend(display[name].to_numpy(dtype=float))
    if len(robustness):
        finite.extend(robustness.lnB.to_numpy(dtype=float))
    finite = np.asarray(finite, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite):
        lo, hi = float(np.min(finite)), float(np.max(finite))
        span = max(hi - min(lo, 0.0), 1.0)
        ax.set_xlim(min(lo, 0.0) - 0.07 * span, hi + 0.28 * span)
    for yi, (_, row) in zip(y, display.iterrows()):
        label = _format_log_b(row.fiducial_lnB)
        ax.text(
            0.955,
            yi,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=5.1,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.8},
            zorder=6,
        )


def _azimuthal_coverage(det, R_edges, phi_bins=12, min_count_cell=8):
    """Fraction of azimuth bins populated well enough for tomography."""
    rows = []
    phi_edges = np.linspace(0.0, 2.0 * np.pi, int(phi_bins) + 1)
    for lo, hi in zip(R_edges[:-1], R_edges[1:]):
        shell = det[(det.R_kpc >= lo) & (det.R_kpc < hi)]
        phi = shell.phi_rad.to_numpy(dtype=float) % (2.0 * np.pi)
        counts, _ = np.histogram(phi[np.isfinite(phi)], bins=phi_edges)
        rows.append({
            "R_lo_kpc": float(lo),
            "R_hi_kpc": float(hi),
            "R_center_kpc": float(0.5 * (lo + hi)),
            "N_sources": int(len(shell)),
            "N_phi_bins_supported": int(np.sum(counts >= int(min_count_cell))),
            "phi_coverage_fraction": float(np.mean(counts >= int(min_count_cell))),
        })
    return pd.DataFrame(rows)


def _binned_localization(det, R_edges, sigma_column):
    """Median and central 68% interval for a positive metric in true-R bins."""
    rows = []
    for lo, hi in zip(R_edges[:-1], R_edges[1:]):
        shell = det[(det.R_kpc >= lo) & (det.R_kpc < hi)]
        if sigma_column in shell:
            values = shell[sigma_column].to_numpy(dtype=float)
            values = values[np.isfinite(values) & (values > 0.0)]
        else:
            values = np.empty(0)
        q16, q50, q84 = np.nanpercentile(values, [16, 50, 84]) if len(values) else (np.nan, np.nan, np.nan)
        rows.append({
            "R_lo_kpc": float(lo),
            "R_hi_kpc": float(hi),
            "R_center_kpc": float(0.5 * (lo + hi)),
            "N_sources": int(len(shell)),
            "N_localization_valid": int(len(values)),
            "metric_q16": float(q16),
            "metric_median": float(q50),
            "metric_q84": float(q84),
        })
    return pd.DataFrame(rows)


@paper_plot
def plot_model_selection_network_gain(det, evidence_csv, cfg, outfile):
    """Main Figure 2: structural evidence, localization and coverage gain."""
    evidence_csv = Path(evidence_csv)
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    pcfg = cfg.get("paper", {}).get("recovery", {})
    phi_bins = int(pcfg.get("phi_bins", 12))
    min_count = int(pcfg.get("min_count_cell", 8))
    R_edges = np.asarray(
        pcfg.get("R_edges_kpc", DEFAULT_ANALYSIS_R_EDGES_KPC),
        dtype=float,
    )

    quality = information_quality_mask(det, cfg, require_columns=True)
    network = det.loc[quality].copy()
    lisa = det[det.detected_LISA.astype(bool)].copy() if "detected_LISA" in det else det.iloc[0:0].copy()
    cov_lisa = _azimuthal_coverage(lisa, R_edges, phi_bins, min_count)
    cov_network = _azimuthal_coverage(network, R_edges, phi_bins, min_count)

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))

    # The formal four-model run is valid without this optional overlay. It is
    # added only after the separately submitted robustness DAG has completed.
    robustness = _deferred_robustness_table(cfg)
    raw = pd.read_csv(evidence_csv) if evidence_csv.exists() else pd.DataFrame()
    if len(raw) and "logzerr" not in raw:
        raw["logzerr"] = 0.0
    lookup = raw.set_index("model") if len(raw) else pd.DataFrame()

    def display_row(quantity_type, key, label, numerator, denominator):
        if len(raw) == 0 or numerator not in lookup.index or denominator not in lookup.index:
            return None
        same = numerator == denominator
        row = {
            "quantity_type": quantity_type,
            "key": key,
            "label": label,
            "numerator": numerator,
            "denominator": denominator,
            "fiducial_lnB": 0.0 if same else float(lookup.loc[numerator, "logz"] - lookup.loc[denominator, "logz"]),
            "dynesty_error": 0.0 if same else float(np.hypot(lookup.loc[numerator, "logzerr"], lookup.loc[denominator, "logzerr"])),
        }
        return row

    # (a) The factorial H0--H3 family, relative to H0.
    ax = axs[0, 0]
    rows = []
    for model_name in MAIN_EVIDENCE_MODELS:
        item = display_row(
            "model_vs_flat",
            model_name,
            MAIN_EVIDENCE_LABELS[model_name],
            model_name,
            "flat",
        )
        if item is not None:
            rows.append(item)
    evidence = pd.DataFrame(rows)
    if len(evidence):
        _draw_end_to_end_evidence(
            ax,
            evidence,
            robustness[robustness.quantity_type == "model_vs_flat"] if len(robustness) else robustness,
            "tab:blue",
        )
        y = np.arange(len(evidence))
        ax.set_yticks(y, evidence.label)
        ax.invert_yaxis()
        ax.axvline(0.0, color="0.35", ls="--", lw=1)
    else:
        ax.text(0.05, 0.50, "Run the matched H0–H3 nested models", transform=ax.transAxes, fontsize=8)
        ax.set_yticks([])
    ax.set_xlabel(r"$\ln B_{H_i,H_0}$")
    ax.set_title("matched 2×2 disk hypotheses", fontsize=9, pad=10)
    _panel_label(ax, "a")
    ax.grid(axis="x", alpha=0.18)

    # (b) Only matched factorial contrasts are allowed to isolate components.
    ax = axs[0, 1]
    rows = []
    for key, label, numerator, denominator in FACTORIAL_EVIDENCE_CONTRAST_SPECS:
        item = display_row("strict_contrast", key, label, numerator, denominator)
        if item is not None:
            rows.append(item)
    contrasts = pd.DataFrame(rows)
    if len(contrasts):
        _draw_end_to_end_evidence(
            ax,
            contrasts,
            robustness[robustness.quantity_type == "strict_contrast"] if len(robustness) else robustness,
            "tab:purple",
        )
        y = np.arange(len(contrasts))
        ax.set_yticks(y, contrasts.label)
        ax.invert_yaxis()
        ax.axvline(0.0, color="0.35", ls="--", lw=1)
    else:
        ax.text(0.05, 0.50, "Strict matched contrasts unavailable", transform=ax.transAxes, fontsize=8)
        ax.set_yticks([])
    ax.set_xlabel(r"matched incremental $\ln B$")
    ax.set_title("isolate warp and flare without family changes", fontsize=9, pad=10)
    _panel_label(ax, "b")
    ax.grid(axis="x", alpha=0.18)

    # (c) The vertical coordinate is the localization component that couples
    # most directly to warp/flare recovery. Use a paired sample to avoid
    # confusing localization gain with a changing detection population.
    ax = axs[1, 0]
    hist_edges = np.asarray(
        pcfg.get("network_gain_R_edges_kpc", DEFAULT_NETWORK_GAIN_R_EDGES_KPC),
        dtype=float,
    )
    required_pair = {"sigma_Z_Network", "sigma_Z_LISA"}
    if required_pair.issubset(lisa.columns):
        common = lisa.copy()
        valid_pair = (
            np.isfinite(common.sigma_Z_Network)
            & np.isfinite(common.sigma_Z_LISA)
            & (common.sigma_Z_Network > 0.0)
            & (common.sigma_Z_LISA > 0.0)
        )
        common = common.loc[valid_pair].copy()
        common["sigma_Z_ratio_Network_over_LISA"] = (
            common.sigma_Z_Network.to_numpy(float) / common.sigma_Z_LISA.to_numpy(float)
        )
    else:
        common = lisa.iloc[0:0].copy()
    loc_ratio = _binned_localization(common, hist_edges, "sigma_Z_ratio_Network_over_LISA")
    valid = np.isfinite(loc_ratio.metric_median)
    if np.any(valid):
        x = loc_ratio.loc[valid, "R_center_kpc"].to_numpy(float)
        ax.fill_between(x, loc_ratio.loc[valid, "metric_q16"], loc_ratio.loc[valid, "metric_q84"], color="tab:blue", alpha=0.17)
        ax.plot(x, loc_ratio.loc[valid, "metric_median"], "o-", ms=3.5, lw=1.4, color="tab:blue", label=f"paired LISA sources (N={len(common):,})")
    ax.axhline(1.0, color="0.35", ls="--", lw=1.0, label="no network gain")
    claim_support = _publication_support_boundary(cfg)
    ax.axvspan(claim_support, hist_edges[-1], color="0.75", alpha=0.10, hatch="//")
    ax.set_yscale("log")
    ax.set_xlabel("R [kpc]")
    ax.set_ylabel(r"$\sigma_{Z,\rm Network}/\sigma_{Z,\rm LISA}$")
    ax.set_title("network improves vertical localization", fontsize=9, pad=9)
    _panel_label(ax, "c")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=5.8, frameon=False, loc="lower left")
    inset = ax.inset_axes([0.64, 0.61, 0.32, 0.28])
    inset.set_facecolor((1.0, 1.0, 1.0, 0.90))
    fractions = []
    for detector_name in ("LISA", "Network"):
        column = f"fractional_distance_error_{detector_name}"
        values = common[column].to_numpy(float) if column in common else np.empty(0)
        values = values[np.isfinite(values) & (values >= 0.0)]
        fractions.append(float(np.mean(values < 0.3)) if len(values) else np.nan)
    inset.bar([0, 1], fractions, color=["tab:orange", "tab:blue"], width=0.66)
    inset.set_xticks([0, 1], ["LISA", "net"], fontsize=5.3)
    inset.set_ylim(0.0, 1.0)
    inset.set_ylabel("fraction", fontsize=5.3)
    inset.set_title(r"$\sigma_D/D<0.3$", fontsize=5.8)
    inset.tick_params(labelsize=5.0, length=2)
    inset.grid(axis="y", alpha=0.15)

    # (d) Tomography needs azimuthal coverage, not only a larger total count.
    ax = axs[1, 1]
    ax.plot(cov_network.R_center_kpc, cov_network.phi_coverage_fraction, "o-", ms=3.5, lw=1.5, label="network")
    ax.plot(cov_lisa.R_center_kpc, cov_lisa.phi_coverage_fraction, "s--", ms=3.2, lw=1.3, label="LISA")
    ax.axhline(0.5, color="0.50", ls="--", lw=1.0, label="50% coverage reference")
    ax.axvspan(
        _publication_support_boundary(cfg),
        R_edges[-1],
        color="0.75",
        alpha=0.10,
        hatch="//",
        label="limited support / extrapolation",
    )
    ax.set_xlim(R_edges[0], R_edges[-1])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("R [kpc]")
    ax.set_ylabel("supported azimuth fraction")
    ax.set_title("network closes azimuthal gaps", fontsize=9, pad=9)
    _panel_label(ax, "d")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=6.3, frameon=False, loc="lower left")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    if unique:
        fig.legend(
            unique.values(),
            unique.keys(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=min(5, len(unique)),
            fontsize=5.2,
            frameon=False,
        )
    fig.tight_layout(h_pad=1.0, w_pad=0.8, rect=(0.0, 0.0, 1.0, 0.94))
    save_figure_pdf(fig, outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)

    metric_rows = []
    for _, row in loc_ratio.iterrows():
        metric_rows.extend([
            {"metric": "sigma_Z_ratio_Network_over_LISA_median", "detector": "paired", "R_lo_kpc": row.R_lo_kpc, "R_hi_kpc": row.R_hi_kpc, "value": row.metric_median},
            {"metric": "sigma_Z_ratio_Network_over_LISA_q16", "detector": "paired", "R_lo_kpc": row.R_lo_kpc, "R_hi_kpc": row.R_hi_kpc, "value": row.metric_q16},
            {"metric": "sigma_Z_ratio_Network_over_LISA_q84", "detector": "paired", "R_lo_kpc": row.R_lo_kpc, "R_hi_kpc": row.R_hi_kpc, "value": row.metric_q84},
        ])
    for detector, fraction in zip(("LISA", "Network"), fractions):
        metric_rows.append({"metric": "fractional_distance_error_below_0p3", "detector": detector, "R_lo_kpc": np.nan, "R_hi_kpc": np.nan, "value": fraction})
    for detector, tab in (("LISA", cov_lisa), ("Network", cov_network)):
        for _, row in tab.iterrows():
            metric_rows.append({"metric": "azimuthal_coverage_fraction", "detector": detector, "R_lo_kpc": row.R_lo_kpc, "R_hi_kpc": row.R_hi_kpc, "value": row.phi_coverage_fraction})
    pd.DataFrame(metric_rows).to_csv(outfile.with_name(outfile.stem + "_network_metrics.csv"), index=False)
    if len(evidence):
        evidence.drop(columns=["_order"], errors="ignore").to_csv(outfile.with_name(outfile.stem + "_evidence.csv"), index=False)
    if len(contrasts):
        contrasts.to_csv(outfile.with_name(outfile.stem + "_contrasts.csv"), index=False)
    return {"evidence": evidence, "contrasts": contrasts, "vertical_ratio": loc_ratio, "coverage_LISA": cov_lisa, "coverage_network": cov_network}


@paper_plot
def plot_evidence_summary(
    evidence_csv,
    outfile,
    models=None,
    selection_audit_csv=None,
):
    """Single-panel model-evidence forest relative to M3."""
    evidence_csv = Path(evidence_csv)
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    if not evidence_csv.exists():
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.05, 0.5, "Run --stage nested to create evidence_table.csv", transform=ax.transAxes)
        ax.axis("off")
        save_figure_pdf(fig, outfile, dpi=200)
        plt.close(fig)
        return pd.DataFrame()
    tab = _prepare_evidence(
        evidence_csv,
        models,
        selection_audit_csv=selection_audit_csv,
    )
    if len(tab) == 0:
        return tab
    labels = [SUPPLEMENT_EVIDENCE_LABELS.get(str(row.model), str(row.model_label)) for _, row in tab.iterrows()]
    y = np.arange(len(tab))
    height = max(4.5, 0.54 * len(tab) + 1.5)
    fig, ax = plt.subplots(figsize=(7.2, height))

    # Full range.
    ax.errorbar(
        tab.delta_logZ,
        y,
        xerr=tab.delta_logZ_err,
        fmt="o",
        capsize=2.5,
        ms=5.5,
        elinewidth=1.1,
    )
    ax.axvline(0, color=INJECTED_TRUTH_COLOUR, ls="--", lw=1.2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(r"$\ln B_{M,\mathrm{M3}}$", fontsize=12.0, labelpad=6.0)
    ax.set_title("H0–H3 model comparison", fontsize=12.0, pad=10.0)
    ax.grid(axis="x", alpha=0.18)
    finite = np.isfinite(tab.delta_logZ) & np.isfinite(tab.delta_logZ_err)
    if np.any(finite):
        lo = float(np.min(tab.loc[finite, "delta_logZ"] - tab.loc[finite, "delta_logZ_err"]))
        hi = float(np.max(tab.loc[finite, "delta_logZ"] + tab.loc[finite, "delta_logZ_err"]))
        span = max(hi - lo, 1.0)
        ax.set_xlim(lo - 0.06 * span, hi + 0.06 * span)
    for yi, (_, row) in zip(y, tab.iterrows()):
        model = str(row.model)
        if model == str(row.reference_model):
            continue
        if model == "matched_flare_only":
            offset, alignment = -6.0, "right"
        else:
            offset, alignment = 6.0, "left"
        ax.annotate(
            f"{_format_log_b(row.delta_logZ)} ± "
            f"{_format_evidence_uncertainty(row.delta_logZ_err)}",
            xy=(float(row.delta_logZ), yi),
            xytext=(offset, 0.0),
            textcoords="offset points",
            ha=alignment,
            va="center",
            fontsize=9.5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.7},
            zorder=5,
        )
    fig.subplots_adjust(left=0.30, right=0.985, bottom=0.10, top=0.97)
    save_figure_pdf(fig, outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    tab.to_csv(Path(outfile).with_suffix(".csv"), index=False)
    return tab


# -----------------------------------------------------------------------------
# Systematics diagnostics and retained supplementary plots
# -----------------------------------------------------------------------------


@paper_plot
def plot_RZ_errorbars(det, outfile, model_name="uppal2024_old_rc", observed=None, cfg=None):
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    sub = _safe_sample(det, 3000, 1)
    rcol = "R_observed_kpc" if "R_observed_kpc" in sub else "R_kpc"
    zcol = "Z_observed_kpc" if "Z_observed_kpc" in sub else "Z_kpc"
    ax.errorbar(sub[rcol], sub[zcol], xerr=sub.get("sigma_R_kpc", 0), yerr=sub.get("sigma_Z_kpc", 0), fmt=".", ms=2, alpha=0.25, elinewidth=0.3)
    rmax = _analysis_rmax(cfg or {})
    R = np.linspace(0, rmax, 300)
    for phideg, ls in ((90, "-"), (270, "--")):
        ax.plot(R, WARP_REGISTRY[model_name](R, np.full_like(R, np.deg2rad(phideg))), ls, lw=1.5, label=f"mid-plane $\\phi={phideg}^\\circ$")
    overlay_observed_rz(ax, observed)
    ax.set_xlabel("R [kpc]")
    ax.set_ylabel("Z [kpc]")
    ax.set_xlim(0.0, rmax)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, outfile, dpi=300)
    plt.close(fig)


@paper_plot
def plot_Zphi_shells(det, outfile, model_name="uppal2024_old_rc", shells=((8, 10), (10, 12), (12, 14), (14, 16))):
    view = observed_coordinate_view(det) if {"R_observed_kpc", "phi_observed_rad", "Z_observed_kpc"}.issubset(det.columns) else det
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True, sharey=True)
    for ax, (lo, hi) in zip(axs.ravel(), shells):
        s = view[(view.R_kpc >= lo) & (view.R_kpc < hi)]
        s = _safe_sample(s, 1500, int(lo * 10))
        ax.scatter(np.degrees(s.phi_rad) % 360, s.Z_kpc, s=3, alpha=0.2, rasterized=True)
        grid = np.linspace(0, 2 * np.pi, 360)
        ax.plot(np.degrees(grid), WARP_REGISTRY[model_name](np.full_like(grid, 0.5 * (lo + hi)), grid), "--", lw=1.5)
        ax.set_title(f"{lo}<R<{hi} kpc, N={len(s)}", fontsize=8)
        ax.grid(alpha=0.18)
    for ax in axs[1]:
        ax.set_xlabel(r"$\phi$ [deg]")
    for ax in axs[:, 0]:
        ax.set_ylabel("Z [kpc]")
    fig.tight_layout()
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, outfile, dpi=300)
    plt.close(fig)


@paper_plot
def plot_Rphi_binned_median_map(det, outfile, model_name="uppal2024_old_rc", cfg=None):
    view = observed_coordinate_view(det) if {"R_observed_kpc", "phi_observed_rad", "Z_observed_kpc"}.issubset(det.columns) else det
    rmax = _analysis_rmax(cfg or {})
    R_edges = np.r_[np.arange(7.4, rmax, 1.5), rmax]
    phi_edges = np.linspace(0, 2 * np.pi, 13)
    rows = []
    for lo, hi in zip(R_edges[:-1], R_edges[1:]):
        for a, b in zip(phi_edges[:-1], phi_edges[1:]):
            cell = view[(view.R_kpc >= lo) & (view.R_kpc < hi) & (view.phi_rad >= a) & (view.phi_rad < b)]
            if len(cell) >= 8:
                med = np.nanmedian(cell.Z_kpc)
                mad = np.nanmedian(np.abs(cell.Z_kpc - med))
                rows.append({"R": np.nanmedian(cell.R_kpc), "Rerr": 0.5 * (hi - lo), "phi": 0.5 * (a + b), "phierr": 0.5 * (b - a), "Zmed": med, "Zerr": 1.253 * 1.4826 * mad / np.sqrt(len(cell)), "N": len(cell)})
    tab = pd.DataFrame(rows)
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(Path(outfile).with_suffix(".csv"), index=False)
    fig, ax = plt.subplots(figsize=(6.6, 4.7))
    bg = view[(view.R_kpc > 7.4) & (view.R_kpc < rmax)]
    ax.scatter(bg.R_kpc, np.degrees(bg.phi_rad) % 360, c=bg.Z_kpc, s=3, alpha=0.15, rasterized=True)
    if len(tab):
        ax.errorbar(tab.R, np.degrees(tab.phi) % 360, xerr=tab.Rerr, yerr=np.degrees(tab.phierr), fmt="o", ms=3, capsize=2)
    ax.set_xlabel("R [kpc]")
    ax.set_ylabel(r"$\phi$ [deg]")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    save_figure_pdf(fig, outfile, dpi=300)
    plt.close(fig)


@paper_plot
def plot_lisa_network_comparison(det, outfile):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2))
    if "sigma_Z_LISA" in det and "sigma_Z_Network" in det:
        axs[0].scatter(det.sigma_Z_LISA, det.sigma_Z_Network, s=3, alpha=0.2)
        lim = np.nanpercentile(np.r_[det.sigma_Z_LISA.to_numpy(float), det.sigma_Z_Network.to_numpy(float)], 99)
        axs[0].plot([0, lim], [0, lim], "--", lw=1)
        axs[0].set_xlim(0, lim)
        axs[0].set_ylim(0, lim)
        axs[0].set_xlabel(r"LISA $\sigma_Z$ [kpc]")
        axs[0].set_ylabel(r"network $\sigma_Z$ [kpc]")
        axs[0].set_title("vertical-localization gain", fontsize=9)
    if "rho_network" in det:
        rho = det.rho_network.to_numpy(float)
        rho = rho[np.isfinite(rho) & (rho >= 7.0)]
        bins = np.geomspace(7.0, 2000.0, 50)
        axs[1].hist(np.minimum(rho, np.nextafter(2000.0, 0.0)), bins=bins)
        axs[1].set_xscale("log")
        axs[1].set_xlim(7.0, 2000.0)
        axs[1].set_xlabel(r"$\rho_{\rm net}$")
        axs[1].set_ylabel("number of sources")
        axs[1].set_title("resolved-network SNR", fontsize=9)
        overflow = int(np.sum(rho > 2000.0))
        if overflow:
            axs[1].text(0.98, 0.96, f">2000: {overflow:,}", transform=axs[1].transAxes, ha="right", va="top", fontsize=6.5)
    for label, ax in zip(("a", "b"), axs):
        _panel_label(ax, label)
        ax.grid(alpha=0.18)
    fig.tight_layout()
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, outfile, dpi=300)
    plt.close(fig)


def paired_source_selection_fractions(det, cfg=None):
    """Compare both measurements on one LISA-detected denominator.

    Invalid distance estimates count as failures, rather than shrinking the
    denominator separately for each detector. The complete cut uses the same
    production quality function with the detector name changed. Older plotting
    snapshots without an enabled quality configuration retain distance-only
    rows; they never label a distance cut as the complete selection.
    """
    qcfg = information_quality_config(cfg or {})
    common = det.loc[det.detected_LISA.astype(bool)] if "detected_LISA" in det else det.iloc[0:0]
    distance_limit = float(qcfg.get("fractional_distance_error_max", 0.3))
    rows = []
    for detector in ("LISA", "Network"):
        name = f"fractional_distance_error_{detector}"
        values = common[name].to_numpy(float) if name in common else np.full(len(common), np.nan)
        for limit in (0.1, distance_limit, 1.0):
            passed = np.isfinite(values) & (values >= 0.0) & (values < limit)
            rows.append({"sample_role": "paired_LISA_detected", "detector_set": detector,
                         "criterion": f"distance_lt_{limit:g}",
                         "fractional_distance_error_max": limit,
                         "n_sources": len(common), "n_pass": int(passed.sum()),
                         "fraction_pass": float(passed.mean()) if len(common) else np.nan})
        if bool(qcfg.get("enabled", False)):
            detector_cfg = {"selection": {"information_quality": dict(qcfg, detector_set=detector)}}
            passed = information_quality_mask(common, detector_cfg, require_columns=True)
            rows.append({"sample_role": "paired_LISA_detected", "detector_set": detector,
                         "criterion": "all_quality_cuts",
                         "fractional_distance_error_max": distance_limit,
                         "n_sources": len(common), "n_pass": int(passed.sum()),
                         "fraction_pass": float(passed.mean()) if len(common) else np.nan})
    return pd.DataFrame(rows)


@paper_plot
def plot_localization_metric_supplement(det, outfile, cfg=None):
    """Paired localization metrics moved out of Main Figure 2."""
    cfg = cfg or {}
    pcfg = (cfg.get("paper", {}) or {}).get("recovery", {}) or {}
    R_edges = np.asarray(
        pcfg.get("network_gain_R_edges_kpc", DEFAULT_NETWORK_GAIN_R_EDGES_KPC),
        dtype=float,
    )
    common = det[det.detected_LISA.astype(bool)].copy() if "detected_LISA" in det else det.iloc[0:0].copy()
    selection_fractions = paired_source_selection_fractions(det, cfg)
    distance_limit = float(information_quality_config(cfg).get("fractional_distance_error_max", 0.3))
    specifications = [
        ("sigma_pos3d", r"$\sigma_{\rm pos,net}/\sigma_{\rm pos,LISA}$", "3D position"),
        ("delta_omega_deg2", r"$\Delta\Omega_{\rm net}/\Delta\Omega_{\rm LISA}$", "sky area"),
        ("sigma_R", r"$\sigma_{R,\rm net}/\sigma_{R,\rm LISA}$", "radial coordinate"),
        ("R_sigma_phi", r"$(R\sigma_\phi)_{\rm net}/(R\sigma_\phi)_{\rm LISA}$", "azimuthal arc"),
    ]
    # Keep the six diagnostics in a page-width, two-row arrangement.
    fig, axs = plt.subplots(2, 3, figsize=(8.4, 5.0))
    tables = []
    for i, (stem, ylabel, title) in enumerate(specifications):
        ax = axs.ravel()[i]
        if stem == "R_sigma_phi":
            if {"sigma_phigal_Network", "sigma_phigal_LISA"}.issubset(common.columns):
                numerator = common.R_kpc.to_numpy(float) * common.sigma_phigal_Network.to_numpy(float)
                denominator = common.R_kpc.to_numpy(float) * common.sigma_phigal_LISA.to_numpy(float)
            else:
                numerator = denominator = np.full(len(common), np.nan)
        else:
            net_name, lisa_name = f"{stem}_Network", f"{stem}_LISA"
            numerator = common[net_name].to_numpy(float) if net_name in common else np.full(len(common), np.nan)
            denominator = common[lisa_name].to_numpy(float) if lisa_name in common else np.full(len(common), np.nan)
        ratio_name = f"{stem}_ratio_Network_over_LISA"
        common[ratio_name] = numerator / np.maximum(denominator, np.finfo(float).tiny)
        tab = _binned_localization(common, R_edges, ratio_name)
        tab["metric_name"] = stem
        tables.append(tab)
        valid = np.isfinite(tab.metric_median)
        if np.any(valid):
            x = tab.loc[valid, "R_center_kpc"].to_numpy(float)
            ax.fill_between(x, tab.loc[valid, "metric_q16"], tab.loc[valid, "metric_q84"], color=POSTERIOR_CREDIBLE_68_COLOUR, alpha=0.52)
            ax.plot(x, tab.loc[valid, "metric_median"], "o-", ms=3.0, lw=1.2, color=POSTERIOR_MEDIAN_COLOUR)
        ax.axhline(1.0, color="0.35", ls="--", lw=0.9)
        ax.set_yscale("log")
        ax.set_xlabel(r"$R$ [kpc]")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.18)
        _panel_label(ax, chr(ord("a") + i))

    ax = axs.ravel()[4]
    for detector_name, colour in (("LISA", "#d97706"), ("Network", POSTERIOR_MEDIAN_COLOUR)):
        name = f"fractional_distance_error_{detector_name}"
        values = common[name].to_numpy(float) if name in common else np.empty(0)
        values = np.sort(values[np.isfinite(values) & (values > 0.0)])
        if len(values):
            ax.plot(values, np.arange(1, len(values) + 1) / len(common), lw=1.4, color=colour, label=detector_name)
    weak_handle = ax.axvspan(
        1.0,
        1.0e3,
        color="0.75",
        alpha=0.20,
        label=r"weak: $\geq1$",
    )
    quality_handle = ax.axvline(
        distance_limit,
        color="0.35",
        ls=":",
        lw=1.0,
        label=f"cut: <{distance_limit:g}",
    )
    ax.set_xscale("log")
    ax.set_xlim(1.0e-3, 1.0e2)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"$\sigma_D/D$")
    ax.set_ylabel("cumulative fraction")
    ax.set_title("distance information")
    # Compact labels refer to sigma_D/D on the x axis. The low-uncertainty,
    # high-CDF corner is empty, so this legend does not hide the CDF curves.
    detector_handles = {
        line.get_label(): line for line in ax.lines
        if line.get_label() in {"LISA", "Network"}
    }
    ax.legend(
        handles=[detector_handles[name] for name in ("LISA", "Network") if name in detector_handles]
        + [weak_handle, quality_handle],
        loc="upper left", ncol=1, fontsize=9.5, frameon=False,
        borderaxespad=0.2, borderpad=0.15, handlelength=0.9, handletextpad=0.2,
        labelspacing=0.1,
    )
    ax.grid(alpha=0.18)
    _panel_label(ax, "e")

    ax = axs.ravel()[5]
    criteria = selection_fractions.loc[selection_fractions.detector_set == "LISA", "criterion"].tolist()
    has_full_selection = "all_quality_cuts" in criteria
    x = np.arange(len(criteria), dtype=float)
    if has_full_selection:
        x[-1] += 0.8
    width = 0.34
    for offset, (detector_name, colour) in zip((-0.5, 0.5), (("LISA", "#d97706"), ("Network", POSTERIOR_MEDIAN_COLOUR))):
        rows = selection_fractions.loc[selection_fractions.detector_set == detector_name].set_index("criterion").loc[criteria]
        bars = ax.bar(x + offset * width, rows.fraction_pass, width=width, color=colour, label=detector_name)
        if has_full_selection:
            bar = bars[-1]
            bar.set_hatch("//")
            bar.set_edgecolor("white")
            fraction = float(rows.loc["all_quality_cuts", "fraction_pass"])
            if np.isfinite(fraction):
                ax.annotate(f"{100*fraction:.0f}%", (bar.get_x()+bar.get_width(), fraction),
                            xytext=(0, 3), textcoords="offset points", ha="right", fontsize=8)
    labels = ["<0.1", f"<{distance_limit:g}", "<1"]
    if has_full_selection:
        labels.append("All\ncuts")
    ax.set_xticks(x, labels, fontsize=9 if has_full_selection else 10)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("fraction of\npaired sources")
    ax.set_xlabel(r"$\sigma_D/D$ cut or all cuts" if has_full_selection else r"$\sigma_D/D$ cut")
    ax.set_title("quality-selection fractions" if has_full_selection else "distance-quality fractions")
    ax.legend(fontsize=9.5, frameon=False, loc="upper left", ncol=2,
              handlelength=1.1, handletextpad=0.3, columnspacing=0.6,
              borderaxespad=0.3, borderpad=0.2)
    ax.grid(axis="y", alpha=0.18)
    _panel_label(ax, "f")

    fig.tight_layout(h_pad=1.5, w_pad=0.8)
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    combined.to_csv(Path(outfile).with_suffix(".csv"), index=False)
    selection_fractions.to_csv(Path(outfile).with_name(Path(outfile).stem + "_selection_fractions.csv"), index=False)
    return combined


@paper_plot
def plot_parent_population_summary(parent, outfile, observed=None):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8))
    if parent is not None and len(parent):
        if "f_gw" in parent:
            frequency_mHz = parent.f_gw.to_numpy(float) * 1e3
            frequency_mHz = frequency_mHz[np.isfinite(frequency_mHz) & (frequency_mHz >= 1.0)]
            axs[0].hist(frequency_mHz, bins=np.geomspace(1.0, 100.0, 61))
            axs[0].set_xscale("log")
            axs[0].set_xlim(1.0, 100.0)
            axs[0].set_xlabel(r"$f_{\rm GW}$ [mHz]")
            axs[0].set_title("intrinsic DWD frequencies", fontsize=9)
        chirp_mass_col = _chirp_mass_column(parent)
        if chirp_mass_col:
            values = parent[chirp_mass_col].to_numpy(float)
            values = values[np.isfinite(values) & (values > 0.0)]
            axs[1].hist(values, bins=60)
            axs[1].set_xlabel(r"chirp mass $\mathcal{M}_c$ [$M_\odot$]")
            axs[1].set_title("intrinsic DWD chirp masses", fontsize=9)
        ps = _safe_sample(parent, 5000, 55)
        axs[2].scatter(ps.R_kpc, ps.Z_kpc, s=2, alpha=0.18, rasterized=True)
        axs[2].set_xlabel("R [kpc]")
        axs[2].set_ylabel("Z [kpc]")
        axs[2].set_title("static warp + polynomial flare injection", fontsize=9)
    for label, ax in zip(("a", "b", "c"), axs):
        if label == "c":
            _panel_label(ax, label, x=-0.18, y=1.13)
        else:
            _panel_label(ax, label)
        ax.grid(alpha=0.18)
    fig.tight_layout()
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, outfile, dpi=300)
    plt.close(fig)


# Removed from the main figure set; retained as an explicit Supplement-only diagnostic.
@paper_plot
def plot_vertical_transform_diagnostics(parent_flat, parent_warp, cfg, outfile, observed=None):
    pf, pw = _safe_sample(parent_flat, 5000, 21), _safe_sample(parent_warp, 5000, 22)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
    if pf is not None and len(pf):
        axs[0, 0].scatter(pf.R_kpc, pf.Z_kpc, s=2, alpha=0.18, rasterized=True)
    if pw is not None and len(pw):
        axs[0, 1].scatter(pw.R_kpc, pw.Z_kpc, s=2, alpha=0.18, rasterized=True)
    axs[0, 0].set_title("unwarped, flare-matched counterpart")
    axs[0, 1].set_title("warp+flare embedding")
    if pw is not None and "vertical_quantile" in pw:
        axs[1, 0].hist(pw.vertical_quantile.to_numpy(float), bins=40)
        axs[1, 0].set_xlabel("vertical residual quantile")
    if pw is not None and "h_z_target_kpc" in pw:
        order = np.argsort(pw.R_kpc.to_numpy(float))
        axs[1, 1].plot(pw.R_kpc.to_numpy(float)[order], pw.h_z_target_kpc.to_numpy(float)[order], ".", ms=1, alpha=0.2)
        axs[1, 1].set_xlabel("R [kpc]")
        axs[1, 1].set_ylabel(r"target $h_z$ [kpc]")
    for ax in axs.ravel():
        ax.grid(alpha=0.18)
    fig.tight_layout()
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, outfile, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    _redraw_controlled_recovery_main()
