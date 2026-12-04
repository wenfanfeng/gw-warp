from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.optimize import least_squares

from .analysis_domain import radial_analysis_domain, restrict_radial_analysis
from .figure_style import legend_above, panel_label, paper_plot
from .likelihood import (
    BOUNDS,
    NATIVE_REFERENCE_RADIUS_KPC,
    native_twisted_components,
    parameter_names,
)
from .model_registry import NATIVE_RECOVERY_MODEL, inference_case, requested_models
from .quality import information_quality_mask
from .utils import save_figure_pdf


NATIVE_ANALYSIS_VERSION = "native-effective-morphology-context-v8"
_EXPECTED_FLARE_CONTEXT_VERSION = "native-flare-population-layers-v5"
_EXPECTED_MIXTURE_CONTEXT_VERSION = "native-vertical-mixture-v1"
_EXPECTED_AGE_CONTEXT_VERSION = "native-simulation-truth-age-provenance-v1"
_SECH2_MAD_FACTOR = float(np.arctanh(0.5))
_CREDIBLE_95_COLOUR = "#dbeafe"
_CREDIBLE_68_COLOUR = "#60a5fa"
_POSTERIOR_COLOUR = "#1d4ed8"
_TRUTH_COLOUR = "#dc2626"
_EFFECTIVE_REFERENCE_COLOUR = "#d97706"
_PHASE_AMPLITUDE_MIN_KPC = 0.15
_LEGACY_NATIVE_OUTPUT_ALIASES = (
    "native_parent_truth_binned.csv",
    "native_parent_model_fit.csv",
    "native_recovery_curves.csv",
    "native_parent_and_GW_recovery.pdf",
    "native_parameter_marginals.pdf",
)
_NATIVE_PARAMETER_LABELS = {
    "z0": r"$z_0\;[\mathrm{kpc}]$",
    "A0": r"$A_0\;[\mathrm{kpc}]$",
    "Rw": r"$R_{\rm w}\;[\mathrm{kpc}]$",
    "beta": r"$\beta$",
    "phi0": r"$\phi_0\;[\mathrm{rad}]$",
    "k_phi": r"$k_\phi\;[\mathrm{rad\,kpc^{-1}}]$",
    "h0": r"$h_0\;[\mathrm{kpc}]$",
    "Rf": r"$R_{\rm f}\;[\mathrm{kpc}]$",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_native_analysis_context(native_root: Path) -> dict:
    """Load low-cost native diagnostics without changing the formal likelihood."""
    native_root = Path(native_root)
    paths = {
        "flare_status": native_root
        / "native_flare_diagnostic"
        / "native_flare_diagnostic_status.json",
        "population_layers": native_root
        / "native_flare_diagnostic"
        / "native_flare_population_layers.csv",
        "mixture_status": native_root
        / "native_vertical_mixture_diagnostic"
        / "native_vertical_mixture_status.json",
        "age_status": native_root
        / "native_age_provenance_diagnostic"
        / "native_age_provenance_status.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        return {
            "complete": False,
            "missing_products": missing,
            "version_mismatches": [],
            "paths": {name: str(path) for name, path in paths.items()},
        }
    flare_status = _read_json(paths["flare_status"])
    mixture_status = _read_json(paths["mixture_status"])
    age_status = _read_json(paths["age_status"])
    expected_versions = {
        "flare_status": _EXPECTED_FLARE_CONTEXT_VERSION,
        "mixture_status": _EXPECTED_MIXTURE_CONTEXT_VERSION,
        "age_status": _EXPECTED_AGE_CONTEXT_VERSION,
    }
    observed = {
        "flare_status": flare_status.get("version"),
        "mixture_status": mixture_status.get("version"),
        "age_status": age_status.get("version"),
    }
    mismatches = [
        f"{name}: expected {expected_versions[name]}, found {observed[name]}"
        for name in expected_versions
        if observed[name] != expected_versions[name]
    ]
    if mismatches:
        return {
            "complete": False,
            "missing_products": [],
            "version_mismatches": mismatches,
            "paths": {name: str(path) for name, path in paths.items()},
        }
    if bool(age_status.get("gw_age_measurement", True)):
        raise ValueError("Native age provenance product is incorrectly marked as GW age inference.")
    if bool(age_status.get("formal_likelihood_changed", True)):
        raise ValueError("Native age provenance product unexpectedly changed the formal likelihood.")
    return {
        "complete": True,
        "missing_products": [],
        "version_mismatches": [],
        "paths": {name: str(path) for name, path in paths.items()},
        "flare_status": flare_status,
        "population_layers": pd.read_csv(paths["population_layers"]),
        "mixture_status": mixture_status,
        "age_status": age_status,
    }


def _height_curve(h0, Rf, R):
    return float(h0) * np.exp(
        np.clip((np.asarray(R, dtype=float) - NATIVE_REFERENCE_RADIUS_KPC) / float(Rf), -50.0, 50.0)
    )


def _remove_legacy_native_output_aliases(outdir: Path) -> None:
    """Remove byte-for-byte compatibility aliases retained by versions <= v4."""
    for filename in _LEGACY_NATIVE_OUTPUT_ALIASES:
        (Path(outdir) / filename).unlink(missing_ok=True)


def require_native_case(cfg):
    if inference_case(cfg) != "native":
        raise ValueError("Native morphology analysis requires publication.case: native.")
    if requested_models(cfg) != [NATIVE_RECOVERY_MODEL]:
        raise ValueError("Native morphology analysis requires the single 8-D native model.")
    mode = str((cfg.get("catalogue", {}) or {}).get("spatial_mode", "")).lower()
    if mode not in {"preserve_input", "native", "native_input"}:
        raise ValueError("Native morphology analysis must preserve the original catalogue Z.")


def _coordinates(table):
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
    raise KeyError("Native catalogue requires original R/phi/Z or xGx/yGx/zGx columns.")


def _source_z_digest(table) -> str:
    _, _, z = _coordinates(table)
    digest = hashlib.sha256()
    if "source_id" in table:
        ids = table["source_id"].astype(str).to_numpy()
        for source_id, value in zip(ids, z):
            digest.update(source_id.encode("utf-8"))
            digest.update(np.float64(value).tobytes())
    else:
        digest.update(np.ascontiguousarray(z, dtype=np.float64).tobytes())
    return digest.hexdigest()


def native_input_integrity(parent, embedded) -> dict:
    if "source_id" not in parent or "source_id" not in embedded:
        raise KeyError("Native integrity validation requires persistent source_id values.")
    reference = parent[["source_id"]].copy()
    _, _, reference_z = _coordinates(parent)
    reference["reference_Z_kpc"] = reference_z
    candidate = embedded[["source_id", "Z_kpc"]].copy()
    joined = reference.merge(candidate, on="source_id", how="outer", validate="one_to_one")
    complete = bool(len(joined) == len(reference) == len(candidate))
    delta = joined["Z_kpc"].to_numpy(dtype=float) - joined[
        "reference_Z_kpc"
    ].to_numpy(dtype=float)
    finite = np.isfinite(delta)
    exact = bool(complete and finite.all() and np.array_equal(delta, np.zeros_like(delta)))
    return {
        "version": NATIVE_ANALYSIS_VERSION,
        "parent_source_count": int(len(parent)),
        "embedded_source_count": int(len(embedded)),
        "source_join_complete": complete,
        "original_Z_preserved_exactly": exact,
        "maximum_absolute_Z_change_kpc": float(np.max(np.abs(delta[finite]))) if finite.any() else None,
        "parent_source_Z_sha256": _source_z_digest(parent),
        "age_used_in_native_likelihood": False,
    }


def _native_bins(cfg):
    native = cfg.get("native_recovery", {}) or {}
    edges = np.asarray(
        native.get("truth_radial_bins_kpc", [7.4, 8.9, 10.4, 11.9, 13.4, 14.9, 16.0]),
        dtype=float,
    )
    if edges.ndim != 1 or len(edges) < 3 or not np.all(np.diff(edges) > 0.0):
        raise ValueError("native_recovery.truth_radial_bins_kpc must be increasing.")
    return edges


def _native_plot_radial_contract(cfg) -> dict:
    """Define and validate the common radial interval used by every curve.

    The formal likelihood and the descriptive outer-disk projection are fitted
    on different source sets.  A shared display grid makes their *predictions*
    comparable without implying that their fitting domains or estimands are
    identical.
    """
    edges = _native_bins(cfg)
    display_low = float(edges[0])
    display_high = float(edges[-1])
    formal = radial_analysis_domain(cfg)
    formal_low = float(formal["R_min_kpc"])
    formal_high = float(formal["R_max_kpc"])
    if formal["enabled"] and (
        display_low < formal_low - 1.0e-12
        or display_high > formal_high + 1.0e-12
    ):
        raise ValueError(
            "The native plot radial interval must lie inside the common formal "
            "radial domain."
        )
    return {
        "display_interval_kpc": [display_low, display_high],
        "display_upper_bound": "exclusive",
        "all_figure_curves_share_display_grid": True,
        "formal_likelihood_fit_interval_kpc": [formal_low, formal_high],
        "formal_likelihood_upper_bound": formal["upper_bound"],
        "descriptive_projection_fit_interval_kpc": [display_low, display_high],
        "descriptive_projection_upper_bound": "exclusive",
        "fit_intervals_identical": bool(
            np.isclose(display_low, formal_low)
            and np.isclose(display_high, formal_high)
        ),
        "interpretation": (
            "Every curve is evaluated on the same outer-disk display grid. "
            "The formal posterior/effective reference remains fitted on the "
            "formal likelihood domain, while the descriptive projection is "
            "fitted to the outer-disk bins; equal display support does not make "
            "the two estimands identical."
        ),
    }


def native_parent_truth(parent, cfg) -> pd.DataFrame:
    """Measure age-blind binned m=1 morphology directly from original Z."""
    parent = restrict_radial_analysis(parent, cfg, population="intrinsic")
    R, phi, Z = _coordinates(parent)
    edges = _native_bins(cfg)
    minimum = int((cfg.get("native_recovery", {}) or {}).get("minimum_bin_count", 50))
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        use = (
            np.isfinite(R)
            & np.isfinite(phi)
            & np.isfinite(Z)
            & (R >= low)
            & (R < high)
        )
        count = int(np.count_nonzero(use))
        if count < minimum:
            continue
        design = np.column_stack(
            (np.ones(count), np.cos(phi[use]), np.sin(phi[use]))
        )
        coefficient, *_ = np.linalg.lstsq(design, Z[use], rcond=None)
        z0, cos_coefficient, sin_coefficient = coefficient
        fitted = design @ coefficient
        residual = Z[use] - fitted
        amplitude = float(np.hypot(cos_coefficient, sin_coefficient))
        # a cos(phi)+b sin(phi) = A sin(phi-phase), hence phase=atan2(-a,b).
        phase = float(np.arctan2(-cos_coefficient, sin_coefficient))
        height = float(np.median(np.abs(residual - np.median(residual))) / _SECH2_MAD_FACTOR)
        rows.append(
            {
                "R_low_kpc": float(low),
                "R_high_kpc": float(high),
                "R_kpc": float(np.median(R[use])),
                "n_parent": count,
                "z0_kpc": float(z0),
                "a1_cos_kpc": float(cos_coefficient),
                "b1_sin_kpc": float(sin_coefficient),
                "warp_amplitude_kpc": amplitude,
                "warp_phase_rad": phase,
                "warp_phase_deg": float(np.degrees(phase)),
                "scale_height_kpc": height,
            }
        )
    result = pd.DataFrame(rows)
    if len(result) < 3:
        raise ValueError("Too few supported radial bins for native morphology recovery.")
    return result


def _fit_native_parent_model(truth: pd.DataFrame) -> np.ndarray:
    R = truth["R_kpc"].to_numpy(dtype=float)
    amplitude = truth["warp_amplitude_kpc"].to_numpy(dtype=float)
    phase = np.unwrap(truth["warp_phase_rad"].to_numpy(dtype=float))
    height = np.maximum(truth["scale_height_kpc"].to_numpy(dtype=float), 0.03)
    z0 = truth["z0_kpc"].to_numpy(dtype=float)
    count_weight = np.sqrt(truth["n_parent"].to_numpy(dtype=float) / truth["n_parent"].max())

    phase_slope, phase_intercept = np.polyfit(R - NATIVE_REFERENCE_RADIUS_KPC, phase, 1)
    log_height_slope, log_height_intercept = np.polyfit(
        R - NATIVE_REFERENCE_RADIUS_KPC, np.log(height), 1
    )
    initial = np.asarray(
        [
            np.clip(np.median(z0), -0.9, 0.9),
            np.clip(np.nanmax(amplitude), 0.05, 7.5),
            7.5,
            1.2,
            ((phase_intercept + np.pi) % (2.0 * np.pi)) - np.pi,
            np.clip(phase_slope, BOUNDS[NATIVE_RECOVERY_MODEL][5][0] * 0.9, BOUNDS[NATIVE_RECOVERY_MODEL][5][1] * 0.9),
            np.clip(np.exp(log_height_intercept), 0.04, 4.5),
            np.clip(1.0 / max(log_height_slope, 1.0 / 35.0), 1.1, 39.0),
        ]
    )
    lower = np.asarray([bound[0] for bound in BOUNDS[NATIVE_RECOVERY_MODEL]])
    upper = np.asarray([bound[1] for bound in BOUNDS[NATIVE_RECOVERY_MODEL]])

    def residual(theta):
        model_amplitude, model_phase, model_height = native_twisted_components(theta, R)
        phase_delta = np.angle(np.exp(1j * (model_phase - phase)))
        phase_weight = np.clip(amplitude / 0.15, 0.0, 1.0)
        return np.r_[
            count_weight * (theta[0] - z0) / 0.08,
            count_weight * (model_amplitude - amplitude) / 0.12,
            count_weight * phase_weight * phase_delta / 0.25,
            count_weight * (np.log(model_height) - np.log(height)) / 0.18,
        ]

    fit = least_squares(residual, initial, bounds=(lower, upper), max_nfev=5000)
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise RuntimeError(f"Native parent 8-D descriptive fit failed: {fit.message}")
    return fit.x


def _weighted_quantile(values, weights, probabilities):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    use = np.isfinite(values) & np.isfinite(weights) & (weights >= 0.0)
    values, weights = values[use], weights[use]
    order = np.argsort(values, kind="mergesort")
    values, weights = values[order], weights[order]
    cdf = (np.cumsum(weights) - 0.5 * weights) / np.sum(weights)
    return np.interp(probabilities, cdf, values, left=values[0], right=values[-1])


def _posterior_curves(samples, R):
    names = parameter_names(NATIVE_RECOVERY_MODEL)
    draws = samples[names].to_numpy(dtype=float)
    logwt = samples["logwt"].to_numpy(dtype=float)
    weights = np.exp(logwt - np.nanmax(logwt))
    weights /= np.sum(weights)
    amplitude, phase, height = [], [], []
    for theta in draws:
        a, p, h = native_twisted_components(theta, R)
        amplitude.append(a)
        phase.append(p)
        height.append(h)
    probability = np.asarray([0.025, 0.16, 0.5, 0.84, 0.975])
    output = {}
    for name, array in (
        ("amplitude", np.asarray(amplitude)),
        ("height", np.asarray(height)),
    ):
        output[name] = np.column_stack(
            [_weighted_quantile(array[:, index], weights, probability) for index in range(len(R))]
        )
    phase = np.asarray(phase)
    phase_quantiles = []
    for index in range(len(R)):
        column = phase[:, index]
        center = np.angle(np.sum(weights * np.exp(1j * column)))
        unwrapped = center + np.angle(np.exp(1j * (column - center)))
        phase_quantiles.append(_weighted_quantile(unwrapped, weights, probability))
    output["phase"] = np.column_stack(phase_quantiles)
    output["weights"] = weights
    return output


@paper_plot
def _write_native_marginals(samples, effective_reference, outfile):
    """Plot formal marginals without overlaying an incompatible MAD projection."""
    names = parameter_names(NATIVE_RECOVERY_MODEL)
    joint_reference = set(names).issubset(effective_reference)
    reference_colour = _TRUTH_COLOUR if joint_reference else _EFFECTIVE_REFERENCE_COLOUR
    reference_linestyle = "--" if joint_reference else "-."
    logwt = samples["logwt"].to_numpy(dtype=float)
    weights = np.exp(logwt - np.nanmax(logwt))
    weights /= np.sum(weights)
    fig, axes = plt.subplots(2, 4, figsize=(8.0, 4.8))
    for index, (axis, name) in enumerate(zip(axes.flat, names)):
        values = samples[name].to_numpy(dtype=float)
        q = _weighted_quantile(
            values,
            weights,
            [0.00135, 0.02275, 0.158655, 0.5, 0.841345, 0.97725, 0.99865],
        )
        references = [q[0], q[3], q[6]]
        if name in effective_reference:
            references.append(float(effective_reference[name]))
        low, high = min(references), max(references)
        pad = 0.06 * max(high - low, 1.0e-9)
        plot_range = (low - pad, high + pad)
        axis.axvspan(q[0], q[6], color=_CREDIBLE_95_COLOUR, alpha=0.48, zorder=0)
        axis.axvspan(q[1], q[5], color="#93c5fd", alpha=0.34, zorder=0)
        axis.axvspan(q[2], q[4], color=_CREDIBLE_68_COLOUR, alpha=0.26, zorder=0)
        density, edges = np.histogram(
            values,
            bins=45,
            range=plot_range,
            weights=weights,
            density=True,
        )
        axis.stairs(
            density,
            edges,
            fill=True,
            color=_POSTERIOR_COLOUR,
            alpha=0.16,
            linewidth=0.0,
            zorder=1,
        )
        axis.stairs(
            density,
            edges,
            fill=False,
            color=_POSTERIOR_COLOUR,
            linewidth=1.35,
            zorder=2,
        )
        axis.axvline(q[3], color="#111827", lw=1.15)
        if name in effective_reference:
            axis.axvline(
                float(effective_reference[name]),
                color=reference_colour,
                ls=reference_linestyle,
                lw=1.35,
            )
        axis.set_xlim(*plot_range)
        axis.set_xlabel(_NATIVE_PARAMETER_LABELS.get(name, rf"${name}$"), labelpad=5)
        axis.grid(alpha=0.15)
    handles = [
        Line2D([0], [0], color="#111827", lw=1.15, label="posterior median"),
    ]
    if effective_reference:
        handles.append(
            Line2D(
                [0],
                [0],
                color=reference_colour,
                ls=reference_linestyle,
                lw=1.35,
                label=(
                    "selection-corrected truth-coordinate joint mode (8 parameters)"
                    if joint_reference
                    else "selection-corrected truth-coordinate effective mode "
                    r"($h_0,R_{\rm f}$ only)"
                ),
            )
        )
    fig.tight_layout(h_pad=1.8)
    legend_above(
        fig,
        handles=handles,
        frameon=False,
        fontsize=9.5,
        ncol=1,
    )
    save_figure_pdf(fig, outfile)
    plt.close(fig)


@paper_plot
def _write_native_effective_comparison(
    truth,
    R,
    curves,
    descriptive_curves,
    context,
    outfile,
    radial_contract,
    phase_amplitude_min_kpc=_PHASE_AMPLITUDE_MIN_KPC,
):
    """Separate descriptive MAD morphology from effective sech2 inference."""
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.9), sharex=True)
    amplitude_axis, phase_axis, descriptive_axis, effective_axis = axes.flat

    amplitude = curves["amplitude"]
    amplitude_axis.fill_between(
        R,
        amplitude[0],
        amplitude[4],
        color=_CREDIBLE_95_COLOUR,
        alpha=0.82,
        label=r"95% credible ($2\sigma$)",
        zorder=1,
    )
    amplitude_axis.fill_between(
        R,
        amplitude[1],
        amplitude[3],
        color=_CREDIBLE_68_COLOUR,
        alpha=0.52,
        label=r"68% credible ($1\sigma$)",
        zorder=2,
    )
    amplitude_axis.plot(
        R,
        amplitude[2],
        color=_POSTERIOR_COLOUR,
        lw=1.6,
        label="selection-corrected effective posterior",
        zorder=3,
    )
    amplitude_axis.plot(
        R,
        descriptive_curves["amplitude"],
        "--",
        color=_TRUTH_COLOUR,
        lw=1.25,
        label="outer-disk descriptive reference",
        zorder=4,
    )
    amplitude_axis.scatter(
        truth["R_kpc"],
        truth["warp_amplitude_kpc"],
        facecolor="white",
        edgecolor=_TRUTH_COLOUR,
        linewidth=0.9,
        s=20,
        zorder=5,
        label="full-parent bins",
    )
    amplitude_axis.set_ylabel(r"$A(R)$ [kpc]")
    amplitude_axis.set_title("Warp amplitude")
    panel_label(amplitude_axis, "a")
    amplitude_axis.legend(frameon=False, fontsize=6.6, ncol=1, loc="upper left")

    phase = curves["phase"].copy()
    posterior_phase_support = amplitude[2] >= phase_amplitude_min_kpc
    supported_indices = np.flatnonzero(posterior_phase_support)
    phase_support_start = (
        float(R[supported_indices[0]]) if supported_indices.size else float(R[-1])
    )
    if phase_support_start > float(R[0]):
        phase_axis.axvspan(
            float(R[0]),
            phase_support_start,
            color="#e5e7eb",
            alpha=0.68,
            linewidth=0.0,
            zorder=0,
        )
    phase[:, ~posterior_phase_support] = np.nan
    descriptive_phase = np.asarray(descriptive_curves["phase"], dtype=float).copy()
    descriptive_phase[
        np.asarray(descriptive_curves["amplitude"]) < phase_amplitude_min_kpc
    ] = np.nan
    phase_axis.fill_between(
        R,
        phase[0],
        phase[4],
        color=_CREDIBLE_95_COLOUR,
        alpha=0.82,
        zorder=1,
    )
    phase_axis.fill_between(
        R,
        phase[1],
        phase[3],
        color=_CREDIBLE_68_COLOUR,
        alpha=0.52,
        zorder=2,
    )
    phase_axis.plot(R, phase[2], color=_POSTERIOR_COLOUR, lw=1.6, zorder=3)
    descriptive_phase[~posterior_phase_support] = np.nan
    phase_axis.plot(
        R,
        descriptive_phase,
        "--",
        color=_TRUTH_COLOUR,
        lw=1.25,
        zorder=4,
    )
    supported_truth = (
        (truth["warp_amplitude_kpc"] >= phase_amplitude_min_kpc)
        & (truth["R_kpc"] >= phase_support_start)
    )
    phase_axis.scatter(
        truth.loc[supported_truth, "R_kpc"],
        truth.loc[supported_truth, "warp_phase_rad"],
        facecolor="white",
        edgecolor=_TRUTH_COLOUR,
        linewidth=0.9,
        s=20,
        zorder=5,
    )
    phase_axis.set_ylabel(r"$\phi_{\rm w}(R)$ [rad]")
    phase_axis.set_title("Warp phase")
    panel_label(phase_axis, "b")

    role_styles = {
        "full_parent": ("#111827", "full parent"),
        "snr_detected_truth": ("#d97706", "SNR detected"),
        "quality_selected_truth": ("#2563eb", "quality selected"),
    }
    if context["complete"]:
        layers = context["population_layers"]
        for role, (colour, label) in role_styles.items():
            rows = layers.loc[layers["sample_role"] == role].sort_values("R_kpc")
            descriptive_axis.plot(
                rows["R_kpc"],
                rows["scale_height_kpc"],
                marker="o",
                ms=3.8,
                lw=1.25,
                color=colour,
                label=label,
            )
    else:
        descriptive_axis.plot(
            truth["R_kpc"],
            truth["scale_height_kpc"],
            marker="o",
            ms=3.8,
            lw=1.25,
            color="#111827",
            label="full parent",
        )
        descriptive_axis.text(
            0.03,
            0.95,
            "context diagnostics unavailable",
            transform=descriptive_axis.transAxes,
            va="top",
            fontsize=7,
            color="#991b1b",
        )
    descriptive_axis.set_ylabel(r"$h_{z,\rm desc}^{\rm MAD}(R)$ [kpc]")
    descriptive_axis.set_title(
        "Selection imprint on descriptive\nvertical thickness"
    )
    panel_label(descriptive_axis, "c")
    descriptive_axis.legend(frameon=False, fontsize=7.2, loc="upper left")
    descriptive_axis.text(
        0.98,
        0.04,
        "truth coordinates\nnot the formal inference target",
        transform=descriptive_axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        color="#374151",
    )

    height = curves["height"]
    effective_axis.fill_between(
        R,
        height[0],
        height[4],
        color=_CREDIBLE_95_COLOUR,
        alpha=0.82,
        label=r"95% credible ($2\sigma$)",
        zorder=1,
    )
    effective_axis.fill_between(
        R,
        height[1],
        height[3],
        color=_CREDIBLE_68_COLOUR,
        alpha=0.52,
        label=r"68% credible ($1\sigma$)",
        zorder=2,
    )
    effective_axis.plot(
        R,
        height[2],
        color=_POSTERIOR_COLOUR,
        lw=1.6,
        label="formal posterior median",
        zorder=3,
    )
    if context["complete"] and context.get("flare_status"):
        flare = context["flare_status"]["flare_parameters"]
        selection_curve = _height_curve(
            flare["h0"]["truth_selection_corrected_coordinate_mode"],
            flare["Rf"]["truth_selection_corrected_coordinate_mode"],
            R,
        )
        effective_axis.plot(
            R,
            selection_curve,
            "-.",
            color=_EFFECTIVE_REFERENCE_COLOUR,
            lw=1.35,
            label="selection-corrected truth-coordinate effective mode",
            zorder=4,
        )
    effective_axis.set_ylabel(r"$h_{z,\rm eff}(R)$ [kpc]")
    effective_axis.set_title(r"Effective single-$\mathrm{sech}^2$ flare")
    panel_label(effective_axis, "d")
    effective_axis.legend(frameon=False, fontsize=6.9, loc="upper left")
    effective_axis.text(
        0.98,
        0.04,
        "age-marginalized\nselection-conditioned",
        transform=effective_axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#374151",
    )

    for axis in axes.flat:
        axis.grid(alpha=0.17)
        axis.set_xlim(*radial_contract["display_interval_kpc"])
    descriptive_axis.set_xlabel("Galactocentric $R$ [kpc]")
    effective_axis.set_xlabel("Galactocentric $R$ [kpc]")
    fig.tight_layout(h_pad=1.6, w_pad=1.5, pad=0.8)
    save_figure_pdf(fig, outfile)
    plt.close(fig)


def make_native_recovery_analysis(parent, embedded, detected, cfg, outdir, nested_dir):
    require_native_case(cfg)
    outdir, nested_dir = Path(outdir), Path(nested_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    _remove_legacy_native_output_aliases(outdir)
    integrity = native_input_integrity(parent, embedded)
    (outdir / "native_input_integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    if not integrity["original_Z_preserved_exactly"]:
        raise RuntimeError("Native input Z changed before detector simulation.")

    truth = native_parent_truth(parent, cfg)
    truth["semantic_role"] = "full_parent_truth_coordinate_descriptive_summary"
    truth.to_csv(outdir / "native_parent_descriptive_binned.csv", index=False)
    truth_theta = _fit_native_parent_model(truth)
    descriptive_fit = pd.DataFrame(
        {
            "parameter": parameter_names(NATIVE_RECOVERY_MODEL),
            "parent_descriptive_projection": truth_theta,
            "semantic_role": "descriptive_projection_not_closure_truth",
        }
    )
    descriptive_fit.to_csv(outdir / "native_parent_descriptive_fit.csv", index=False)

    samples_path = nested_dir / f"nested_samples_{NATIVE_RECOVERY_MODEL}.csv"
    summary_path = nested_dir / f"nested_summary_{NATIVE_RECOVERY_MODEL}.json"
    if not samples_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Run and combine the native nested recovery before native_analysis.")
    samples = pd.read_csv(samples_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    context = _load_native_analysis_context(outdir.parent)
    analysis_cfg = (cfg.get("native_recovery", {}) or {}).get(
        "analysis_context", {}
    ) or {}
    phase_amplitude_min_kpc = float(
        analysis_cfg.get("phase_amplitude_min_kpc", _PHASE_AMPLITUDE_MIN_KPC)
    )
    if not np.isfinite(phase_amplitude_min_kpc) or phase_amplitude_min_kpc < 0.0:
        raise ValueError("native_recovery.analysis_context.phase_amplitude_min_kpc is invalid.")
    radial_contract = _native_plot_radial_contract(cfg)
    display_low, display_high = radial_contract["display_interval_kpc"]
    # The upper bound is exclusive in both the formal likelihood and the
    # descriptive bins.  Do not add an artificial R=R_max endpoint to plots or
    # exported curve tables.
    R = np.linspace(display_low, display_high, 240, endpoint=False)
    curves = _posterior_curves(samples, R)
    truth_amplitude, truth_phase, truth_height = native_twisted_components(truth_theta, R)
    descriptive_curves = {
        "amplitude": truth_amplitude,
        "phase": truth_phase,
        "height": truth_height,
    }

    table = pd.DataFrame(
        {
            "R_kpc": R,
            "parent_descriptive_amplitude_kpc": truth_amplitude,
            "parent_descriptive_phase_rad": truth_phase,
            "parent_descriptive_phase_deg": np.degrees(truth_phase),
            "parent_descriptive_mad_height_kpc": truth_height,
            "display_R_min_kpc": display_low,
            "display_R_max_exclusive_kpc": display_high,
        }
    )
    labels = ("q2p5", "q16", "median", "q84", "q97p5")
    for name, values in curves.items():
        if name == "weights":
            continue
        for label, row in zip(labels, values):
            table[f"posterior_{name}_{label}"] = row
    phase_display_support = curves["amplitude"][2] >= phase_amplitude_min_kpc
    table["phase_display_supported"] = phase_display_support
    effective_reference = {}
    if context["complete"]:
        flare_parameters = context["flare_status"]["flare_parameters"]
        effective_reference = {
            "h0": float(
                flare_parameters["h0"]["truth_selection_corrected_coordinate_mode"]
            ),
            "Rf": float(
                flare_parameters["Rf"]["truth_selection_corrected_coordinate_mode"]
            ),
        }
        table["full_parent_single_sech2_likelihood_height_kpc"] = _height_curve(
            flare_parameters["h0"]["full_parent_likelihood_coordinate_mode"],
            flare_parameters["Rf"]["full_parent_likelihood_coordinate_mode"],
            R,
        )
        table["selection_corrected_truth_coordinate_height_kpc"] = _height_curve(
            effective_reference["h0"], effective_reference["Rf"], R
        )
    table["vertical_posterior_semantics"] = (
        "selection_conditioned_age_marginalized_single_sech2_effective_scale"
    )
    table.to_csv(outdir / "native_effective_morphology_curves.csv", index=False)

    comparison_path = outdir / "native_effective_morphology_comparison.pdf"
    _write_native_effective_comparison(
        truth,
        R,
        curves,
        descriptive_curves,
        context,
        comparison_path,
        radial_contract,
        phase_amplitude_min_kpc=phase_amplitude_min_kpc,
    )
    marginal_path = outdir / "native_effective_parameter_marginals.pdf"
    _write_native_marginals(samples, effective_reference, marginal_path)

    quality_count = int(
        np.count_nonzero(information_quality_mask(detected, cfg, require_columns=True))
    )
    names = parameter_names(NATIVE_RECOVERY_MODEL)
    logwt = samples["logwt"].to_numpy(dtype=float)
    posterior_weights = np.exp(logwt - np.nanmax(logwt))
    posterior_weights /= np.sum(posterior_weights)
    posterior_median = {
        name: float(
            _weighted_quantile(
                samples[name].to_numpy(dtype=float), posterior_weights, [0.5]
            )[0]
        )
        for name in names
    }
    context_counts = {}
    age_status = {}
    mixture_status = {}
    flare_status = {}
    if context["complete"]:
        flare_status = context["flare_status"]
        age_status = context["age_status"]
        mixture_status = context["mixture_status"]
        context_counts = flare_status.get("counts", {})
    status = {
        "version": NATIVE_ANALYSIS_VERSION,
        "scientific_name": "Native simulated-population effective morphology stress test",
        "inference_case": "native",
        "model": NATIVE_RECOVERY_MODEL,
        "model_dimension": 8,
        "native_input_integrity_pass": bool(integrity["original_Z_preserved_exactly"]),
        "context_diagnostics_complete": bool(context["complete"]),
        "context_required_for_publication": bool(
            analysis_cfg.get("require_diagnostics_for_publication", True)
        ),
        "phase_amplitude_min_kpc": phase_amplitude_min_kpc,
        "phase_display_support_min_R_kpc": (
            float(R[np.flatnonzero(phase_display_support)[0]])
            if np.any(phase_display_support)
            else None
        ),
        "phase_display_support_definition": (
            "posterior median warp amplitude >= phase_amplitude_min_kpc"
        ),
        "phase_threshold_annotation_policy": (
            "caption only; the unsupported interval remains grey but the fixed "
            "threshold is not repeated inside the plotting area"
        ),
        "marginal_reference_policy": (
            "formal posterior median for all parameters; selection-corrected "
            "truth-coordinate effective mode only for h0 and Rf; no descriptive "
            "MAD projection is overlaid"
        ),
        "descriptive_vertical_panel_role": (
            "truth-coordinate selection-imprint diagnostic, not the formal "
            "inference target"
        ),
        "figure_title_policy": (
            "no internal figure-level title or radial-domain subtitle; these "
            "definitions belong in the manuscript caption"
        ),
        "panel_d_reference_policy": (
            "formal posterior and selection-corrected truth-coordinate effective "
            "mode only; the full-parent single-sech2 mode remains in exported "
            "diagnostics but is not overlaid"
        ),
        "radial_plot_contract": radial_contract,
        "context_missing_products": context["missing_products"],
        "context_version_mismatches": context["version_mismatches"],
        "age_diagnostic_present": bool(context["complete"]),
        "age_used_in_likelihood": False,
        "gw_age_measurement": False,
        "formal_likelihood_changed_by_context_diagnostics": False,
        "evidence_comparison_performed": False,
        "selection_corrected": bool(summary.get("selection_used_in_likelihood", False)),
        "nested_scientific_valid": bool(summary.get("scientific_valid", False)),
        "quality_selected_catalogue_sources": quality_count,
        "quality_selected_formal_radial_domain_sources": context_counts.get(
            "quality_selected_in_formal_payload"
        ),
        "quality_selected_descriptive_outer_domain_sources": context_counts.get(
            "quality_selected_in_descriptive_truth_bins"
        ),
        "full_parent_descriptive_outer_domain_sources": context_counts.get(
            "full_parent_in_descriptive_truth_bins", int(truth["n_parent"].sum())
        ),
        "vertical_parameter_semantics": (
            "selection-conditioned age-marginalized single-sech2 effective scale"
        ),
        "parent_descriptive_scale_semantics": (
            "robust MAD scale after local m=1 subtraction"
        ),
        "like_for_like_vertical_reference": (
            "selection-corrected truth-coordinate single-sech2 likelihood mode"
            if context["complete"]
            else None
        ),
        "effective_vertical_reference": effective_reference,
        "formal_posterior_median": posterior_median,
        "quality_selected_age_hot_probability_spearman_rho": (
            age_status.get("age_association", {})
            .get("quality_selected_truth", {})
            .get("spearman_rho_age_vs_hot_probability")
        ),
        "quality_selected_age_mixing_tail_attenuation_fraction": (
            age_status.get("tail_gain_summary", {})
            .get("quality_selected_truth", {})
            .get("age_stratification_attenuation_fraction")
        ),
        "age_dependent_warp_supported": (
            bool(age_status.get("quality_selected_age_dependent_warp_material"))
            if context["complete"]
            else None
        ),
        "vertical_mixture_assessment": mixture_status.get("assessment"),
        "two_component_thin_thick_identified": (
            bool(mixture_status.get("all_roles_two_component_identifiable"))
            if context["complete"]
            else None
        ),
        "global_two_sigma_gate_applied": False,
        "products": {
            "morphology_figure": "native_effective_morphology_comparison.pdf",
            "marginal_figure": "native_effective_parameter_marginals.pdf",
            "descriptive_bins": "native_parent_descriptive_binned.csv",
            "descriptive_projection": "native_parent_descriptive_fit.csv",
            "effective_curves": "native_effective_morphology_curves.csv",
        },
        "interpretation": (
            "The warp panels compare the formal posterior with full-parent descriptive "
            "morphology on one common outer-disk display grid; their fitting domains are "
            "reported separately and are not asserted to be identical. The flare posterior "
            "is a selection-conditioned, age-marginalized "
            "effective single-component scale and is compared like-for-like with the "
            "selection-corrected truth-coordinate likelihood mode, not with the parent MAD "
            "scale. This is not Milky Way truth, an injected-parameter closure test, a GW "
            "stellar-age measurement, or a chemical thin/thick-disk identification."
        ),
    }
    (outdir / "native_recovery_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status
