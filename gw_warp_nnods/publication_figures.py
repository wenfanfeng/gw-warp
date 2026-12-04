"""Portable, table-only manuscript figures and conditional-precision summaries.

The cluster assembler supplies audited small tables to this module. Redrawing
them never evaluates a likelihood, changes a scientific gate, or reconstructs
posterior data from an image. A partial public snapshot is explicitly reported
as partial; it cannot authorize scientific calculations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from .figure_style import PAPER_FIGURE_STYLE, legend_inside, panel_label, paper_plot
from .coordinates import normalise_sun_position, sun_position_from_config
from .likelihood import native_twisted_components, parameter_names
from .plots import (
    EVIDENCE_DECISION_COMPONENT_COLUMNS,
    INJECTED_TRUTH_COLOUR,
    POSTERIOR_CREDIBLE_68_COLOUR,
    POSTERIOR_CREDIBLE_95_COLOUR,
    POSTERIOR_MEDIAN_COLOUR,
    SUPPLEMENT_EVIDENCE_LABELS,
    _controlled_warp_amplitude,
    _weighted_quantile_matrix,
    plot_controlled_recovery_curves,
)
from .publication_layout import CURRENT_LAYOUT_VERSION, FIGURE_ORDER, PUBLICATION_LAYOUT_VERSION, display_order
from .quality import information_quality_config, information_quality_mask
from .utils import save_figure_pdf

PUBLICATION_FIGURE_VERSION = "warp-focused-three-main-source-data-v16-amplitude-sigma68"
BLUE = POSTERIOR_MEDIAN_COLOUR
ORANGE = "#d97706"
RED = INJECTED_TRUTH_COLOUR
STYLE = PAPER_FIGURE_STYLE
PRIMARY_RECONSTRUCTION_RMAX_KPC = 14.9
TRACER_OVERVIEW_CAPTION = (
    "DWDs as Galactic warp tracers, using the controlled tracer catalogue. "
    "Galactic-center polar maps a/b use 0.5-kpc by 10-degree display cells "
    "(32 radial by 36 azimuth bins). Azimuth increases counterclockwise from +X; "
    "the Sun is marked at R=8.178 kpc, phi=180 degrees. The center marks the GC. "
    "Colors give the number of sources per display cell, with one shared logarithmic "
    "color scale and colorbar for a/b, not surface density: cell area increases with R. "
    "Panel a uses simulated true R/phi, "
    "whereas b uses observed R_obs/phi_obs. Panels c/d use the broader true-radius bins "
    "[0,4,6,8,10,12,15,16] kpc. In d, coverage is recomputed on a separate grid of "
    "12 azimuth sectors, each 30 degrees wide: the plotted fraction is the number of "
    "sectors containing at least eight quality-selected sources divided by 12. "
    "This statistic does not count colored pixels in b. The only horizontal reference "
    "is the gray dashed line at 50% coverage. This line is not a recovery gate. "
    "Points summarize broad radial bins; their connecting line "
    "is a visual guide, and its 50% crossing is not a measured radial boundary. "
    "Hatching marks the separately configured R >= 14.9 kpc reporting interval. "
    "The latent domain is 0 <= R < 16 kpc, not an observed-radius selection cut. "
    "Coverage is a geometry diagnostic; retention is not alpha(Theta)."
)

# Each PDF is one display item. Separate IDs avoid ambiguous ED1a/ED1b files.
ARCHIVED_FIGURES = (
    ("asimov/asimov_M3_parameter_closure.pdf", "ExtendedData/ED_Figure2_Asimov_parameter_closure.pdf",
     "Asimov hierarchical closure; individual parameter intervals, not frequentist coverage."),
    ("noisy/noisy_M3_posterior_marginals.pdf", "ExtendedData/ED_Figure4_noisy_M3_marginals.pdf",
     "Six controlled posterior marginals for one noisy measurement realization."),
    ("noisy/noisy_M3_joint_posteriors.pdf", "ExtendedData/ED_Figure5_noisy_M3_joint_posteriors.pdf",
     "Weighted joint posterior regions; correlated parameters need not imply poorly constrained curves."),
    ("native/native_effective_parameter_marginals.pdf", "ExtendedData/ED_Figure6_native_parameter_marginals.pdf",
     "Eight effective parameters; orange conditional reference only for h0 and Rf. A nonzero twist median alone is not a detection."),
    ("quality/localization_metrics.pdf", "ExtendedData/ED_Figure1_source_quality_and_network.pdf",
     "Fisher source-to-source information diagnostics for the same LISA-detected sources. Blue ratio curves/bands summarize the median and central 68% source-to-source scatter, not a morphology posterior. Panel e shows the distance-error CDF: weak denotes sigma_D/D >= 1 and the dotted line marks the distance cut sigma_D/D < 0.3. Panel f compares three distance-only cuts with the hatched All cuts bars, which apply the complete measurement-quality requirements separately to each detector's Fisher estimates: |fdot|/sigma_fdot > 3, sigma_D/D < 0.3, no clipped Fisher eigenmodes and derivative-step convergence. All fractions use the same paired denominator, before quality cuts, not separate detector-selected samples. Network is LISA--TianQin--Taiji; this is not a comparison of morphology posteriors."),
)


def _bool(values):
    return pd.Series(values).astype(str).str.lower().isin(("true", "1", "1.0")).to_numpy()


def _save(fig, path):
    save_figure_pdf(fig, path, dpi=300)
    plt.close(fig)


def _panel(ax, label):
    return panel_label(ax, label)


def _curve(table, prefix):
    columns = [f"{prefix}_{q}" for q in ("q2p5", "q16", "median", "q84", "q97p5")]
    values = table[columns].to_numpy(float).T
    if not np.all(np.isfinite(values)) or np.any(np.diff(values, axis=0) < 0):
        raise ValueError(f"Invalid or unordered posterior quantiles: {prefix}")
    return values


def _bands(ax, R, values, *, labels=False):
    ax.fill_between(R, values[0], values[4], color=POSTERIOR_CREDIBLE_95_COLOUR,
                    label="95% credible" if labels else None)
    ax.fill_between(R, values[1], values[3], color=POSTERIOR_CREDIBLE_68_COLOUR,
                    alpha=0.55, label="68% credible" if labels else None)
    ax.plot(R, values[2], color=BLUE, lw=1.5,
            label="selection-corrected median" if labels else None)


def tracer_source_tables(parent, detected, cfg):
    """Exact binned map/count data; no plotting subsample is used for counts.

    Parent, retention and coverage use simulated true coordinates. The selected
    sky-plane map uses observed R/phi. Retention is a descriptive finite-mock
    fraction and must not be labelled alpha(Theta).
    """
    domain = (cfg.get("analysis", {}) or {}).get("radial_domain", {}) or {}
    rmax = float(domain.get("R_max_kpc", 16.0))
    recovery = (cfg.get("paper", {}) or {}).get("recovery", {}) or {}
    support = float(recovery.get("support_boundary_kpc", 14.9))
    R_edges = np.asarray(recovery.get("network_gain_R_edges_kpc", [0, 4, 6, 8, 10, 12, 15, 16]), float)
    # Keep the audited radial bins. Inserting 14.9 next to the existing 15-kpc
    # edge would create a tiny artificial bin and distort coverage diagnostics.
    R_edges = np.unique(np.r_[R_edges[(R_edges >= 0) & (R_edges <= rmax)], 0, rmax])
    phi_bins = int(recovery.get("phi_bins", 12))
    min_count = int(recovery.get("min_count_cell", 8))
    pR = parent["R_kpc"].to_numpy(float)
    pphi = parent["phi_rad"].to_numpy(float)
    rcol = "R_true_kpc" if "R_true_kpc" in detected else "R_kpc"
    phicol = "phi_true_rad" if "phi_true_rad" in detected else "phi_rad"
    dR = detected[rcol].to_numpy(float)
    dphi = detected[phicol].to_numpy(float)
    parent_domain = np.isfinite(pR) & np.isfinite(pphi) & (pR >= 0) & (pR < rmax)
    detected_domain = np.isfinite(dR) & np.isfinite(dphi) & (dR >= 0) & (dR < rmax)
    if "detected_Network" in detected:
        detected_domain &= _bool(detected.detected_Network)
    quality = information_quality_mask(detected, cfg, require_columns=True) & detected_domain
    oR = detected["R_observed_kpc"].to_numpy(float)
    ophi = detected["phi_observed_rad"].to_numpy(float)
    map_R = np.linspace(0, rmax, 33)
    map_phi = np.linspace(-180, 180, 37)
    maps = []
    for role, rr, pp in (
        ("parent_truth", pR[parent_domain], pphi[parent_domain]),
        ("quality_selected_observed", oR[quality], ophi[quality]),
    ):
        angle = np.degrees(np.angle(np.exp(1j * pp)))
        count, _, _ = np.histogram2d(rr, angle, bins=(map_R, map_phi))
        for i in range(len(map_R) - 1):
            for j in range(len(map_phi) - 1):
                maps.append({"sample_role": role, "R_low_kpc": map_R[i],
                             "R_high_kpc": map_R[i+1], "phi_low_deg": map_phi[j],
                             "phi_high_deg": map_phi[j+1], "count": int(count[i, j])})
    radial, coverage = [], []
    for low, high in zip(R_edges[:-1], R_edges[1:]):
        pmask = parent_domain & (pR >= low) & (pR < high)
        dmask = detected_domain & (dR >= low) & (dR < high)
        qmask = quality & dmask
        pn, dn, qn = int(pmask.sum()), int(dmask.sum()), int(qmask.sum())
        radial.append({"R_low_kpc": low, "R_high_kpc": high,
                       "R_center_kpc": (low+high)/2, "parent_count": pn,
                       "detected_catalogue_count": dn, "quality_count": qn,
                       "retention_fraction": qn/pn if pn else np.nan})
        counts, _ = np.histogram(np.mod(dphi[qmask], 2*np.pi), bins=np.linspace(0, 2*np.pi, phi_bins+1))
        coverage.append({"R_center_kpc": (low+high)/2, "R_low_kpc": low,
                         "R_high_kpc": high, "supported_phi_fraction": float(np.mean(counts >= min_count)),
                         "phi_bins": phi_bins, "minimum_sources_per_phi_bin": min_count})
    summary = {"parent_sources_in_latent_domain": int(parent_domain.sum()),
               "detected_catalogue_sources_in_latent_domain": int(detected_domain.sum()),
               "quality_sources_in_latent_domain": int(quality.sum()),
               "observed_map_sources_inside_display": int(sum(row["count"] for row in maps if row["sample_role"] == "quality_selected_observed")),
               "observer_position_kpc": sun_position_from_config(cfg).tolist(),
               "azimuth_definition": "atan2(Y,X), wrapped to [0,2*pi); increases from +X toward +Y",
               "support_boundary_kpc": support, "latent_R_max_exclusive_kpc": rmax,
               "retention_semantics": "finite-mock quality count divided by parent count in true-radius bins; not alpha(Theta)",
               "domain_semantics": "simulation latent domain; not an observed-radius cut for future data"}
    return pd.DataFrame(maps), pd.DataFrame(radial), pd.DataFrame(coverage), summary


def _plot_warp_flare_schematic(ax):
    """Illustrate opposite azimuths with a common midplane and no physical scale."""
    s = np.linspace(-1, 1, 801)
    radius = np.abs(s)
    bend = 0.7 * np.sign(s) * (np.maximum(radius - 0.28, 0) / 0.72) ** 1.6
    half_thickness = 0.12 + 0.20 * radius ** 2.3
    navy, ochre, reference = "#2149a5", "#975219", "#687280"
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.10, 1.48))
    ax.set_axis_off()
    ax.fill_between(s, bend - half_thickness, bend + half_thickness,
                    color="#dce8f8", linewidth=0, zorder=1)
    ax.plot(s, bend - half_thickness, color="#7996c2", lw=0.65, zorder=2)
    ax.plot(s, bend + half_thickness, color="#7996c2", lw=0.65, zorder=2)
    ax.plot([-1, 1], [0, 0], ls=(0, (3, 3)), color=reference, lw=0.8, zorder=3)
    ax.plot(s, bend, color=navy, lw=1.45, zorder=4)
    for point in (-0.91, -0.42):
        middle = np.interp(point, s, bend)
        thickness = np.interp(point, s, half_thickness)
        ax.annotate("", (point, middle + thickness), (point, middle - thickness),
                    arrowprops={"arrowstyle": "|-|", "color": ochre, "lw": 1.25,
                                "mutation_scale": 8, "shrinkA": 0, "shrinkB": 0}, zorder=5)
    warp_point = 0.88
    ax.annotate("", (warp_point, np.interp(warp_point, s, bend)), (warp_point, 0),
                arrowprops={"arrowstyle": "<->", "color": navy, "lw": 1.1,
                            "mutation_scale": 8, "shrinkA": 0, "shrinkB": 0}, zorder=5)
    ax.scatter([0], [0], s=13, color=navy, zorder=5)
    ax.text(-1.47, -0.07, "Flare", color=ochre, size=10.5, weight="bold", va="center")
    ax.text(-1.47, -0.50, "Thicker outward", color=ochre, size=9.5, va="center")
    ax.text(1.05, 0.45, "Warp", color=navy, size=10.5, weight="bold", va="center")
    ax.text(1.05, 0.00, "Midplane bends", color=navy, size=9.5, va="center")
    ax.text(0, -0.79, "Galactic centre", ha="center", va="center", fontsize=9.5, color="#374151")
    ax.text(-1.45, 1.17, "a", fontsize=12, weight="bold", va="center")
    ax.text(-1.33, 1.17, "Side view of the Galactic disk", fontsize=11, va="center")
    ax.text(1.45, 1.17, "Schematic", ha="right", fontsize=9.5, color=reference, va="center")


def plot_tracer_overview(maps, radial, coverage, summary, outfile, *, include_schematic=False):
    """Fig. 1: a schematic, polar count maps and radial sampling diagnostics.

    Project the existing R/phi cells without rebinning or area normalization.
    Legacy table snapshots use the production default observer when their
    summary predates the explicit observer-position metadata.
    """
    with plt.rc_context(STYLE):
        map_row = int(include_schematic)
        fig = plt.figure(figsize=(8.0, 8.3 if include_schematic else 7.0), layout="constrained")
        heights = [0.50, 1.25, 0.85] if include_schematic else [1.25, 0.85]
        grid = fig.add_gridspec(len(heights), 3, width_ratios=[1, 1, 0.045], height_ratios=heights)
        fig.get_layout_engine().set(w_pad=0.035, h_pad=0.035, wspace=0.07,
                                    hspace=0.055 if include_schematic else 0.09)
        if include_schematic:
            _plot_warp_flare_schematic(fig.add_subplot(grid[0, :]))
        axes = np.asarray([
            [fig.add_subplot(grid[map_row, i], projection="polar") for i in range(2)],
            [fig.add_subplot(grid[map_row + 1, i]) for i in range(2)],
        ])
        shared_norm = LogNorm(vmin=1, vmax=max(2, float(maps["count"].max())))
        cmap = plt.colormaps["viridis"].with_extremes(bad="#f4f5f7")
        sun = normalise_sun_position(summary.get("observer_position_kpc"))
        sun_radius, sun_azimuth = float(np.hypot(*sun[:2])), float(np.arctan2(sun[1], sun[0]))
        labels = "bcde" if include_schematic else "abcd"
        parent_title = "Simulated parent DWDs" if include_schematic else "Simulated parent"
        for ax, role, title, label in zip(axes[0], ("parent_truth", "quality_selected_observed"),
                                       (parent_title, "GW quality sample"), labels[:2]):
            rows = maps.loc[maps.sample_role == role]
            redges = np.r_[np.sort(rows.R_low_kpc.unique()), rows.R_high_kpc.max()]
            pedges = np.r_[np.sort(rows.phi_low_deg.unique()), rows.phi_high_deg.max()]
            values = rows.pivot(index="phi_low_deg", columns="R_low_kpc", values="count").to_numpy(float)
            masked = np.ma.masked_less(values, 1)
            # Stored counts have shape (azimuth, radius); polar pcolormesh
            # expects (radius, azimuth). Degrees are converted only here.
            image = ax.pcolormesh(np.deg2rad(pedges), redges, masked.T, cmap=cmap,
                                 norm=shared_norm, shading="flat", rasterized=True, zorder=1)
            observed = role == "quality_selected_observed"
            coordinates = (r"Measured $R_{\rm obs},\phi_{\rm obs}$" if observed
                           else r"True $R,\phi$")
            ax.set_title(f"{title} ({coordinates})", pad=13, fontsize=12)
            ax.set_theta_zero_location("E")
            ax.set_theta_direction(1)
            ax.set_thetagrids([0, 90, 180, 270])
            ax.set_ylim(0, summary["latent_R_max_exclusive_kpc"])
            ax.set_yticks([4, 8, 12, 16], ["4", "8", "12", "16 kpc"])
            ax.set_rlabel_position(40)
            ax.tick_params(axis="both", labelsize=12, pad=1)
            ax.tick_params(axis="x", pad=7)
            for radial_label in ax.get_yticklabels():
                radial_label.set_path_effects([
                    path_effects.withStroke(linewidth=2.5, foreground="white")
                ])
            ax.grid(color="#9ca3af", alpha=0.5, lw=0.55, zorder=2)
            ax.scatter([sun_azimuth], [sun_radius], marker="o", s=48, c="#facc15",
                       edgecolors="black", linewidths=0.7, zorder=5)
            sun_text = ax.annotate("Sun", (sun_azimuth, sun_radius), xytext=(0, -14),
                                   textcoords="offset points", ha="center", va="top",
                                   fontsize=10, color="black", zorder=6)
            sun_text.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])
            ax.scatter([0], [0], marker="+", s=45, c="white", linewidths=1.3, zorder=5)
            gc_text = ax.annotate("GC", (0, 0), xytext=(6, -6), textcoords="offset points",
                                  ha="left", va="top", fontsize=10, color="black", zorder=6)
            gc_text.set_path_effects([path_effects.withStroke(linewidth=2.2, foreground="white")])
            panel_label(ax, label, x=-0.12, y=1.07).set_fontsize(12)
        colorbar = fig.colorbar(image, cax=fig.add_subplot(grid[map_row, 2], label="<colorbar>"))
        colorbar.set_label("Sources per display cell", fontsize=12)
        colorbar.ax.tick_params(labelsize=12)
        ax = axes[1, 0]
        for column, color, label in (("parent_count", "#111827", "parent"),
                                     ("detected_catalogue_count", ORANGE, "detected"),
                                     ("quality_count", BLUE, "quality selected")):
            ax.stairs(radial[column], np.r_[radial.R_low_kpc, radial.R_high_kpc.iloc[-1]], color=color, label=label, lw=1.4)
        ax.set(yscale="log", xlabel=r"$R$ [kpc]", ylabel="Sources per radial bin")
        _panel(ax, labels[2]).set_fontsize(12)
        ax = axes[1, 1]
        ax.plot(coverage.R_center_kpc, coverage.supported_phi_fraction, "o-", color=BLUE, ms=3.5)
        # The half-coverage line is a visual reference, not the origin of the
        # separately configured radial reporting boundary. The count-component
        # criterion remains in the numerical audit and is not drawn here.
        phi_bins = int(coverage.phi_bins.iloc[0])
        ax.axhline(0.5, color="0.50", ls="--", lw=1.0, label="50% reference")
        boundary = float(summary["support_boundary_kpc"])
        ax.axvspan(boundary, summary["latent_R_max_exclusive_kpc"], color="#d1d5db", alpha=0.5, hatch="//")
        ax.set(xlabel=r"$R$ [kpc]", ylabel="Supported sector fraction", ylim=(-0.03, 1.05))
        ax.set_yticks([0., .25, .5, .75, 1.])
        legend_inside(ax, loc="lower left", fontsize=11, bbox_to_anchor=(0.01, 0.25))
        ax.text(0.035, 0.035,
                (rf"Coverage: {phi_bins} sectors of ${360 / phi_bins:g}^\circ$"
                 "\n" + f"Quality-selected $N={summary['quality_sources_in_latent_domain']:,}$"),
                transform=ax.transAxes, ha="left", va="bottom", fontsize=11,
                clip_on=True)
        _panel(ax, labels[3]).set_fontsize(12)
        for ax in axes[1]:
            ax.xaxis.label.set_fontsize(12)
            ax.yaxis.label.set_fontsize(12)
            ax.title.set_fontsize(12)
            ax.tick_params(axis="both", labelsize=12)
            ax.set_xlim(0, summary["latent_R_max_exclusive_kpc"])
            ax.grid(alpha=0.15)
        legend_inside(axes[1, 0], loc="lower left", fontsize=11, bbox_to_anchor=(0, -0.015))
        _save(fig, outfile)


def radial_support_diagnostics(detected, cfg, *, case="controlled"):
    """Describe source counts and azimuthal coverage without accepting/rejecting bins.

    A sector contributes to coverage when it contains at least the configured
    number of quality-selected sources. The reporting boundary is independent
    metadata; this diagnostic never filters the structural likelihood.
    """
    recovery = (cfg.get("paper", {}) or {}).get("recovery", {}) or {}
    edges = np.asarray(recovery.get("R_edges_kpc", [7.4, 8.9, 10.4, 11.9, 13.4, 14.9, 16]), float)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("Support audit requires increasing recovery radial bins.")
    phi_bins = int(recovery.get("phi_bins", 12))
    min_count = int(recovery.get("min_count_cell", 8))
    boundary = float(recovery.get("support_boundary_kpc", 14.9))
    rcol = "R_true_kpc" if "R_true_kpc" in detected else "R_kpc"
    pcol = "phi_true_rad" if "phi_true_rad" in detected else "phi_rad"
    radius, phi = detected[rcol].to_numpy(float), detected[pcol].to_numpy(float)
    finite = np.isfinite(radius) & np.isfinite(phi)
    if "detected_Network" in detected:
        finite &= _bool(detected.detected_Network)
    quality = finite & information_quality_mask(detected, cfg, require_columns=True)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        shell = finite & (radius >= low) & (radius < high)
        selected = quality & shell
        counts, _ = np.histogram(np.mod(phi[selected], 2*np.pi), np.linspace(0, 2*np.pi, phi_bins+1))
        supported = int(np.count_nonzero(counts >= min_count))
        rows.append({
            "case": case, "R_low_kpc": low, "R_high_kpc": high,
            "radial_bin_width_kpc": high-low,
            "detected_catalogue_count": int(shell.sum()),
            "quality_count": int(selected.sum()),
            "quality_sources_per_kpc": float(selected.sum()/(high-low)),
            "supported_phi_cells": supported, "phi_cells_total": phi_bins,
            "supported_phi_fraction": supported/phi_bins,
            "minimum_sources_per_phi_cell": min_count,
            "phi_cell_counts": "|".join(map(str, counts)),
            "configured_claim_upper_bound_kpc": boundary,
            "inside_primary_claim_interval": bool(high <= boundary),
            "boundary_origin": "configured_conservative_reporting_choice_not_estimated_horizon",
            "diagnostic_scope": "simulated_true_radius_and_azimuth; descriptive_sector_coverage_only",
        })
    return pd.DataFrame(rows)


def plot_native_warp(table, bins, outfile):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), layout="constrained")
        R = table.R_kpc.to_numpy(float)
        support = _bool(table.phase_display_supported)
        for ax, name, ref, value, ylabel, label in (
            (axes[0], "amplitude", "parent_descriptive_amplitude_kpc", "warp_amplitude_kpc", r"$A(R)$ [kpc]", "a"),
            (axes[1], "phase", "parent_descriptive_phase_rad", "warp_phase_rad", r"$\phi_{\rm w}(R)$ [rad]", "b"),
        ):
            values = _curve(table, f"posterior_{name}")
            reference = table[ref].to_numpy(float).copy()
            valid_bins = np.ones(len(bins), bool)
            if name == "phase":
                values[:, ~support] = np.nan
                reference[(~support) | (table.parent_descriptive_amplitude_kpc < 0.15)] = np.nan
                if support.any():
                    start = R[support][0]
                    valid_bins = (bins.warp_amplitude_kpc >= 0.15) & (bins.R_kpc >= start)
                    ax.axvspan(R[0], start, color="#e5e7eb", alpha=0.7)
                else:
                    valid_bins[:] = False
                    ax.axvspan(R[0], R[-1], color="#e5e7eb", alpha=0.7)
            _bands(ax, R, values, labels=name == "amplitude")
            ax.plot(R, reference, "--", color=RED, lw=1.2,
                    label="parent descriptive reference" if name == "amplitude" else None)
            ax.scatter(bins.loc[valid_bins, "R_kpc"], bins.loc[valid_bins, value],
                       s=15, facecolor="white", edgecolor=RED, linewidth=0.8,
                       label="parent bins" if name == "amplitude" else None, zorder=4)
            ax.set(xlabel=r"$R$ [kpc]", ylabel=ylabel, xlim=(R.min(), float(table.display_R_max_exclusive_kpc.iloc[0])))
            ax.axvspan(PRIMARY_RECONSTRUCTION_RMAX_KPC, float(table.display_R_max_exclusive_kpc.iloc[0]),
                       facecolor="#d1d5db", edgecolor="#9ca3af", alpha=0.24, hatch="//", linewidth=0)
            ax.grid(alpha=0.15)
            ax.margins(y=0.03)
            _panel(ax, label)
        handles, labels = axes[0].get_legend_handles_labels()
        legend_inside(axes[0], handles=handles, labels=labels, fontsize=STYLE["axes.labelsize"],
                      series=[(R, _curve(table, "posterior_amplitude")[4]),
                              (R, table.parent_descriptive_amplitude_kpc.to_numpy(float)),
                              (bins.R_kpc.to_numpy(float), bins.warp_amplitude_kpc.to_numpy(float))])
        _save(fig, outfile)


def plot_native_vertical(table, layers, outfile, *, joint_reference=None):
    """ED: two different estimands, never drawn as a native closure residual."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), layout="constrained")
        for role, color, label in (("full_parent", "#111827", "parent"),
                                    ("snr_detected_truth", ORANGE, "SNR detected"),
                                    ("quality_selected_truth", BLUE, "quality selected")):
            rows = layers.loc[layers.sample_role == role].sort_values("R_kpc")
            axes[0].plot(rows.R_kpc, rows.scale_height_kpc, "o-", color=color, label=label, ms=3.5)
        axes[0].set(ylabel=r"Descriptive $h_{z}^{\rm MAD}$ [kpc]")
        axes[0].legend(frameon=False)
        _bands(axes[1], table.R_kpc, _curve(table, "posterior_height"), labels=True)
        if joint_reference is None:
            reference_height = table.selection_corrected_truth_coordinate_height_kpc
            reference_label = "truth-coordinate effective mode"
        else:
            reference_height = joint_reference["h0"] * np.exp(
                (table.R_kpc.to_numpy(float) - 8.178) / joint_reference["Rf"]
            )
            reference_label = "truth-coordinate joint mode"
        axes[1].plot(table.R_kpc, reference_height,
                     "-." if joint_reference is None else "--",
                     color=ORANGE if joint_reference is None else RED,
                     lw=1.3, label=reference_label)
        axes[1].set(ylabel=r"Effective $h_z(R)$ [kpc]")
        axes[1].legend(frameon=False, fontsize=9.5, loc="upper left")
        for ax, label in zip(axes, ("a", "b")):
            ax.set(xlabel=r"$R$ [kpc]", xlim=(table.R_kpc.min(), float(table.display_R_max_exclusive_kpc.iloc[0])))
            ax.axvspan(
                PRIMARY_RECONSTRUCTION_RMAX_KPC,
                float(table.display_R_max_exclusive_kpc.iloc[0]),
                facecolor="#d1d5db", edgecolor="#9ca3af",
                alpha=0.24, hatch="//", linewidth=0,
            )
            ax.grid(alpha=0.15)
            _panel(ax, label)
        _save(fig, outfile)


def _amplitude_sigma68_quantiles(samples, case, radii):
    from .asimov_closure import SIGMA_QUANTILES

    native = case == "native8"
    model = "native_twisted_warp_flare" if native else "matched_static_warp_flare"
    draws = samples[parameter_names(model)].to_numpy(float)
    logwt = samples.logwt.to_numpy(float)
    valid = np.isfinite(logwt) & np.all(np.isfinite(draws), axis=1)
    if not valid.any():
        raise ValueError(f"No finite weighted posterior rows for {case}.")
    draws, logwt = draws[valid], logwt[valid]
    weights = np.exp(logwt - logwt.max())
    weights /= weights.sum()
    qlo, qhi = SIGMA_QUANTILES["1sigma"]
    quantiles = np.empty((3, len(radii)))
    for start in range(0, len(radii), 32):
        block = slice(start, start + 32)
        R = radii[block]
        if native:
            amplitude = native_twisted_components(draws.T[:, :, None], R)[0]
        else:
            amplitude = _controlled_warp_amplitude(draws, R)
        quantiles[:, block] = _weighted_quantile_matrix(amplitude, weights, (qlo, .5, qhi))
    return quantiles


def precision_table(table, case, *, samples=None):
    """Summarize saved curve intervals and add warp sigma68 from weighted draws."""
    rows = []
    native = case == "native8"
    specifications = (("warp_amplitude", "kpc", "posterior_amplitude" if native else "A"),
                      ("vertical_scale", "kpc", "posterior_height" if native else "h"))
    if native:
        specifications += (("warp_phase", "rad", "posterior_phase"),)
    for quantity, unit, prefix in specifications:
        columns = ([f"{prefix}_{q}" for q in ("q2p5", "q16", "median", "q84", "q97p5")]
                   if native else [f"{prefix}_{q}_kpc" for q in ("q2p5", "q16", "median", "q84", "q97p5")])
        values = table[columns].to_numpy(float)
        if not np.all(np.isfinite(values)) or np.any(np.diff(values, axis=1) < 0):
            raise ValueError(f"Invalid precision inputs for {case}/{quantity}.")
        for i, (R, quantiles) in enumerate(zip(table.R_kpc.to_numpy(float), values)):
            low95, low, median, high, high95 = quantiles
            supported = (R < PRIMARY_RECONSTRUCTION_RMAX_KPC)
            if quantity == "warp_phase":
                supported &= bool(_bool(table.phase_display_supported)[i])
            if not native:
                support_column = next((c for c in ("common_support_Rmax_kpc", "direct_recovery_support_Rmax_kpc") if c in table), None)
                supported = R < float(table[support_column].iloc[i]) if support_column else False
            halfwidth = (high-low)/2
            fractional = (halfwidth/abs(median) if quantity != "warp_phase" and median > 0 and low > 0 and supported else np.nan)
            truth = (float(table[f"{prefix}_injected_kpc"].iloc[i]) if not native else np.nan)
            rows.append({"case": case, "quantity": quantity, "unit": unit, "R_kpc": R,
                         "q2p5": low95, "q16": low, "median": median, "q84": high, "q97p5": high95,
                         "halfwidth68": halfwidth, "relative_halfwidth68": fractional,
                         "supported_for_display": supported, "injected_truth": truth,
                         "median_minus_injected": median-truth if not native else np.nan,
                         "uncertainty_semantics": "model-conditional pointwise statistical credible width; not total error",
                         "vertical_shape_semantics": "free exponential effective scale" if native else "fixed polynomial shape with free normalization"})
    result = pd.DataFrame(rows)
    if samples is not None:
        amplitude = result.quantity.eq("warp_amplitude")
        warp = result.loc[amplitude]
        low, median, high = _amplitude_sigma68_quantiles(samples, case, warp.R_kpc.to_numpy(float))
        if not np.allclose(warp["median"], median, rtol=0, atol=1e-9):
            raise ValueError(f"Weighted draws do not reproduce the saved warp median for {case}.")
        sigma68 = (high - low) / 2
        supported = warp.supported_for_display.to_numpy(dtype=bool) & (low > 0) & (median > 0)
        relative = np.full_like(sigma68, np.nan)
        relative[supported] = sigma68[supported] / median[supported]
        for column, values in (("q15p865", low), ("q84p135", high), ("sigma68", sigma68),
                               ("relative_sigma68", relative)):
            result.loc[amplitude, column] = values
    return result


def representative_precision(table, radii=(10.0, 12.0, 14.0)):
    """Use nearest saved grid node and expose both requested and actual R."""
    rows = []
    for _, group in table.groupby(["case", "quantity"], sort=False):
        for radius in radii:
            if radius < group.R_kpc.min() or radius > group.R_kpc.max():
                continue
            row = group.iloc[np.argmin(np.abs(group.R_kpc.to_numpy(float)-radius))].copy()
            row["requested_R_kpc"] = radius
            row["radial_sampling_method"] = "nearest_saved_grid_node_no_quantile_interpolation"
            rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def plot_precision(table, outfile):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
        for case, color, label in (("noisy_M3", BLUE, "controlled noisy M3"), ("native8", ORANGE, "native effective model")):
            rows = table.loc[(table.case == case) & (table.quantity == "warp_amplitude") & table.supported_for_display].sort_values("R_kpc")
            axes[0].plot(rows.R_kpc, rows.sigma68, color=color, label=label)
            valid = np.isfinite(rows.relative_sigma68)
            axes[1].plot(rows.loc[valid, "R_kpc"], 100*rows.loc[valid, "relative_sigma68"], color=color)
        axes[0].set_ylabel(r"$\sigma_{68}[A(R)]$ [kpc]")
        axes[1].set_ylabel(r"$\sigma_{68}[A(R)]/\widetilde{A}(R)$ [%]")
        axes[0].legend(frameon=False)
        for ax, label in zip(axes, ("a", "b")):
            ax.set_xlabel(r"$R$ [kpc]")
            ax.grid(alpha=0.15)
            _panel(ax, label)
        _save(fig, outfile)


def plot_evidence_from_saved_table(table, outfile):
    """Use the recorded full conservative allowance; never downgrade to sigma."""
    required = {"model", "delta_logZ", "full_conservative_95_allowance_logB", *EVIDENCE_DECISION_COMPONENT_COLUMNS}
    if not required.issubset(table):
        raise KeyError(f"Missing full evidence budget: {sorted(required-set(table))}")
    order = ["flat", "matched_flare_only", "matched_warp_only", "matched_static_warp_flare"]
    table = table.set_index("model").loc[order].reset_index()
    nonref = table.model != "matched_static_warp_flare"
    components = table.loc[nonref, list(EVIDENCE_DECISION_COMPONENT_COLUMNS)].abs().sum(axis=1)
    if not np.allclose(components, table.loc[nonref, "full_conservative_95_allowance_logB"], rtol=1e-9, atol=1e-9):
        raise ValueError("Evidence allowance does not equal its recorded components.")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
        for i, row in table.iterrows():
            if row.model == "matched_static_warp_flare":
                ax.plot(0, i, "o", color=BLUE, ms=7)
                continue
            x, width = float(row.delta_logZ), float(row.full_conservative_95_allowance_logB)
            ax.errorbar(x, i, xerr=width, fmt="o", color=BLUE, ms=7, capsize=3)
            side = -1 if row.model == "matched_flare_only" else 1
            ax.annotate(f"{x:.0f} ± {width:.1f}", (x, i), xytext=(side*9, 5),
                        textcoords="offset points", ha="left" if side > 0 else "right", fontsize=10)
        ax.axvline(0, ls="--", color=RED, lw=1.3)
        ax.set_yticks(range(4), [SUPPLEMENT_EVIDENCE_LABELS[m] for m in table.model], fontsize=10)
        ax.set_ylim(3.5, -0.5)
        ax.set_xlabel(r"$\ln B_{M,M_3}$", fontsize=12)
        ax.set_xlim(min(-1, float(table.delta_logZ.min()))*1.05, max(100, abs(float(table.delta_logZ.min()))*0.025))
        ax.grid(axis="x", alpha=0.15)
        _save(fig, outfile)


def plot_tail_context(curves, comparisons, outfile):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
        for role, color, label in (("full_parent", "#111827", "parent"), ("quality_selected_truth", BLUE, "quality selected")):
            rows = curves.loc[(curves.sample_role == role) & (curves.radial_scope == "pooled")].sort_values("standardized_absolute_residual")
            if len(rows):
                positive = rows.empirical_survival > 0
                axes[0].plot(rows.loc[positive, "standardized_absolute_residual"], rows.loc[positive, "empirical_survival"], color=color, label=label)
                if role == "full_parent":
                    axes[0].plot(rows.standardized_absolute_residual, rows.sech2_survival, "--", color=ORANGE, label=r"single $\mathrm{sech}^2$")
        axes[0].set(xlabel=r"$|Z-Z_{\rm w}|/h_{z,\rm bin}$", ylabel="Survival probability", yscale="log")
        axes[0].legend(frameon=False)
        rows = comparisons.loc[(comparisons.radial_scope == "pooled") & (comparisons.reference_model == "single_sech2")]
        for j, role in enumerate(("full_parent", "quality_selected_truth")):
            for k, model in enumerate(("double_sech2", "student_t")):
                row = rows.loc[(rows.sample_role == role) & (rows.alternative_model == model)].iloc[0]
                value = float(row.cv_delta_log_predictive_per_source)
                axes[1].errorbar(j+(k-0.5)*0.2, value,
                                yerr=[[value-row.paired_lower95_per_source], [row.paired_upper95_per_source-value]],
                                fmt="o", color=BLUE if k == 0 else "#059669",
                                label=(r"two $\mathrm{sech}^2$" if k == 0 else "Student-t") if j == 0 else None, capsize=3)
        axes[1].axhline(0, color=RED, ls="--", lw=1)
        axes[1].set_xticks([0, 1], ["parent", "quality selected"])
        axes[1].set_ylabel("Held-out gain [nats/source]")
        axes[1].legend(frameon=False)
        for ax, label in zip(axes, ("a", "b")):
            ax.grid(alpha=0.15)
            _panel(ax, label)
        _save(fig, outfile)


def plot_age_context(summary, outfile):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
        for role, color, label in (("full_parent", "#111827", "parent"), ("snr_detected_truth", ORANGE, "SNR detected"), ("quality_selected_truth", BLUE, "quality selected")):
            rows = summary.loc[summary.sample_role == role].sort_values("age_bin_index")
            axes[0].plot(rows.age_median_gyr, rows.hot_probability_median, "o-", color=color, label=label, ms=3.5)
            axes[0].fill_between(rows.age_median_gyr, rows.hot_probability_q16, rows.hot_probability_q84, color=color, alpha=0.1)
            if role != "full_parent":
                axes[1].plot(rows.age_median_gyr, rows.retention_fraction_vs_full_parent, "o-", color=color, ms=3.5)
        axes[0].set_ylabel(r"Geometric $P_{\rm broad}(u)$")
        axes[1].set_ylabel("Retained / parent count")
        axes[0].legend(frameon=False, loc="upper left")
        for ax, label in zip(axes, ("a", "b")):
            ax.set_xlabel("Simulation age [Gyr]")
            ax.grid(alpha=0.15)
            _panel(ax, label)
        _save(fig, outfile)


def source_data_manifest(root, *, complete, missing=()):
    root = Path(root)
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "source_data_manifest.json":
            data = path.read_bytes()
            entries.append({"path": path.relative_to(root).as_posix(), "bytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest()})
    result = {"version": PUBLICATION_FIGURE_VERSION, "complete_manuscript_inputs": bool(complete),
              "missing_inputs": list(missing), "files": entries,
              "scope": "small derived tables, audited figure PDFs and scientific receipts; no raw catalogue or checkpoint",
              "uncertainty_scope": "statistical credible intervals conditional on the adopted population, fixed empirical parent distribution, detector and model; not total systematic error"}
    (root / "source_data_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def verify_source_data(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "source_data_manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Source Data manifest contains a path outside the bundle.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Source Data checksum mismatch: {item['path']}")
    return manifest


@paper_plot
def redraw_publication(source_data, outdir, *, available_only=False):
    """Render verified archived inputs; missing figures are never fabricated."""
    source_data, outdir = Path(source_data), Path(outdir)
    if outdir.resolve().is_relative_to(source_data.resolve()):
        raise ValueError("Figure output must be outside the immutable Source Data directory.")
    provenance = verify_source_data(source_data)
    if provenance.get("layout_version") == CURRENT_LAYOUT_VERSION:
        from .publication_current import redraw_current

        return redraw_current(source_data, outdir, provenance, available_only=available_only)
    if not available_only and not provenance["complete_manuscript_inputs"]:
        raise FileNotFoundError("This Source Data snapshot is incomplete. Use the cluster to export the original missing inputs, or --available-only to redraw only the explicitly inventoried subset.")
    legacy = [path.relative_to(outdir).as_posix()
              for section in ("Main", "ExtendedData", "Supplement")
              for path in (outdir/section).glob("*.pdf")
              if path.relative_to(outdir).as_posix() not in FIGURE_ORDER]
    if legacy:
        raise ValueError(f"Output contains legacy/unregistered figures: {legacy}. Use a new output directory or archive the old directory first.")
    outdir.mkdir(parents=True, exist_ok=True)
    made, missing, entries, archived_style = [], [], [], []

    def run(target, inputs, draw, caption):
        absent = [name for name in inputs if not (source_data/name).is_file()]
        if absent:
            missing.append({"figure": target, "missing_inputs": absent})
            return
        path = outdir/target
        path.parent.mkdir(parents=True, exist_ok=True)
        draw(path)
        made.append(target)
        entries.append({"figure": target, "source_inputs": ";".join(inputs), "caption": caption})

    run("Main/Figure1_DWD_warp_tracers.pdf", ["tracers/map_counts.csv", "tracers/radial_counts.csv", "tracers/azimuth_coverage.csv", "tracers/summary.json"],
        lambda p: plot_tracer_overview(pd.read_csv(source_data/"tracers/map_counts.csv"), pd.read_csv(source_data/"tracers/radial_counts.csv"), pd.read_csv(source_data/"tracers/azimuth_coverage.csv"), json.loads((source_data/"tracers/summary.json").read_text()), p),
        TRACER_OVERVIEW_CAPTION)
    run("Main/Figure2_noisy_M3_reconstruction.pdf", ["noisy/noisy_M3_warp_flare_recovery.csv"],
        lambda p: plot_controlled_recovery_curves(
            pd.read_csv(source_data/"noisy/noisy_M3_warp_flare_recovery.csv"), p,
            legend_fontsize=STYLE["axes.labelsize"], legend_ncol=1, inset_legend=True,
            amplitude_ylim_max=2.5),
        "One noisy controlled M3 realization. Blue median and pointwise 68/95% credible bands; red dashed injection. Residuals are posterior minus injection in kpc. The outermost amplitude 95% band extends above the plotted 2.5 kpc limit in the hatched continuation. The flare polynomial shape is fixed and only its normalization is inferred; this is not a frequentist coverage calibration.")
    run("Main/Figure3_native_warp.pdf", ["native/native_effective_morphology_curves.csv", "native/native_parent_descriptive_binned.csv"],
        lambda p: plot_native_warp(pd.read_csv(source_data/"native/native_effective_morphology_curves.csv"), pd.read_csv(source_data/"native/native_parent_descriptive_binned.csv"), p),
        "Native simulated-population warp. Blue effective posterior; red dashed full-parent descriptive projection and open binned summaries. Common display 7.4 <= R < 16 kpc; formal fit 0 <= R < 16 and descriptive fit 7.4 <= R < 16. Hatching marks R >= 14.9 kpc outside the primary reporting interval; this is a configured reporting choice, not an inferred horizon or a guarantee of uniform local support at smaller radii. Phase is shown where posterior-median amplitude >= 0.15 kpc, with the descriptive reference additionally masked at its own threshold. These are different estimands, not injected-truth closure. The amplitude threshold is a plotting rule, not a detection criterion. This is one simulated Milky Way analogue and a global parametric reconstruction. A nonzero median twist alone does not establish a detection.")
    for source, target, caption in ARCHIVED_FIGURES:
        # Complete exports retain original weighted coordinates, compressed
        # without resampling. Partial snapshots may retain an archived PDF.
        noisy_samples = source_data/"noisy/weighted_posterior.csv.gz"
        if "Asimov_parameter_closure" in target and (source_data/"asimov/asimov_M3_parameter_closure.csv").is_file():
            from .asimov_closure import _plot_parameter_closure
            run(target, ["asimov/asimov_M3_parameter_closure.csv"],
                lambda p: _plot_parameter_closure(pd.read_csv(source_data/"asimov/asimov_M3_parameter_closure.csv"), p, title=None), caption)
        elif "noisy_M3_" in target and noisy_samples.is_file():
            from .asimov_closure import _plot_marginals, _plot_joint_posteriors
            draw = _plot_joint_posteriors if "joint" in target else _plot_marginals
            kind = "joint posteriors" if "joint" in target else "posterior marginals"
            run(target, ["noisy/weighted_posterior.csv.gz", "noisy/noisy_M3_parameter_diagnostics.csv"],
                lambda p, draw=draw: draw(pd.read_csv(noisy_samples), pd.read_csv(source_data/"noisy/noisy_M3_parameter_diagnostics.csv"), p, title=None), caption)
        elif "native_parameter_marginals" in target and (source_data/"native/weighted_posterior.csv.gz").is_file():
            from .native_morphology import _write_native_marginals
            run(target, ["native/weighted_posterior.csv.gz", "native/native_recovery_status.json"],
                lambda p: _write_native_marginals(pd.read_csv(source_data/"native/weighted_posterior.csv.gz"), json.loads((source_data/"native/native_recovery_status.json").read_text())["effective_vertical_reference"], p), caption)
        elif "source_quality_and_network" in target and (source_data/"quality/paired_source_information.csv.gz").is_file():
            from .plots import plot_localization_metric_supplement
            quality_config = json.loads((source_data/"quality/plot_config.json").read_text())
            quality_caption = caption if information_quality_config(quality_config).get("enabled", False) else (
                "Paired source localization and distance diagnostics. Panels e/f show distance-error distributions "
                "and distance-only cut fractions; complete measurement-quality selection is not included in this historical snapshot."
            )
            run(target, ["quality/paired_source_information.csv.gz", "quality/plot_config.json"],
                lambda p: plot_localization_metric_supplement(pd.read_csv(source_data/"quality/paired_source_information.csv.gz"), p,
                           cfg=quality_config), quality_caption)
        else:
            if (source_data/source).is_file():
                archived_style.append(target)
            run(target, [source], lambda p, s=source: shutil.copy2(source_data/s, p), caption)
    run("ExtendedData/ED_Figure3_Asimov_recovery.pdf", ["asimov/asimov_M3_warp_flare_recovery.csv"],
        lambda p: plot_controlled_recovery_curves(
            pd.read_csv(source_data/"asimov/asimov_M3_warp_flare_recovery.csv"), p,
            legend_fontsize=STYLE["axes.labelsize"], legend_ncol=1, inset_legend=True),
        "Asimov hierarchical recovery from original curve quantiles, with signed kpc residuals. Deterministic measurement centers need not place posterior medians exactly at injection. One finite mock is not an estimator-bias calibration.")
    run("ExtendedData/ED_Figure7_native_vertical_estimands.pdf", ["native/native_effective_morphology_curves.csv", "vertical/native_flare_population_layers.csv"],
        lambda p: plot_native_vertical(pd.read_csv(source_data/"native/native_effective_morphology_curves.csv"), pd.read_csv(source_data/"vertical/native_flare_population_layers.csv"), p),
        "Two measures of simulated disk thickness. Left: truth-coordinate MAD/atanh(0.5) thickness after local warp subtraction for parent/SNR/quality populations. Right: formal single-sech2 effective h_z and selection-corrected truth-coordinate conditional mode. The reference fixes the six warp coordinates; it is neither an injected truth nor an independent joint 8D posterior. Narrow bands are conditional statistical precision. Hatching marks the reporting continuation at R >= 14.9 kpc.")
    run("Supplement/Supp_Figure1_H0_H3_model_comparison.pdf", ["evidence/H0_H3_model_comparison.csv"],
        lambda p: plot_evidence_from_saved_table(pd.read_csv(source_data/"evidence/H0_H3_model_comparison.csv"), p),
        "Log Bayes factors relative to M3 for H0--H3. Error allowances sum RQMC95, pilot95, absolute node, time and support contributions; they are not one-sigma errors. Decision robustness does not imply every absolute-precision gate passed.")
    run("Supplement/Supp_Figure3_vertical_tail_adequacy.pdf", ["vertical/native_flare_residual_tail_curves.csv", "vertical/native_vertical_mixture_cross_validation.csv"],
        lambda p: plot_tail_context(pd.read_csv(source_data/"vertical/native_flare_residual_tail_curves.csv"), pd.read_csv(source_data/"vertical/native_vertical_mixture_cross_validation.csv"), p),
        "Truth-coordinate vertical tail diagnostics. Empirical survival is plotted only on its saved grid. Predictive gains compare two-sech2 and Student-t against single-sech2 with paired 95% intervals; these are held-out scores, not Bayes factors or identified physical disk components.")
    run("Supplement/Supp_Figure4_simulation_age_context.pdf", ["age/native_age_provenance_summary.csv"],
        lambda p: plot_age_context(pd.read_csv(source_data/"age/native_age_provenance_summary.csv"), p),
        "Simulation-age context only. Left curves are medians and source-to-source 16--84% ranges of P_broad(u), the broader-component responsibility in a descriptive two-sech2 mixture fitted separately to each population's pooled standardized residuals before age grouping. This is geometric membership, not physical thin/thick membership. Right is retained/full-parent count in the same age bin. Age is absent from the GW likelihood.")
    precision, precision_inputs = [], []
    for case, folder, filename in (("noisy_M3", "noisy", "noisy_M3_warp_flare_recovery.csv"),
                                    ("native8", "native", "native_effective_morphology_curves.csv")):
        relative = f"{folder}/{filename}"
        sample_file = f"{folder}/weighted_posterior.csv.gz"
        precision_inputs.extend((relative, sample_file))
        if (source_data/relative).is_file():
            samples = pd.read_csv(source_data/sample_file) if (source_data/sample_file).is_file() else None
            precision.append(precision_table(pd.read_csv(source_data/relative), case, samples=samples))
    if precision:
        table = pd.concat(precision, ignore_index=True)
        (outdir/"Tables").mkdir(exist_ok=True)
        table.to_csv(outdir/"Tables/conditional_precision_by_radius.csv", index=False)
        representative_precision(table).to_csv(outdir/"Tables/conditional_precision_at_10_12_14_kpc.csv", index=False)
    run("Supplement/Supp_Figure2_conditional_warp_precision.pdf", precision_inputs, lambda p: plot_precision(table, p),
        "Conditional pointwise warp precision uses the same sigma68 half-width as parameter recovery. "
        "The endpoints are the weighted 15.8655th and 84.1345th percentiles. Relative widths divide by "
        "the posterior median and are shown where the lower endpoint is positive and radial support is sufficient. "
        "The two cases use different populations and models.")
    parameter_summaries = []
    for case in ("asimov", "noisy", "native"):
        path = source_data/case/"weighted_posterior.csv.gz"
        if path.is_file():
            samples = pd.read_csv(path)
            names = [name for name in samples if name != "logwt"]
            values = samples[names].to_numpy(float)
            logwt = samples.logwt.to_numpy(float)
            valid = np.isfinite(logwt) & np.all(np.isfinite(values), axis=1)
            if not valid.any():
                raise ValueError(f"No finite weighted posterior rows for {case}.")
            weights = np.exp(logwt[valid]-np.max(logwt[valid]))
            weights /= weights.sum()
            quantiles = _weighted_quantile_matrix(values[valid], weights, [0.00135, 0.02275, 0.16, 0.5, 0.84, 0.97725, 0.99865])
            for index, name in enumerate(names):
                row = {"case": case, "parameter": name, "weighted_effective_samples": 1/np.sum(weights**2)}
                row.update(dict(zip(("q0p135", "q2p275", "q16", "median", "q84", "q97p725", "q99p865"), quantiles[:, index])))
                parameter_summaries.append(row)
    if parameter_summaries:
        (outdir/"Tables").mkdir(exist_ok=True)
        pd.DataFrame(parameter_summaries).to_csv(outdir/"Tables/weighted_parameter_summaries.csv", index=False)
    radial_support = source_data/"tracers/radial_support_diagnostics.csv"
    if radial_support.is_file():
        (outdir/"Tables").mkdir(exist_ok=True)
        shutil.copy2(radial_support, outdir/"Tables/radial_support_diagnostics.csv")
    # Selection figure is rendered separately because its three audits have
    # different scopes and cannot share a single unqualified error threshold.
    selection_inputs = ["selection/asimov_selection_convergence.csv", "selection/native_selection_convergence.csv", "selection/selection_evidence_decision_audit.csv", "selection/audit_tolerances.json"]
    run("ExtendedData/ED_Figure8_selection_numerical_audits.pdf", selection_inputs,
        lambda p: plot_selection_audits(*(pd.read_csv(source_data/s) for s in selection_inputs[:3]), p,
                                        tolerances=json.loads((source_data/selection_inputs[3]).read_text())),
        "Selection numerical audits. Asimov M3 pointwise errors and native common-mode-removed posterior-shape errors use node/time/RQMC tolerances (0.20,0.20,0.23) and (0.20,0.25,0.23). Red dashed lines are numerical tolerances, not confidence bounds. The evidence panel labels actual controlled-model pairs H0/H1/H2/H3 and gives conservative allowances, not Gaussian standard deviations.")
    if missing and not available_only:
        raise FileNotFoundError(f"Incomplete manuscript figures: {missing}")
    made = display_order(made)
    ranks = {name: i for i, name in enumerate(FIGURE_ORDER)}
    entries.sort(key=lambda entry: ranks[entry["figure"]])
    missing.sort(key=lambda entry: ranks[entry["figure"]])
    archived_style = display_order(archived_style)
    pd.DataFrame(entries).to_csv(outdir/"figure_manifest.csv", index=False)
    report = {"version": PUBLICATION_FIGURE_VERSION, "layout_version": PUBLICATION_LAYOUT_VERSION,
              "display_order": list(FIGURE_ORDER), "generated_figures": made,
              "missing_figures": missing, "all_manuscript_figures_present": not missing,
              "archived_figures_without_style_regeneration": archived_style,
              "source_data_complete": provenance["complete_manuscript_inputs"],
              "scientific_gate_changed": False, "inference_executed": False}
    (outdir/"figure_build_status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (outdir/"figure_captions.md").write_text("\n\n".join(f"### {e['figure']}\n\n{e['caption']}" for e in entries)+"\n", encoding="utf-8")
    return report


def plot_selection_audits(asimov, native, evidence, outfile, *, tolerances=None, asimov_title="Asimov M3"):
    metrics = ("node_doubling_absolute_shift", "time_grid_absolute_shift", "rqmc_95_halfwidth")
    native_metrics = ("native_node_common_mode_removed_absolute_shift", "native_time_common_mode_removed_absolute_shift", "native_rqmc_common_mode_removed_95_halfwidth")
    tolerances = tolerances or {"Asimov M3": [0.2, 0.2, 0.23], "Native posterior shape": [0.2, 0.25, 0.23]}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), layout="constrained")
        for ax, table, columns, key, title in (
            (axes[0], asimov, metrics, "Asimov M3", asimov_title),
            (axes[1], native, native_metrics, "Native posterior shape", "Native posterior shape"),
        ):
            if "support_role" in table:
                table = table.loc[table.support_role.astype(str).isin(("evidence", "posterior", "evidence_support"))] if table.support_role.astype(str).isin(("evidence", "posterior", "evidence_support")).any() else table
            if "is_reference" in table:
                table = table.loc[~_bool(table.is_reference)]
            if "native_shape_gate_binding" in table:
                table = table.loc[_bool(table.native_shape_gate_binding)]
            for i, column in enumerate(columns):
                values = table[column].to_numpy(float)
                values = values[np.isfinite(values)]
                ax.scatter(np.full(len(values), i), values, color=(BLUE, ORANGE, "#059669")[i], s=5, alpha=0.55)
                tolerance = float(tolerances[key][i])
                ax.plot([i-0.25, i+0.25], [tolerance, tolerance], "--", color=RED, lw=1)
            ax.set_xticks([0, 1, 2], ["node", "time", "RQMC"])
            ax.set_title(title)
            ax.set_ylabel(r"Selection $\Delta\ln\mathcal{L}$")
        widths = evidence.full_conservative_95_allowance_logB.to_numpy(float)
        axes[2].bar(np.arange(len(evidence)), widths, color=BLUE, alpha=0.8)
        model_labels = {
            "flat": "H0",
            "matched_flare_only": "H1",
            "matched_warp_only": "H2",
            "matched_static_warp_flare": "H3",
        }
        if {"left_model", "right_model"}.issubset(evidence.columns):
            pair_labels = [
                f"{model_labels.get(str(left), str(left))}/{model_labels.get(str(right), str(right))}"
                for left, right in zip(evidence.left_model, evidence.right_model)
            ]
        else:
            # Legacy audit-only tables may omit model identities. Do not
            # invent H-label mappings when that metadata is unavailable.
            pair_labels = [f"pair {i + 1}" for i in range(len(evidence))]
        axes[2].set_xticks(np.arange(len(evidence)), pair_labels, rotation=45, ha="right")
        axes[2].set(xlabel="Controlled model pair", ylabel=r"Conservative $\Delta_{95}(\ln B)$", title="Cross-model evidence")
        for ax, label in zip(axes, ("a", "b", "c")):
            ax.grid(axis="y", alpha=0.15)
            _panel(ax, label)
        _save(fig, outfile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--available-only", action="store_true", help="Redraw only the explicitly inventoried subset; report all missing figures.")
    args = parser.parse_args()
    print(json.dumps(redraw_publication(args.source_data, args.output_dir, available_only=args.available_only), indent=2))


if __name__ == "__main__":
    main()
