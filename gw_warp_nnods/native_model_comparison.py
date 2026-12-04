"""Posterior/morphology comparison on one native catalogue, not a Bayes factor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .likelihood import parameter_names
from .figure_style import panel_label, paper_plot
from .model_registry import NATIVE_M3_MODEL, NATIVE_RECOVERY_MODEL
from .native_morphology import _posterior_curves as native_curves
from .native_reuse import check_m3_config, sha256
from .nested import _completed_model_summary, _require_selection_validation
from .plots import (
    POSTERIOR_CURVE_QUANTILE_METHOD,
    _posterior_curves,
    _posterior_weighted_samples,
    _weighted_quantile_matrix,
)
from .utils import load_config, save_figure_pdf

VERSION = "native-M3-versus-8D-posterior-comparison-v1"
QUANTILES = ("q2p5", "q16", "median", "q84", "q97p5")
LABELS = {
    "z0": r"$z_0\;[\mathrm{kpc}]$",
    "ln_h_ref": r"$\ln(h_{\rm ref}/\mathrm{kpc})$",
    "A20": r"$A_{20}\;[\mathrm{kpc}]$",
    "beta": r"$\beta$",
    "Rw": r"$R_{\rm w}\;[\mathrm{kpc}]$",
    "phiw": r"$\phi_{\rm w}\;[\mathrm{rad}]$",
}


def _completed_reference(root, model):
    manifest = json.loads((root / "nested_run_manifest.json").read_text())
    if manifest.get("inference_case") != "native" or manifest.get("models") != [model]:
        raise ValueError(f"Not an isolated native posterior for {model}: {root}")
    signature = manifest.get("model_run_signatures", {}).get(model)
    if not signature:
        raise ValueError(f"Native run manifest lacks the signature for {model}: {root}")
    summary = _completed_model_summary(root, model, signature)
    if not summary or not summary.get("scientific_valid") or not summary.get("selection_used_in_likelihood"):
        raise ValueError(f"Native posterior is missing, stale or outside its selection support: {root}")
    return summary


def _curves(root, model, radii):
    draws, weights, meta = _posterior_weighted_samples(root, model)
    if draws is None:
        raise ValueError(f"Missing finite posterior samples for {model}.")
    if model == NATIVE_RECOVERY_MODEL:
        samples = pd.DataFrame(draws, columns=parameter_names(model))
        samples["logwt"] = np.log(weights, out=np.full_like(weights, -np.inf), where=weights > 0)
        values = native_curves(samples, radii)
        return {"amplitude": values["amplitude"], "phase": values["phase"], "height": values["height"]}, meta
    curves = _posterior_curves(root, model, radii)
    phase = draws[:, 5]
    center = np.angle(np.sum(weights * np.exp(1j * phase)))
    phase = center + np.angle(np.exp(1j * (phase - center)))
    phase_q = _weighted_quantile_matrix(phase, weights)
    return {"amplitude": curves["A"], "phase": np.repeat(phase_q, len(radii), axis=1), "height": curves["h"]}, meta


@paper_plot
def _m3_marginals(root, output):
    draws, weights, _ = _posterior_weighted_samples(root, NATIVE_M3_MODEL)
    quantiles = np.asarray([0.00135, 0.02275, 0.158655, 0.5, 0.841345, 0.97725, 0.99865])
    q = _weighted_quantile_matrix(draws, weights, quantiles)
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.1))
    for i, (ax, name) in enumerate(zip(axes.flat, parameter_names(NATIVE_M3_MODEL))):
        span = max(q[-1, i] - q[0, i], 1e-9)
        limits = (q[0, i] - 0.08 * span, q[-1, i] + 0.08 * span)
        for lo, hi, colour in ((0, 6, "#eff6ff"), (1, 5, "#dbeafe"), (2, 4, "#93c5fd")):
            ax.axvspan(q[lo, i], q[hi, i], color=colour, zorder=0)
        ax.hist(draws[:, i], bins=45, range=limits, weights=weights, density=True, histtype="step", color="#1d4ed8", linewidth=1.4)
        ax.axvline(q[3, i], color="black", linewidth=1.2)
        ax.set(xlim=limits, xlabel=LABELS[name])
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.15)
    fig.legend(handles=[Line2D([], [], color="black", label="posterior median"),
                        Patch(facecolor="#93c5fd", label="68.27%"),
                        Patch(facecolor="#dbeafe", label="95.45%"),
                        Patch(facecolor="#eff6ff", label="99.73%")],
               loc="upper center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure_pdf(fig, output)
    plt.close(fig)


@paper_plot
def make_native_model_comparison(cfg):
    check_m3_config(cfg)
    _require_selection_validation(cfg)
    root = Path(cfg["output_dir"])
    reference = Path(cfg["native_comparison"]["reference_output_dir"])
    m3_summary = _completed_reference(root / "nested", NATIVE_M3_MODEL)
    reference_summary = _completed_reference(reference / "nested", NATIVE_RECOVERY_MODEL)
    m3_manifest = json.loads((root / "nested/nested_run_manifest.json").read_text())
    reference_manifest = json.loads((reference / "nested/nested_run_manifest.json").read_text())
    reused = m3_manifest.get("native_frozen_payload_reuse", {})
    if not reused.get("all_numerical_arrays_reused_without_changes") or reused.get("original_payload_sha256") != reference_manifest.get("payload_sha256"):
        raise ValueError("Native comparison requires the exact original native8 numerical payload, not merely an equal source count.")
    count_key = "resolved_source_count_after_quality"
    if count_key not in m3_summary or count_key not in reference_summary or m3_summary[count_key] != reference_summary[count_key]:
        raise ValueError("Native M3 and native8 do not contain the same quality-selected source count.")
    output = root / "native_M3_comparison"
    output.mkdir(parents=True, exist_ok=True)
    low = float(cfg.get("native_recovery", {}).get("truth_radial_bins_kpc", [7.4])[0])
    high = float(cfg["analysis"]["radial_domain"]["R_max_kpc"])
    radii = np.linspace(low, high, 220, endpoint=False)
    threshold = float(cfg.get("native_recovery", {}).get("phase_amplitude_min_kpc", 0.15))
    results = {}
    metadata = {}
    for model, directory in ((NATIVE_RECOVERY_MODEL, reference / "nested"), (NATIVE_M3_MODEL, root / "nested")):
        results[model], metadata[model] = _curves(directory, model, radii)
    phase_center = results[NATIVE_RECOVERY_MODEL]["phase"][2, len(radii) // 2]
    for curves in results.values():
        curves["phase"] = np.unwrap(curves["phase"], axis=1)
        curves["phase"] += 2 * np.pi * np.round((phase_center - curves["phase"][2, len(radii) // 2]) / (2 * np.pi))
    table = pd.DataFrame({"R_kpc": radii})
    for model, curves in results.items():
        prefix = "native8" if model == NATIVE_RECOVERY_MODEL else "native_M3"
        for name, values in curves.items():
            for label, row in zip(QUANTILES, values):
                table[f"{prefix}_{name}_{label}"] = row
        table[f"{prefix}_phase_supported"] = curves["amplitude"][2] >= threshold
    table.to_csv(output / "native_M3_vs_8D_curves.csv", index=False)
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.5), sharex=True)
    specifications = ((NATIVE_RECOVERY_MODEL, "#1d4ed8", "Native 8D"), (NATIVE_M3_MODEL, "#d97706", "Native M3 (6D)"))
    for letter, ax, name, label in zip("abc", axes, ("amplitude", "phase", "height"), (r"Warp amplitude", r"Warp phase", r"Effective single-$\mathrm{sech}^2$ scale")):
        for model, colour, _ in specifications:
            q = results[model][name].copy()
            if name == "phase":
                q = np.degrees(q)
                q[:, results[model]["amplitude"][2] < threshold] = np.nan
            ax.fill_between(radii, q[0], q[4], color=colour, alpha=0.12, linewidth=0)
            ax.fill_between(radii, q[1], q[3], color=colour, alpha=0.27, linewidth=0)
            ax.plot(radii, q[2], color=colour, linewidth=1.7)
        ax.text(0.02, 0.96, label, transform=ax.transAxes, va="top", fontsize=10)
        panel_label(ax, letter)
        ax.set_ylabel({"amplitude": r"$A(R)\;[\mathrm{kpc}]$", "phase": r"$\phi_{\rm w}(R)\;[\mathrm{deg}]$", "height": r"$h_z(R)\;[\mathrm{kpc}]$"}[name])
        ax.grid(alpha=0.15)
    axes[0].legend(handles=[Line2D([], [], color=c, label=l) for _, c, l in specifications] + [Patch(facecolor="#999999", alpha=0.27, label="68% credible"), Patch(facecolor="#999999", alpha=0.12, label="95% credible")], loc="upper left", bbox_to_anchor=(0, 1.28), ncol=2, frameon=False, fontsize=9)
    axes[-1].set(xlabel=r"$R\;[\mathrm{kpc}]$", xlim=(low, high))
    fig.tight_layout()
    save_figure_pdf(fig, output / "native_M3_vs_8D_morphology.pdf")
    plt.close(fig)
    _m3_marginals(root / "nested", output / "native_M3_posterior_marginals.pdf")
    parameters = []
    for model, summary in ((NATIVE_RECOVERY_MODEL, reference_summary), (NATIVE_M3_MODEL, m3_summary)):
        for name, stats in summary.get("posterior_parameters", {}).items():
            parameters.append({"model": model, "parameter": name, **stats})
    pd.DataFrame(parameters).to_csv(output / "native_model_parameter_summaries.csv", index=False)
    status = {
        "version": VERSION,
        "same_native_catalogue": True,
        "same_numerical_coordinate_and_selection_arrays": True,
        "original_payload_sha256": reused["original_payload_sha256"],
        "quality_selected_sources": m3_summary[count_key],
        "formal_radial_domain_kpc": [0.0, high],
        "display_radial_domain_kpc": [low, high],
        "phase_amplitude_min_kpc": threshold,
        "models": [NATIVE_RECOVERY_MODEL, NATIVE_M3_MODEL],
        "posterior_curve_quantile_method": POSTERIOR_CURVE_QUANTILE_METHOD,
        "posterior_metadata": metadata,
        "native8_reference_recomputed": False,
        "cross_model_evidence_comparison_authorized": False,
        "bayes_factors_reported": False,
        "injected_truth_or_closure_claim": False,
        "transfer_manifest_sha256": cfg["native_comparison"]["transfer_manifest_sha256"],
        "native8_summary_sha256": sha256(reference / "nested" / f"nested_summary_{NATIVE_RECOVERY_MODEL}.json"),
        "interpretation": "Compare common A(R), phase(R) and h_z(R), not A0 with A20 or h0 with h_ref. M3 changes both phase flexibility and flare functional form; posterior-shape gates alone do not authorize a Bayes factor.",
    }
    (output / "native_model_comparison_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    (output / "CAPTION.txt").write_text(
        "Selection-corrected posteriors for the same native simulated DWD catalogue. "
        "Blue: native 8D, power-law warp with a radial phase twist and exponential flare. "
        "Orange: native M3 (6D), fixed-phase power-law warp with a fixed polynomial flare shape and free normalization. "
        "Lines show posterior medians and bands show pointwise 68% and 95% credible intervals from all weighted nested samples. "
        f"Both formal fits use 0 <= R < {high:g} kpc, with a common displayed interval {low:g} <= R < {high:g} kpc. "
        f"Each phase curve appears only where its model's posterior-median amplitude is at least {threshold:g} kpc. "
        "These are model-dependent effective morphology estimates, not closure curves around an injected native truth. "
        "No native Bayes factor is inferred from the individual posterior-shape audits.\n", encoding="utf-8")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(make_native_model_comparison(load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()
