"""Standalone six-dimensional native recovery products; no native Bayes factors.

This repeats the native result-presentation workflow for M3's own posterior.
The old 8D numerical inputs may be reused, but its posterior and model-specific
truth-coordinate flare mode are not used as a six-dimensional reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis_domain import restrict_radial_analysis
from .catalogue import resolve_catalogue_source
from .likelihood import parameter_names
from .model_registry import NATIVE_M3_MODEL, inference_case, requested_models
from .native_model_comparison import LABELS, QUANTILES, _completed_reference, _curves, _m3_marginals
from .native_morphology import (
    _native_plot_radial_contract,
    _write_native_effective_comparison,
    native_input_integrity,
    native_parent_truth,
)
from .native_reuse import check_m3_config, require_native_input_caches
from .nested import _require_selection_validation
from .plots import POSTERIOR_CURVE_QUANTILE_METHOD, _posterior_weighted_samples, _weighted_quantile_matrix
from .quality import information_quality_mask
from .utils import load_config

VERSION = "native-M3-independent-effective-morphology-v1"


def _population_layers(parent, detected, cfg):
    """Descriptive, age-blind summaries, using original rather than noisy Z."""
    detected = restrict_radial_analysis(detected, cfg, population="detected")
    quality = detected.loc[information_quality_mask(detected, cfg, require_columns=True)]
    if "source_id" not in parent or "source_id" not in detected:
        raise KeyError("Native descriptive layers require persistent source_id values.")
    parent_ids = parent.source_id.astype(str)
    if parent_ids.duplicated().any() or detected.source_id.astype(str).duplicated().any():
        raise ValueError("Native descriptive layers require unique source_id values.")
    frames = {"full_parent": parent}
    for role, selected in (("snr_detected_truth", detected), ("quality_selected_truth", quality)):
        ids = set(selected.source_id.astype(str))
        frames[role] = parent.loc[parent_ids.isin(ids)]
        if len(frames[role]) != len(ids):
            raise ValueError(f"Cannot match every {role} source to the original native parent.")
    layers = []
    counts = {}
    for role, frame in frames.items():
        bins = native_parent_truth(frame, cfg)
        bins.insert(0, "sample_role", role)
        layers.append(bins)
        counts[role + "_in_descriptive_bins"] = int(bins.n_parent.sum())
    counts["snr_detected_in_formal_domain"] = len(detected)
    counts["quality_selected_in_formal_domain"] = len(quality)
    return pd.concat(layers, ignore_index=True), counts


def _descriptive_curves(truth, radii, phase_center):
    """Connect descriptive bins, without fitting the 8D model to a 6D result.

    Do not extrapolate beyond the supported bin centres. These lines guide the
    eye; neither the MAD height nor a descriptive projection is closure truth.
    """
    truth = truth.sort_values("R_kpc")
    phase = np.unwrap(truth.warp_phase_rad.to_numpy(dtype=float))
    phase += 2 * np.pi * np.round((phase_center - np.median(phase)) / (2 * np.pi))
    return {
        name: np.interp(radii, truth.R_kpc, values, left=np.nan, right=np.nan)
        for name, values in (
            ("amplitude", truth.warp_amplitude_kpc),
            ("phase", phase),
            ("height", truth.scale_height_kpc),
        )
    }


def make_native_m3_analysis(cfg):
    from .main import require_current_fisher_catalogue

    if inference_case(cfg) != "native" or requested_models(cfg) != [NATIVE_M3_MODEL]:
        raise ValueError("Standalone native M3 analysis requires the single native 6D model.")
    if cfg.get("catalogue", {}).get("spatial_mode") != "preserve_input":
        raise ValueError("Native M3 must preserve the original population, not inject a controlled warp.")
    reuse = bool(cfg.get("native_comparison", {}).get("reuse_only"))
    if reuse:
        check_m3_config(cfg)
    _require_selection_validation(cfg)  # M3's own shape gate, never native8's.
    root = Path(cfg["output_dir"])
    nested = root / "nested"
    summary = _completed_reference(nested, NATIVE_M3_MODEL)
    manifest = json.loads((nested / "nested_run_manifest.json").read_text())
    receipt = manifest.get("native_frozen_payload_reuse", {})
    if reuse:
        reference = Path(cfg["native_comparison"]["reference_output_dir"])
        reference_manifest = json.loads((reference / "nested/nested_run_manifest.json").read_text())
        if not receipt.get("all_numerical_arrays_reused_without_changes") or receipt.get("original_payload_sha256") != reference_manifest.get("payload_sha256"):
            raise ValueError("Native M3 numerical-payload reuse provenance does not match the frozen input.")

    parent = pd.read_parquet(root / "intrinsic.parquet")
    embedded = pd.read_parquet(root / "embedded.parquet")
    require_native_input_caches(parent, embedded, cfg)
    integrity = native_input_integrity(parent, embedded)
    if not integrity["original_Z_preserved_exactly"]:
        raise ValueError("Native input Z changed before detector simulation.")
    detected = require_current_fisher_catalogue(root / "detected_with_errors.parquet", cfg)
    layers, counts = _population_layers(parent, detected, cfg)
    if summary.get("resolved_source_count_after_quality") != counts["quality_selected_in_formal_domain"]:
        raise ValueError("Native M3 summary and quality-selected formal-domain source counts differ.")
    truth = layers.loc[layers.sample_role == "full_parent"].copy()
    truth["semantic_role"] = "full_parent_truth_coordinate_descriptive_summary"
    contract = _native_plot_radial_contract(cfg)
    low, high = contract["display_interval_kpc"]
    radii = np.linspace(low, high, 240, endpoint=False)
    curves, meta = _curves(nested, NATIVE_M3_MODEL, radii)
    context_cfg = cfg.get("native_recovery", {}).get("analysis_context", {}) or {}
    threshold = float(context_cfg.get("phase_amplitude_min_kpc", 0.15))
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("The native phase display threshold must be finite and non-negative.")
    descriptive = _descriptive_curves(truth, radii, curves["phase"][2, len(radii) // 2])
    # Only the descriptive population layers are model-independent. In
    # particular, never import the old exponential-flare h0/Rf mode into M3.
    context = {"complete": True, "population_layers": layers, "flare_status": {}}
    output = root / "native_analysis"
    output.mkdir(parents=True, exist_ok=True)
    truth.to_csv(output / "native_parent_descriptive_binned.csv", index=False)
    layers.to_csv(output / "native_population_layers.csv", index=False)
    (output / "native_input_integrity.json").write_text(json.dumps(integrity, indent=2))
    table = pd.DataFrame({"R_kpc": radii})
    for name, values in curves.items():
        for label, row in zip(QUANTILES, values):
            table[f"posterior_{name}_{label}"] = row
        table[f"parent_descriptive_{name}"] = descriptive[name]
    table["phase_display_supported"] = curves["amplitude"][2] >= threshold
    table["vertical_posterior_semantics"] = "selection_conditioned_single_sech2_effective_scale"
    table.to_csv(output / "native_effective_morphology_curves.csv", index=False)
    _write_native_effective_comparison(
        truth, radii, curves, descriptive, context,
        output / "native_effective_morphology_comparison.pdf", contract,
        phase_amplitude_min_kpc=threshold,
    )
    _m3_marginals(nested, output / "native_effective_parameter_marginals.pdf")
    draws, weights, _ = _posterior_weighted_samples(nested, NATIVE_M3_MODEL)
    labels = ("q0p135", "q2p275", "q15p8655", "median", "q84p1345", "q97p725", "q99p865")
    quantiles = _weighted_quantile_matrix(draws, weights, [0.00135, 0.02275, 0.158655, 0.5, 0.841345, 0.97725, 0.99865])
    parameters = pd.DataFrame([
        {"parameter": name, "label": LABELS[name], **dict(zip(labels, quantiles[:, i]))}
        for i, name in enumerate(parameter_names(NATIVE_M3_MODEL))
    ])
    parameters.to_csv(output / "native_posterior_parameter_summary.csv", index=False)
    status = {
        "version": VERSION,
        "scientific_name": "Native simulated-population M3 effective morphology",
        "inference_case": "native", "model": NATIVE_M3_MODEL, "model_dimension": 6,
        "standalone_model_analysis": True,
        "native_input_integrity_pass": True,
        "selection_corrected": True, "nested_scientific_valid": True,
        "independent_selection_shape_gate_pass": True,
        "radial_plot_contract": contract,
        "phase_amplitude_min_kpc": threshold,
        "counts": counts,
        "formal_posterior_median": dict(zip(parameters.parameter, parameters["median"])),
        "posterior_curve_quantile_method": POSTERIOR_CURVE_QUANTILE_METHOD,
        "posterior_samples_used": meta["posterior_curve_samples_used"],
        "posterior_weighted_effective_sample_size": meta["posterior_curve_weighted_effective_sample_size"],
        "frozen_native8_numerical_inputs_reused": reuse,
        "original_payload_sha256": receipt.get("original_payload_sha256") if reuse else None,
        "native8_posterior_used_in_figures": False,
        "native8_model_dependent_flare_reference_reused": False,
        "effective_vertical_reference": None,
        "effective_vertical_reference_policy": "No M3-specific truth-coordinate likelihood fit has been run; panel (d) shows only the formal M3 posterior. The old 8D h0/Rf mode is inapplicable.",
        "descriptive_reference_policy": "Original-coordinate m=1/MAD bins, joined linearly only between supported bin centres; not an 8D descriptive fit or injected truth.",
        "evidence_comparison_performed": False, "bayes_factors_reported": False,
        "injected_truth_or_closure_claim": False, "age_used_in_likelihood": False,
        "products": {
            "morphology_figure": "native_effective_morphology_comparison.pdf",
            "marginal_figure": "native_effective_parameter_marginals.pdf",
            "parameter_summary": "native_posterior_parameter_summary.csv",
            "effective_curves": "native_effective_morphology_curves.csv",
            "descriptive_bins": "native_parent_descriptive_binned.csv",
            "population_layers": "native_population_layers.csv",
            "input_integrity": "native_input_integrity.json",
            "selection_audit": "../selection/selection_convergence.json",
        },
    }
    (output / "native_recovery_status.json").write_text(json.dumps(status, indent=2))
    (output / "CAPTION.txt").write_text(
        "Native M3 (6D) simulated-population effective morphology. "
        "Blue: selection-corrected M3 posterior median with pointwise 68% and 95% credible bands. "
        "(a,b) Original-parent m=1 bins (red) and their descriptive interpolation, not an injected truth. "
        f"Formal fit: {contract['formal_likelihood_fit_interval_kpc'][0]:g} <= R < {contract['formal_likelihood_fit_interval_kpc'][1]:g} kpc; "
        f"common display: {low:g} <= R < {high:g} kpc. "
        f"Phase is displayed only where posterior-median A(R) >= {threshold:g} kpc. "
        "(c) Original-coordinate MAD thickness after local m=1 subtraction for the parent, SNR-detected and quality-selected populations: a selection-imprint context, not the likelihood scale. "
        "(d) Effective single-sech2 flare under M3's fixed polynomial shape. No 8D exponential-flare reference is overlaid. "
        "Marginals use the six M3 parameters, black posterior medians and three blue credible bands, without artificial native truth lines. "
        "All posterior curves/quantiles use all finite weighted nested samples. "
        "These products do not measure stellar ages, claim native injected-parameter closure, or compare native Bayes factors.\n",
        encoding="utf-8",
    )
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--catalogue-source")
    args = parser.parse_args()
    cfg = resolve_catalogue_source(load_config(args.config), args.catalogue_source)
    print(json.dumps(make_native_m3_analysis(cfg), indent=2))


if __name__ == "__main__":
    main()
