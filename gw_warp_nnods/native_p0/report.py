"""Separate P0 comparison products; never overwrite publication figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .core import Prepared, components, density_at, names, survival, weighted_quantile
from .event_audit import METHOD
from .runner import _draw_table
from .shared import atomic_json, contract, data_paths


def curves(theta, R, reference=8.178):
    theta = np.atleast_2d(theta)
    amplitude = theta[:, 1, None] * (np.maximum(R[None, :] - theta[:, 2, None], 0) / reference) ** theta[:, 3, None]
    phase = theta[:, 4, None] + theta[:, 5, None] * (R[None, :] - reference)
    height = theta[:, 6, None] * np.exp(np.clip((R[None, :] - reference) / theta[:, 7, None], -50, 50))
    return amplitude, phase, height


def thickness_factor(theta, probability):
    if len(theta) == 8:
        return np.arctanh(probability)
    epsilon, kappa = theta[8:]
    return brentq(lambda x: (1-epsilon)*np.tanh(x) + epsilon*np.tanh(x/kappa) - probability,
                  0., kappa*np.arctanh(probability) * 1.001)


def summarize_curves(label, samples, weights, R, reference, *, mode=False):
    A, phase, h = curves(samples, R, reference)
    a, b = A*np.cos(phase), -A*np.sin(phase)
    mad = h * np.array([thickness_factor(t, .5) for t in samples])[:, None]
    width = h * np.array([thickness_factor(t, .68) for t in samples])[:, None]
    rows = []
    for j, radius in enumerate(R):
        phase_centre = np.angle(np.sum(weights*np.exp(1j*phase[:, j])))
        unwrapped = phase_centre + np.angle(np.exp(1j*(phase[:, j]-phase_centre)))
        for quantity, values in (("amplitude_kpc", A[:, j]), ("phase_rad", unwrapped),
                                 ("sine_coefficient_kpc", a[:, j]), ("cosine_coefficient_kpc", b[:, j]),
                                 ("h_narrow_kpc" if samples.shape[1] == 10 else "h_single_kpc", h[:, j]),
                                 ("MAD_kpc", mad[:, j]), ("central68_halfwidth_kpc", width[:, j])):
            q = weighted_quantile(values, weights, [.16, .5, .84])
            rows.append({"case": label, "R_kpc": float(radius), "quantity": quantity,
                         "q16": None if mode else float(q[0]), "median_or_mode": float(q[1]),
                         "q84": None if mode else float(q[2]), "is_joint_mode": mode,
                         "phase_resultant": float(abs(np.sum(weights*np.exp(1j*phase[:, j])))) if quantity == "phase_rad" else None,
                         "phase_convention": "circularly unwrapped about weighted mean; use coefficients when warp is weak" if quantity == "phase_rad" else None})
    return rows


def _checked(path, signature):
    value = json.loads(Path(path).read_text())
    if value["contract"] != signature or not value.get("scientific_valid"):
        raise ValueError(f"Unvalidated or incompatible P0 result: {path}")
    return value


def predictive_one(data, theta, profile, edges, thresholds):
    """True-coordinate conditional tail diagnostic, not replicated noisy data.

    Parent geometry is empirical and fixed. Active parents use positive,
    self-normalized importance sampling with the preserved proposal. Stable
    detected parents use the same constant-selection approximation as alpha,
    with their vertical integral evaluated analytically.
    """
    nb, nt = len(edges)-1, len(thresholds)
    S, K = data.selection_Z.shape[1:]
    parent_bin = np.searchsorted(edges, data.parent_R, side="right") - 1
    truth_bin = np.searchsorted(edges, data.truth_R, side="right") - 1
    _, height = components(theta, data.parent_R, data.parent_phi, data.reference)
    mu, _ = components(theta, data.truth_R, data.truth_phi, data.reference)
    residual = abs(data.truth_Z - mu)
    numerator, denominator = np.zeros((nb, nt)), np.zeros(nb)
    parent_tail, empirical = np.full((nb, nt), np.nan), np.full((nb, nt), np.nan)
    for j in range(nb):
        mask = parent_bin == j
        selected = truth_bin == j
        if mask.any():
            parent_tail[j] = survival(theta, profile, thresholds[None, :], height[mask, None]).mean(axis=0)
        if selected.any():
            empirical[j] = (residual[selected, None] > thresholds).mean(axis=0)
        stable = mask & data.stable_full
        denominator[j] += stable.sum()
        if stable.any():
            numerator[j] += survival(theta, profile, thresholds[None, :], height[stable, None]).sum(axis=0)
    for start in range(0, len(data.active_parent), data.chunk):
        sl = slice(start, start+data.chunk)
        mu, h = components(theta, data.selection_R[sl], data.selection_phi[sl], data.reference)
        dz = abs(data.selection_Z[sl] - mu[:, None, None])
        lw = density_at(theta, profile, data.selection_Z[sl], mu[:, None, None], h[:, None, None]) - data.selection_logq[sl]
        if not np.isfinite(lw).all() or lw.max() > 700:
            raise FloatingPointError("Invalid predictive importance weights")
        w = np.exp(lw)*data.selection_full[sl]/(S*K)
        bins = parent_bin[data.active_parent[sl]]
        for j in range(nb):
            keep = bins == j
            denominator[j] += w[keep].sum()
            for k, threshold in enumerate(thresholds):
                numerator[j, k] += np.sum(w[keep]*(dz[keep] > threshold))
    selected_tail = np.divide(numerator, denominator[:, None], out=np.full_like(numerator, np.nan),
                              where=denominator[:, None] > 0)
    return parent_tail, selected_tail, empirical


def predictive(cfg, datasets, output):
    data = Prepared.load(Path(cfg["output_dir"])/"prepared", chunk=cfg["parallel"]["selection_parent_chunk"])
    edges = np.array([0., 7.4, 10., 12., 14., 16.])
    thresholds = np.asarray(cfg["analysis"]["tail_thresholds_kpc"])
    count = int(cfg["analysis"]["predictive_draws"])
    rows = []
    for label, profile, samples, weights, mode in datasets:
        if mode or label not in {"native8_gw", "mixture10_gw"}:
            continue
        indices = np.minimum(np.searchsorted(np.cumsum(weights), (np.arange(count)+.5)/count), len(samples)-1)
        unique, frequency = np.unique(indices, return_counts=True)
        mass = frequency/count
        values = [predictive_one(data, samples[i], profile, edges, thresholds) for i in unique]
        print(f"[P0 analysis] conditional predictive: {label}, {len(unique)} draws", flush=True)
        for source, v in zip(("parent_expected", "selected_expected", "selected_empirical_residual"),
                             np.moveaxis(np.asarray(values), 1, 0)):
            for j in range(len(edges)-1):
                for k, threshold in enumerate(thresholds):
                    finite = np.isfinite(v[:, j, k])
                    q = weighted_quantile(v[finite, j, k], mass[finite], [.16, .5, .84]) if finite.any() else [None]*3
                    rows.append({"case": label, "diagnostic": source, "R_lo_kpc": edges[j], "R_hi_kpc": edges[j+1],
                                 "absolute_residual_threshold_kpc": threshold, "q16": q[0], "median": q[1], "q84": q[2]})
    pd.DataFrame(rows).to_csv(output/"conditional_tail_diagnostics.csv", index=False)


def analyze(cfg):
    root, signature = Path(cfg["output_dir"]), contract(cfg)
    _, files = data_paths(cfg["data_dir"], cfg.get("native_base"))
    datasets = []
    points, weights = _draw_table(files["baseline/nested_samples_native_twisted_warp_flare.csv"], "single")
    datasets.append(("native8_gw", "single", points, weights, False))
    tail = _checked(root/"tail/posterior/summary.json", signature)
    if tail.get("postcheck", {}).get("event_audit_method") != METHOD:
        raise ValueError("Run the complete event-integral tail_postcheck before P0 analysis")
    points, weights = _draw_table(root/"tail/posterior/samples.csv", "double")
    datasets.append(("mixture10_gw", "double", points, weights, False))
    for case, label, profile in (("reference", "native8_selected_truth_joint_mode", "single"),
                                  ("parent", "native8_parent_projection_joint_mode", "single"),
                                  ("tail_reference", "mixture10_selected_truth_joint_mode", "double")):
        if case == "tail_reference" and not cfg["with_mixture_reference"]:
            continue
        mode = _checked(root/case/"mode.json", signature)
        datasets.append((label, profile, np.array([mode["theta"]]), np.ones(1), True))
    if cfg["with_truth_posterior"]:
        _checked(root/"truth/posterior/summary.json", signature)
        points, weights = _draw_table(root/"truth/posterior/samples.csv", "single")
        datasets.append(("native8_selected_truth_posterior", "single", points, weights, False))
    output = root/"analysis"
    output.mkdir(parents=True, exist_ok=True)
    R = np.unique(np.r_[np.linspace(7.4, 16, 87), cfg["analysis"]["radii_kpc"]])
    records = []
    for label, profile, points, weights, mode in datasets:
        records += summarize_curves(label, points, weights, R, cfg["reference_radius_kpc"], mode=mode)
    table = pd.DataFrame(records)
    table.to_csv(output/"curves_pointwise.csv", index=False)
    exact = table[table.R_kpc.isin(cfg["analysis"]["radii_kpc"])].copy()
    exact.to_csv(output/"comparison_R10_R12_R14.csv", index=False)
    shifts = []
    for R0 in cfg["analysis"]["radii_kpc"]:
        for quantity in ("amplitude_kpc", "phase_rad", "sine_coefficient_kpc", "cosine_coefficient_kpc", "MAD_kpc", "central68_halfwidth_kpc"):
            rows = exact[(exact.R_kpc == R0) & (exact.quantity == quantity)].set_index("case")
            base, alt = rows.loc["native8_gw"], rows.loc["mixture10_gw"]
            half = (base.q84-base.q16)/2
            delta = alt.median_or_mode-base.median_or_mode
            if quantity == "phase_rad":
                delta = np.angle(np.exp(1j*delta))
            ref = rows.loc["native8_selected_truth_joint_mode"].median_or_mode
            reference_delta = base.median_or_mode-ref
            if quantity == "phase_rad":
                reference_delta = np.angle(np.exp(1j*reference_delta))
            shifts.append({"R_kpc": R0, "quantity": quantity, "mixture_minus_native8": delta,
                           "shift_over_native8_halfwidth68": delta/half if half > 0 else None,
                           "mixture_to_native8_interval_width_ratio": (alt.q84-alt.q16)/(2*half) if half > 0 else None,
                           "native8_gw_minus_selected_truth_joint_mode": reference_delta,
                           "reference_offset_over_native8_halfwidth68": reference_delta/half if half > 0 else None,
                           "offset_semantics": "conditional same-catalogue discrepancy, not repeated-realization bias or coverage"})
    pd.DataFrame(shifts).to_csv(output/"model_shifts_and_reference_offsets.csv", index=False)
    predictive(cfg, datasets, output)
    plot(table, output)
    result = {"contract": signature, "scientific_valid": True, "cross_model_evidence_authorized": False,
              "reference_is_injected_truth": False, "mode_intervals_available": False,
              "scope": "same-domain, same-selected-source model sensitivity and joint-coordinate reference",
              "tail_diagnostic": "conditional true-coordinate expectation; posterior intervals exclude predictive count noise and integration error",
              "phase": "circular unwrapping is descriptive; inspect sine/cosine coefficients wherever amplitude is weak",
              "files": sorted(p.name for p in output.iterdir() if p.is_file())}
    atomic_json(output/"analysis_status.json", result)
    return result


def plot(table, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for ax, quantity, ylabel in zip(axes.flat, ("amplitude_kpc", "sine_coefficient_kpc", "cosine_coefficient_kpc", "central68_halfwidth_kpc"),
                                    ("Warp amplitude (kpc)", "Sine coefficient (kpc)", "Cosine coefficient (kpc)", "Central 68% vertical half-width (kpc)")):
        for label, group in table[table.quantity == quantity].groupby("case", sort=False):
            line, = ax.plot(group.R_kpc, group.median_or_mode, label=label, lw=1.3,
                            ls="--" if group.is_joint_mode.iloc[0] else "-")
            if not group.is_joint_mode.iloc[0]:
                ax.fill_between(group.R_kpc, group.q16, group.q84, color=line.get_color(), alpha=.15)
        ax.set(xlabel="Galactocentric radius (kpc)", ylabel=ylabel, xlim=(7.4, 16))
        ax.axvspan(14.9, 16, color=".8", alpha=.25)
    axes[0, 0].legend(fontsize=6)
    for extension in ("pdf", "png"):
        fig.savefig(output/("native_p0_comparison."+extension), dpi=200)
    plt.close(fig)
