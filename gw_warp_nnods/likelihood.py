from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc

from .analysis_domain import radial_analysis_domain, restrict_radial_analysis
from .coordinates import (
    heliocentric_ecliptic_to_galactocentric,
    sun_position_from_config,
)
from .fisher import (
    MEASUREMENT_LIKELIHOOD_COVARIANCE,
    fisher_config_fingerprint,
    require_measurement_likelihood_fisher_config,
)
from .warp_models import (
    UPPAL_FLARE_PIVOT_KPC,
    uppal2024_flare_polynomial,
    uppal2024_flare_shape,
)
from .quality import information_quality_mask
from .posterior_samples import (
    EXTERNAL_POSTERIOR_VERSION,
    external_posterior_enabled,
    load_external_coordinate_posteriors,
)

# Gauss-Hermite quadrature for convolution with the observational Z error.
gh_x, gh_w = hermgauss(16)
gh_w = gh_w / np.sqrt(np.pi)

__LIKELIHOOD_PATCH_VERSION__ = (
    "analytic-carrier-measurement-likelihood-age-blind-native8-v25"
)
LIKELIHOOD_PAYLOAD_VERSION = (
    "analytic-carrier-measurement-likelihood-rqmc-r17-native8-v21"
)
SELECTION_CONTROL_VARIATE_VERSION = (
    "parameter-adaptive-leave-one-scramble-out-parent-logsumexp-v4"
)
OUTER_WARP_REFERENCE_RADIUS_KPC = 20.0
OUTER_WARP_AMPLITUDE_MAX_KPC = 8.0
NATIVE_REFERENCE_RADIUS_KPC = 8.178
NATIVE_AMPLITUDE_SCALE_RADIUS_KPC = 8.178
NATIVE_TWIST_MAX_RAD_PER_KPC = np.deg2rad(20.0)
STRICT_2X2_MODELS = (
    "flat",
    "matched_flare_only",
    "matched_warp_only",
    "matched_static_warp_flare",
)


def likelihood_config_fingerprint(cfg):
    require_measurement_likelihood_fisher_config(cfg)
    nested = cfg.get("nested_sampling", {}) or {}
    cache = nested.get("likelihood_cache", {}) or {}
    selection = cfg.get("selection", {}) or {}
    coordinate_marginalization = copy.deepcopy(
        (cfg.get("inference", {}) or {}).get("coordinate_marginalization", {}) or {}
    )
    external = coordinate_marginalization.get("external_posterior_samples", {}) or {}
    if not bool(external.get("enabled", False)):
        coordinate_marginalization.pop("external_posterior_samples", None)
    payload = {
        "version": LIKELIHOOD_PAYLOAD_VERSION,
        "random_seed": int(cfg.get("random_seed", 1234)),
        "fisher_config_fingerprint": fisher_config_fingerprint(cfg),
        "coordinate_marginalization": coordinate_marginalization,
        "selection": {
            key: value
            for key, value in selection.items()
            if key
            not in {
                "validation",
                "rebuild",
                "compute_pool_if_missing",
            }
        },
        "radial_analysis_domain": radial_analysis_domain(cfg),
        "spatial_model": cfg.get("spatial_model", {}) or {},
        "model_priors": (nested.get("model_priors", {}) or {}),
        "likelihood_cache": {
            key: value
            for key, value in cache.items()
            if key not in {"path", "enabled", "rebuild"}
        },
    }
    if bool(external.get("enabled", False)):
        payload["external_posterior_version"] = EXTERNAL_POSTERIOR_VERSION
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


MODEL_LABELS = {
    "flat": "H0 flat mid-plane + constant height",
    "matched_flare_only": "H1 flat mid-plane + matched polynomial flare (MF)",
    "matched_warp_only": "H2 matched warp + constant height (MW)",
    "matched_static_warp_flare": "H3 matched warp + matched polynomial flare (MWF/M3)",
    "native_twisted_warp_flare": "native recovery: power-law warp + linear phase twist + exponential flare",
}

MODEL_FAMILY = {
    "flat": "control",
    "matched_flare_only": "matched_2x2",
    "matched_warp_only": "matched_2x2",
    "matched_static_warp_flare": "structural",
    "native_twisted_warp_flare": "native_simulated_population_recovery",
}

PARAMETER_NAMES = {
    "flat": ["z0", "ln_h0"],
    "matched_flare_only": ["z0", "ln_h_ref"],
    "matched_warp_only": ["z0", "ln_h_ref", "A20", "beta", "Rw", "phiw"],
    "matched_static_warp_flare": ["z0", "ln_h_ref", "A20", "beta", "Rw", "phiw"],
    "native_twisted_warp_flare": [
        "z0", "A0", "Rw", "beta", "phi0", "k_phi", "h0", "Rf"
    ],
}


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, str(model))


def model_family(model: str) -> str:
    return MODEL_FAMILY.get(model, "custom")


def parameter_names(model: str) -> list[str]:
    return list(PARAMETER_NAMES[model])


def model_prior_contract(cfg=None) -> dict[str, float]:
    """Return and validate the publication prior expressed in physical units."""
    role = "controlled" if cfg is None else str(
        (cfg.get("publication", {}) or {}).get("case", "controlled")
    ).lower()
    expected = (
        {
            "outer_warp_reference_radius_kpc": OUTER_WARP_REFERENCE_RADIUS_KPC,
            "outer_warp_amplitude_min_kpc": 0.0,
            "outer_warp_amplitude_max_kpc": OUTER_WARP_AMPLITUDE_MAX_KPC,
        }
        if role == "controlled"
        else {
            "native_reference_radius_kpc": NATIVE_REFERENCE_RADIUS_KPC,
            "native_amplitude_scale_radius_kpc": NATIVE_AMPLITUDE_SCALE_RADIUS_KPC,
            "native_A0_max_kpc": 8.0,
            "native_Rw_min_kpc": 4.0,
            "native_Rw_max_kpc": 12.0,
            "native_beta_min": 0.2,
            "native_beta_max": 3.5,
            "native_twist_max_rad_per_kpc": NATIVE_TWIST_MAX_RAD_PER_KPC,
            "native_h0_min_kpc": 0.03,
            "native_h0_max_kpc": 5.0,
            "native_Rf_min_kpc": 1.0,
            "native_Rf_max_kpc": 40.0,
        }
    )
    if cfg is None:
        return expected
    configured = (
        (cfg.get("nested_sampling", {}) or {}).get("model_priors", {}) or {}
    )
    for key, value in expected.items():
        if key not in configured:
            raise ValueError(f"nested_sampling.model_priors.{key} is required.")
        if not np.isclose(float(configured[key]), value, rtol=0.0, atol=1.0e-12):
            raise ValueError(
                f"nested_sampling.model_priors.{key}={configured[key]!r} does not "
                f"match the implemented publication prior value {value}."
            )
    return expected


def outer_amplitude_to_coefficient(A20, beta, Rw):
    """Convert bounded amplitude at 20 kpc to the internal power-law coefficient."""
    radial_lever = np.maximum(OUTER_WARP_REFERENCE_RADIUS_KPC - np.asarray(Rw, dtype=float), 1.0e-12)
    return np.asarray(A20, dtype=float) / radial_lever ** np.asarray(beta, dtype=float)


def coefficient_to_outer_amplitude(Cw, beta, Rw):
    radial_lever = np.maximum(OUTER_WARP_REFERENCE_RADIUS_KPC - np.asarray(Rw, dtype=float), 0.0)
    return np.asarray(Cw, dtype=float) * radial_lever ** np.asarray(beta, dtype=float)


def matched_m3_reference_theta():
    """Return the fixed injected M3 point used by selection control variates."""
    h_ref = float(
        uppal2024_flare_polynomial(
            np.asarray([UPPAL_FLARE_PIVOT_KPC], dtype=float)
        )[0]
    )
    return np.asarray(
        [
            0.0,
            np.log(h_ref),
            float(coefficient_to_outer_amplitude(0.090, 1.40, 7.358)),
            1.40,
            7.358,
            np.deg2rad(-2.03),
        ],
        dtype=float,
    )


def crossfit_parent_detection_control(
    parent_index,
    scramble_index,
    pdet,
    log_reference_weight,
):
    """Estimate an unbiased leave-one-scramble-out parent control.

    For a held-out scramble ``s``, the control for each parent is its
    importance-weighted detection fraction at the *current* population
    parameter point, evaluated using every other scramble. It is therefore
    independent of the held-out nodes. Since the conditional importance
    weight has known expectation one, subtracting
    ``c_parent(theta) * (weight(theta) - 1)`` preserves the selection
    expectation while adapting the variance reduction across the posterior.
    """
    parent = np.asarray(parent_index, dtype=np.int64)
    scramble = np.asarray(scramble_index, dtype=np.int64)
    detection = np.asarray(pdet, dtype=float)
    logw = np.asarray(log_reference_weight, dtype=float)
    if not (parent.shape == scramble.shape == detection.shape == logw.shape):
        raise ValueError("Selection control arrays must have identical shapes.")
    if parent.ndim != 1 or len(parent) == 0:
        raise ValueError("Selection control requires non-empty one-dimensional arrays.")
    if np.any(parent < 0) or np.any(scramble < 0):
        raise ValueError("Selection parent and scramble indices must be non-negative.")
    if not np.all(np.isfinite(logw)) or float(np.max(logw)) > 700.0:
        raise FloatingPointError(
            "Reference selection importance weights are non-finite or overflow float64."
        )
    if not np.all((detection == 0.0) | (detection == 1.0)):
        raise ValueError("Selection control requires binary hard-detection indicators.")
    parents, parent_code = np.unique(parent, return_inverse=True)
    scrambles, scramble_code = np.unique(scramble, return_inverse=True)
    if len(scrambles) < 2:
        raise ValueError(
            "Leave-one-scramble-out selection control requires at least two scrambles."
        )

    n_parent = len(parents)
    n_scramble = len(scrambles)
    group_code = parent_code * n_scramble + scramble_code
    n_group = n_parent * n_scramble

    def grouped_logsumexp(row_mask):
        """Stable log(sum(exp(logw))) for every parent/scramble group."""
        selected_groups = group_code[row_mask]
        selected_logw = logw[row_mask]
        maxima = np.full(n_group, -np.inf, dtype=float)
        np.maximum.at(maxima, selected_groups, selected_logw)
        scaled = np.exp(selected_logw - maxima[selected_groups])
        sums = np.bincount(
            selected_groups,
            weights=scaled,
            minlength=n_group,
        )
        result = np.full(n_group, -np.inf, dtype=float)
        positive = sums > 0.0
        result[positive] = maxima[positive] + np.log(sums[positive])
        return result.reshape(n_parent, n_scramble)

    # Work in log space until the final bounded ratio. Direct exp(logw)
    # underflows for valid prior-tail points and the subsequent
    # total-minus-held-out subtraction also suffers catastrophic
    # cancellation when the held-out scramble carries the largest weight.
    group_log_denominator = grouped_logsumexp(np.ones(len(parent), dtype=bool))
    group_log_numerator = grouped_logsumexp(detection == 1.0)
    control = np.empty(len(parent), dtype=float)
    for held_out in range(n_scramble):
        mask = scramble_code == held_out
        training_scrambles = np.arange(n_scramble) != held_out
        train_log_denominator = logsumexp(
            group_log_denominator[:, training_scrambles],
            axis=1,
        )
        if np.any(~np.isfinite(train_log_denominator)):
            raise FloatingPointError(
                "Selection control encountered a parent without positive training weight."
            )
        train_log_numerator = logsumexp(
            group_log_numerator[:, training_scrambles],
            axis=1,
        )
        values = np.zeros(n_parent, dtype=float)
        positive_numerator = np.isfinite(train_log_numerator)
        values[positive_numerator] = np.exp(
            np.minimum(
                train_log_numerator[positive_numerator]
                - train_log_denominator[positive_numerator],
                0.0,
            )
        )
        values = np.clip(values, 0.0, 1.0)
        control[mask] = values[parent_code[mask]]
    if not np.all(np.isfinite(control)):
        raise FloatingPointError("Selection control produced non-finite values.")
    return np.ascontiguousarray(control)


def selection_active_parent_rows(parent_index, pdet):
    """Return rows belonging to parents with both detected and rejected nodes."""
    parent = np.asarray(parent_index, dtype=np.int64)
    detection = np.asarray(pdet, dtype=float)
    if parent.shape != detection.shape or parent.ndim != 1:
        raise ValueError("Selection parent and detection arrays must be matching vectors.")
    if len(parent) == 0:
        return np.zeros(0, dtype=bool)
    if np.any(parent < 0):
        raise ValueError("Selection parent indices must be non-negative.")
    if not np.all((detection == 0.0) | (detection == 1.0)):
        raise ValueError("Selection activity requires binary hard detections.")
    _, parent_code = np.unique(parent, return_inverse=True)
    counts = np.bincount(parent_code)
    detected = np.bincount(parent_code, weights=detection)
    active_parent = (detected > 0.0) & (detected < counts)
    return np.ascontiguousarray(active_parent[parent_code])


@dataclass
class LikelihoodPayload:
    """Numpy-only GW-observable resolved and selection likelihood payload.

    Simulation stellar ages are deliberately absent: they are not GW
    observables and must not enter either event coordinate weights or the
    selection normalization.
    """

    R: np.ndarray
    phi: np.ndarray
    Z: np.ndarray
    sigma_Z: np.ndarray
    coordinate_R_samples: np.ndarray | None = None
    coordinate_phi_samples: np.ndarray | None = None
    coordinate_Z_samples: np.ndarray | None = None
    coordinate_log_weights: np.ndarray | None = None
    coordinate_marginalization_method: str = "none"
    coordinate_covariance_semantics: str = MEASUREMENT_LIKELIHOOD_COVARIANCE
    parent_prior_method: str = "none"
    config_fingerprint: str = ""
    coordinate_source_chunk_size: int = 128
    n_resolved_before_quality: int = 0
    n_resolved_after_quality: int = 0
    inj_R: np.ndarray | None = None
    inj_phi: np.ndarray | None = None
    inj_Z: np.ndarray | None = None
    inj_logq_Z: np.ndarray | None = None
    inj_pdet: np.ndarray | None = None
    inj_parent_index: np.ndarray | None = None
    inj_scramble_index: np.ndarray | None = None
    inj_stable_sum: float = 0.0
    n_inj_total: int = 0
    alpha_chunk_size: int = 500_000

    @property
    def has_selection(self) -> bool:
        return (
            self.inj_R is not None
            and self.inj_phi is not None
            and self.inj_Z is not None
            and self.inj_logq_Z is not None
            and self.inj_pdet is not None
            and self.inj_parent_index is not None
            and self.inj_scramble_index is not None
            and self.n_inj_total > 0
        )

    @property
    def has_coordinate_samples(self) -> bool:
        return (
            self.coordinate_R_samples is not None
            and self.coordinate_phi_samples is not None
            and self.coordinate_Z_samples is not None
            and self.coordinate_R_samples.ndim == 2
            and self.coordinate_R_samples.shape == self.coordinate_phi_samples.shape
            and self.coordinate_R_samples.shape == self.coordinate_Z_samples.shape
            and self.coordinate_log_weights is not None
            and self.coordinate_log_weights.shape
            in {
                (self.coordinate_R_samples.shape[1],),
                self.coordinate_R_samples.shape,
            }
        )


def _as_float_array(x, default=None, n: int | None = None) -> np.ndarray:
    if x is None:
        if default is None:
            raise ValueError("Missing required array and no default was provided.")
        if n is None:
            return np.ascontiguousarray(np.asarray(default, dtype=float))
        return np.ascontiguousarray(np.full(n, default, dtype=float))
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0 and n is not None:
        arr = np.full(n, float(arr), dtype=float)
    return np.ascontiguousarray(arr)


def _first_column(df, names, default=None, required: bool = False):
    for name in names:
        if name in df:
            return df[name].to_numpy(dtype=float)
    lower_map = {str(c).lower(): c for c in df.columns}
    for name in names:
        key = str(name).lower()
        if key in lower_map:
            return df[lower_map[key]].to_numpy(dtype=float)
    if required:
        raise KeyError(f"Missing required column; tried aliases {tuple(names)!r}")
    return default


def _observational_covariance_array(det) -> np.ndarray | None:
    """Read q=(lnD, theta_ecl, phi_ecl) covariance from the Network Fisher."""
    names = (
        "cov_lnD_lnD",
        "cov_lnD_theta_ecl_rad",
        "cov_lnD_phi_ecl_rad",
        "cov_theta_ecl_theta_ecl_rad2",
        "cov_theta_ecl_phi_ecl_rad2",
        "cov_phi_ecl_phi_ecl_rad2",
    )
    detector_names = (
        "cov_lnD_lnD_Network",
        "cov_lnD_theta_Network",
        "cov_lnD_phi_Network",
        "cov_theta_theta_Network",
        "cov_theta_phi_Network",
        "cov_phi_phi_Network",
    )
    chosen = detector_names if all(name in det for name in detector_names) else names
    if not all(name in det for name in chosen):
        return None
    values = [det[name].to_numpy(dtype=float) for name in chosen]
    cov = np.zeros((len(det), 3, 3), dtype=float)
    cov[:, 0, 0] = values[0]
    cov[:, 0, 1] = cov[:, 1, 0] = values[1]
    cov[:, 0, 2] = cov[:, 2, 0] = values[2]
    cov[:, 1, 1] = values[3]
    cov[:, 1, 2] = cov[:, 2, 1] = values[4]
    cov[:, 2, 2] = values[5]
    if not np.all(np.isfinite(cov)):
        raise ValueError("Coordinate marginalization received non-finite lnD/theta/phi covariance.")
    cov = 0.5 * (cov + np.swapaxes(cov, 1, 2))
    spectrum = np.linalg.eigvalsh(cov)
    scale = np.maximum(np.max(np.abs(spectrum), axis=1), 1.0)
    if np.any(spectrum[:, 0] < -1.0e-10 * scale):
        raise ValueError("Coordinate marginalization received a non-positive lnD/theta/phi covariance.")
    return cov


def _canonicalize_ecliptic_angles(theta, phi):
    theta = np.mod(np.asarray(theta, dtype=float), 2.0 * np.pi)
    phi = np.asarray(phi, dtype=float).copy()
    reflected = theta > np.pi
    theta[reflected] = 2.0 * np.pi - theta[reflected]
    phi[reflected] += np.pi
    return theta, np.mod(phi, 2.0 * np.pi)


def _information_quality_mask(df, cfg):
    return information_quality_mask(df, cfg, require_columns=True)


def _chirp_mass_values(df):
    direct = _first_column(
        df,
        (
            "chirp_mass_from_f_fdot_msun_Network",
            "chirp_mass",
            "chirp_mass_msun",
            "Mc",
            "Mchirp",
        ),
        default=None,
    )
    if direct is not None:
        return np.asarray(direct, dtype=float)
    m1 = _first_column(df, ("mass_1", "m1", "M1"), default=None)
    m2 = _first_column(df, ("mass_2", "m2", "M2"), default=None)
    if m1 is None or m2 is None:
        return np.ones(len(df), dtype=float)
    m1, m2 = np.asarray(m1, dtype=float), np.asarray(m2, dtype=float)
    return (m1 * m2) ** (3.0 / 5.0) / np.maximum(m1 + m2, np.finfo(float).tiny) ** (1.0 / 5.0)


def _strict_quantile_edges(values, n_bins):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if n_bins <= 1 or values.size < 2:
        return np.array([-np.inf, np.inf])
    edges = np.quantile(values, np.linspace(0.0, 1.0, int(n_bins) + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.maximum.accumulate(edges)
    keep = np.r_[True, np.diff(edges) > 1.0e-12]
    edges = edges[keep]
    return edges if len(edges) >= 2 else np.array([-np.inf, np.inf])


def _bin_index(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def _parent_prior_log_weights(det, parent, sample_R, sample_phi, sample_lnD, sample_theta, base_log_weights, cfg):
    """Empirical p0(R,phi|f,Mc_GW) weights for each coordinate node."""
    pcfg = (((cfg.get("inference", {}) or {}).get("coordinate_marginalization", {}) or {}).get(
        "parent_prior", {}
    ) or {})
    if not bool(pcfg.get("enabled", True)):
        return np.broadcast_to(base_log_weights[None, :], sample_R.shape).copy(), "disabled"
    if parent is None or len(parent) == 0:
        if bool(pcfg.get("strict", True)):
            raise ValueError(
                "Parent-population coordinate weighting requires the empirical "
                "parent catalogue. Pass parent_population even when the "
                "event-only pilot does not use a selection pool."
            )
        return np.broadcast_to(base_log_weights[None, :], sample_R.shape).copy(), "missing-parent-fallback"

    sm = cfg.get("spatial_model", {}) or {}
    vt = sm.get("vertical_transform", {}) or {}
    R_edges = np.asarray(pcfg.get("R_bins_kpc", vt.get("R_bins_kpc", [0, 4, 6, 8, 10, 12, 15, 20])), dtype=float)
    if R_edges.ndim != 1 or len(R_edges) < 2 or not np.all(np.diff(R_edges) > 0):
        raise ValueError("parent_prior.R_bins_kpc must be strictly increasing.")
    phi_bins = int(pcfg.get("phi_bins", 24))
    phi_edges = np.linspace(0.0, 2.0 * np.pi, phi_bins + 1)

    parent_f = np.log(np.maximum(_first_column(parent, ("f_gw", "f0", "frequency"), default=np.ones(len(parent))), np.finfo(float).tiny))
    det_f = np.log(np.maximum(_first_column(det, ("f_gw", "f0", "frequency"), default=np.ones(len(det))), np.finfo(float).tiny))
    parent_mc = np.log(np.maximum(_chirp_mass_values(parent), np.finfo(float).tiny))
    det_mc = np.log(np.maximum(_chirp_mass_values(det), np.finfo(float).tiny))
    f_edges = _strict_quantile_edges(parent_f, int(pcfg.get("frequency_quantile_bins", 4)))
    mc_edges = _strict_quantile_edges(parent_mc, int(pcfg.get("chirp_mass_quantile_bins", 3)))

    nf, nm = len(f_edges) - 1, len(mc_edges) - 1
    parent_group = _bin_index(parent_f, f_edges) * nm + _bin_index(parent_mc, mc_edges)
    det_group = _bin_index(det_f, f_edges) * nm + _bin_index(det_mc, mc_edges)
    n_groups = nf * nm

    parent_R = _first_column(
        parent,
        ("R_original_kpc", "R_kpc", "R", "Rgal_kpc"),
        default=None,
    )
    parent_phi = _first_column(
        parent,
        ("phi_rad", "phigal_rad", "phi"),
        default=None,
    )
    if parent_R is None or parent_phi is None:
        if {"xGx", "yGx"}.issubset(parent.columns):
            parent_x = parent["xGx"].to_numpy(dtype=float)
            parent_y = parent["yGx"].to_numpy(dtype=float)
            parent_R = np.hypot(parent_x, parent_y)
            parent_phi = np.arctan2(parent_y, parent_x)
        else:
            raise KeyError(
                "The empirical parent catalogue requires R/phi coordinates; "
                "expected R_original_kpc/phi_rad, R_kpc/phi_rad, or xGx/yGx."
            )
    parent_phi = np.mod(parent_phi, 2.0 * np.pi)
    r_index = _bin_index(parent_R, R_edges)
    p_index = _bin_index(parent_phi, phi_edges)
    counts = np.zeros((n_groups, len(R_edges) - 1, phi_bins), dtype=float)
    np.add.at(counts, (parent_group, r_index, p_index), 1.0)
    global_counts = np.sum(counts, axis=0)
    global_probability = (global_counts + 0.5) / (np.sum(global_counts) + 0.5 * global_counts.size)
    shrinkage = float(pcfg.get("shrinkage_count", 200.0))
    group_total = np.sum(counts, axis=(1, 2))
    probability = (counts + shrinkage * global_probability[None, :, :]) / (
        group_total[:, None, None] + shrinkage
    )
    cell_area = np.diff(R_edges)[:, None] * np.diff(phi_edges)[None, :]
    density = probability / cell_area[None, :, :]

    node_r = _bin_index(sample_R, R_edges)
    node_p = _bin_index(np.mod(sample_phi, 2.0 * np.pi), phi_edges)
    node_density = density[det_group[:, None], node_r, node_p]
    outside_R = (sample_R < R_edges[0]) | (sample_R > R_edges[-1])
    outside_policy = str(pcfg.get("outside_domain", "zero")).lower()
    if outside_policy != "zero":
        raise ValueError(
            "Publication parent-prior support must use outside_domain: zero; "
            "density floors are not a valid boundary treatment."
        )
    if np.any(outside_R):
        node_density = node_density.copy()
        node_density[outside_R] = 0.0
    # p0 is stored per dR dphi and ptheta per dZ.  Convert that population
    # density to q=(lnD,theta,phi_ecl) using |d(R,phi,Z)/dq|=D^3 sin(theta)/R.
    log_jacobian = (
        3.0 * sample_lnD
        + np.log(np.maximum(np.sin(sample_theta), np.finfo(float).tiny))
        - np.log(np.maximum(sample_R, np.finfo(float).tiny))
    )
    log_density = np.full(node_density.shape, -np.inf, dtype=float)
    positive_density = node_density > 0.0
    log_density[positive_density] = np.log(node_density[positive_density])
    raw = base_log_weights[None, :] + log_density + log_jacobian
    unsupported = ~np.any(np.isfinite(raw), axis=1)
    if np.any(unsupported):
        source_rows = np.flatnonzero(unsupported)
        preview = ", ".join(map(str, source_rows[:8]))
        raise ValueError(
            "The empirical parent prior gives zero support to every coordinate node for "
            f"{len(source_rows)} resolved source(s), beginning with rows {preview}. "
            "Increase the R support or the scrambled-Sobol node count; do not restore an "
            "arbitrary outside-domain density floor."
        )
    raw -= logsumexp(raw, axis=1, keepdims=True)
    method = (
        f"empirical_hist_p0(R,phi|f,Mc_GW):Rbins={len(R_edges)-1},phibins={phi_bins},"
        f"groups={n_groups},shrinkage={shrinkage:g},outside={outside_policy}"
    )
    return np.ascontiguousarray(raw), method


def _coordinate_standard_normal_nodes(mc, cfg):
    """Return deterministic standard-normal nodes and normalized log weights."""
    method = str(mc.get("method", "scrambled_sobol")).lower().replace("-", "_")
    if method == "scrambled_sobol":
        rqmc = mc.get("scrambled_sobol", {}) or {}
        scrambles = int(rqmc.get("scrambles", 8))
        nodes_per_scramble = int(rqmc.get("nodes_per_scramble", 128))
        if scrambles < 2:
            raise ValueError("coordinate_marginalization.scrambled_sobol.scrambles must be at least 2.")
        if nodes_per_scramble < 2 or nodes_per_scramble & (nodes_per_scramble - 1):
            raise ValueError(
                "coordinate_marginalization.scrambled_sobol.nodes_per_scramble must be a power of two."
            )
        seed0 = int(cfg.get("random_seed", 1234)) + int(rqmc.get("seed_offset", 271828))
        unit_nodes = []
        for scramble in range(scrambles):
            engine = qmc.Sobol(d=3, scramble=True, seed=seed0 + scramble)
            unit_nodes.append(engine.random_base2(int(np.log2(nodes_per_scramble))))
        unit = np.vstack(unit_nodes)
        # ndtri(0/1) is infinite. Scrambled Sobol should not emit endpoints, but
        # clipping keeps the payload finite across SciPy implementations.
        eps = np.finfo(float).eps
        standard = ndtri(np.clip(unit, eps, 1.0 - eps))
        log_weights = np.full(len(standard), -np.log(len(standard)), dtype=float)
        description = (
            "scrambled_Sobol_normal"
            f"_scrambles={scrambles}_nodes_per_scramble={nodes_per_scramble}_nodes={len(standard)}"
        )
        return standard, log_weights, description
    raise ValueError(
        "coordinate_marginalization.method must be 'scrambled_sobol'; "
        "legacy tensor Gauss-Hermite coordinate integration is not supported."
    )


def _fixed_coordinate_samples(det, parent, R, phi, Z, cfg):
    """Build deterministic integration nodes around observations.

    Nodes are placed in ``(lnD, theta_ecl, phi_ecl)`` and transformed
    nonlinearly to ``(R,phi,Z)``. The fixed normal measure is then weighted
    by the empirical parent population ``p0(R,phi|age,f,Mc)``.  Nodes are
    cached, so every nested-sampling likelihood evaluation remains deterministic.
    """
    inference = cfg.get("inference", {}) or {}
    mc = inference.get("coordinate_marginalization", {}) or {}
    if external_posterior_enabled(cfg):
        return load_external_coordinate_posteriors(det, cfg)
    enabled = bool(mc.get("enabled", True))
    observed_columns = {
        "ln_distance_observed",
        "theta_observed_rad",
        "phi_ecl_observed_rad",
        "R_observed_kpc",
        "phi_observed_rad",
        "Z_observed_kpc",
    }
    if not enabled or not observed_columns.issubset(det.columns):
        return None
    if len(det) == 0:
        return None
    cov = _observational_covariance_array(det)
    if cov is None:
        raise ValueError(
            "Publication coordinate marginalization requires the full Network covariance in "
            "(lnD, theta_ecl, phi_ecl); rerun the Fisher stage."
        )

    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 0.0)
    factors = evecs * np.sqrt(evals)[:, None, :]
    standard, log_weights, integration_method = _coordinate_standard_normal_nodes(mc, cfg)
    delta = np.einsum("nij,kj->nki", factors, standard)
    centre = np.column_stack(
        (
            det["ln_distance_observed"].to_numpy(dtype=float),
            det["theta_observed_rad"].to_numpy(dtype=float),
            det["phi_ecl_observed_rad"].to_numpy(dtype=float),
        )
    )
    samples = centre[:, None, :] + delta
    bounds = mc.get("distance_bounds_kpc", [1.0e-4, 500.0])
    dmin, dmax = map(float, bounds)
    raw_lnD = samples[:, :, 0].copy()
    samples[:, :, 0] = np.clip(samples[:, :, 0], np.log(dmin), np.log(dmax))
    clipped_fraction = float(np.mean(raw_lnD != samples[:, :, 0]))
    samples[:, :, 1], samples[:, :, 2] = _canonicalize_ecliptic_angles(
        samples[:, :, 1], samples[:, :, 2]
    )
    sample_R, sample_phi, sample_Z, _, _ = heliocentric_ecliptic_to_galactocentric(
        np.exp(samples[:, :, 0]),
        samples[:, :, 1],
        samples[:, :, 2],
        sun_position_from_config(cfg),
    )
    log_weights, parent_method = _parent_prior_log_weights(
        det,
        parent,
        sample_R,
        sample_phi,
        samples[:, :, 0],
        samples[:, :, 1],
        log_weights,
        cfg,
    )
    method = (
        f"{integration_method}_full_lnD_theta_phi_to_R_phi_Z"
        f"_Dclip={clipped_fraction:.3e}_parent={parent_method}"
    )
    return (
        np.ascontiguousarray(sample_R),
        np.ascontiguousarray(sample_phi),
        np.ascontiguousarray(sample_Z),
        np.ascontiguousarray(log_weights),
        method,
        parent_method,
    )


def build_likelihood_payload(
    det,
    inj=None,
    cfg: dict[str, Any] | None = None,
    *,
    parent_population=None,
) -> LikelihoodPayload:
    cfg = cfg or {}
    covariance_contract = require_measurement_likelihood_fisher_config(cfg)
    ns = cfg.get("nested_sampling", {}) or {}
    lc = ns.get("likelihood_cache", {}) or {}
    alpha_chunk_size = int(lc.get("alpha_chunk_size", ns.get("alpha_chunk_size", 500_000)))
    coordinate_source_chunk_size = int(lc.get("coordinate_source_chunk_size", 128))
    if coordinate_source_chunk_size < 1:
        raise ValueError("nested_sampling.likelihood_cache.coordinate_source_chunk_size must be positive.")

    # The empirical coordinate prior and the selection normalization have
    # different statistical roles.  In particular, an event-only pilot has no
    # selection pool, and a partitioned summary-only pool contains only the
    # active rows needed for alpha(theta), not the complete parent census.
    # Keep the legacy fallback for direct callers, but production workflows
    # pass the preserved intrinsic catalogue explicitly.
    parent = parent_population if parent_population is not None else inj
    parent_is_inj = parent is inj
    if inj is not None and hasattr(inj, "compact_likelihood_frame"):
        inj = inj.compact_likelihood_frame()
        if parent_is_inj:
            parent = inj

    det = restrict_radial_analysis(det, cfg, population="detected")
    if parent is not None:
        parent = restrict_radial_analysis(parent, cfg, population="intrinsic")
    if inj is not None:
        # Partitioned selection datasets are generated from parents already
        # restricted to the formal radial domain.  Filtering only their active
        # compact rows here would invalidate the streamed total-count metadata.
        if not bool(inj.attrs.get("selection_dataset", False)):
            inj = restrict_radial_analysis(inj, cfg, population="selection")
    if len(det) == 0:
        raise ValueError("The configured radial analysis domain removed every resolved source.")
    if inj is not None and len(inj) == 0:
        raise ValueError("The configured radial analysis domain removed every selection injection.")

    n_before_quality = int(len(det))
    quality_mask = _information_quality_mask(det, cfg)
    det = det.loc[quality_mask].reset_index(drop=True)
    n_after_quality = int(len(det))
    if n_after_quality == 0:
        raise ValueError("The configured information-quality cut removed every resolved source.")

    R = _first_column(det, ("R_observed_kpc", "R_kpc", "R", "Rgal_kpc"), required=True)
    phi = _first_column(det, ("phi_observed_rad", "phi_rad", "phigal_rad", "phi", "phigal"), required=True)
    Z = _first_column(det, ("Z_observed_kpc", "Z_kpc", "Z", "z_kpc"), required=True)
    sig = _first_column(det, ("sigma_Z_kpc", "sigma_Z_Network", "sigma_Z", "Z_err_kpc"), default=None)
    if sig is None:
        sig = np.full(len(R), float(lc.get("default_sigma_Z_kpc", 0.2)), dtype=float)
    inj_values = None
    if inj is not None:
        qcfg = ((cfg.get("selection", {}) or {}).get("information_quality", {}) or {})
        if bool(qcfg.get("enabled", False)):
            expected_mode = "hard_network_snr_plus_exact_fisher_information_quality"
            if "selection_mode" not in inj or set(inj["selection_mode"].astype(str).unique()) != {expected_mode}:
                raise ValueError(
                    "Selection injections do not carry the exact Fisher information-quality cut used by the data."
                )
            required_quality = {"pdet_snr", "information_quality_pass"}
            if not required_quality.issubset(inj.columns):
                raise ValueError("Selection pool is missing pdet_snr/information_quality_pass closure fields.")
            expected_pdet = (
                inj["pdet_snr"].to_numpy(dtype=bool)
                & inj["information_quality_pass"].to_numpy(dtype=bool)
            )
            actual_pdet = inj["pdet"].to_numpy(dtype=bool)
            if not np.array_equal(expected_pdet, actual_pdet):
                raise ValueError("Selection pdet is inconsistent with the shared SNR+information-quality cut.")
        inj_values = {
            "R": _first_column(inj, ("R_kpc", "R", "Rgal_kpc"), required=True),
            "phi": _first_column(inj, ("phi_rad", "phigal_rad", "phi", "phigal"), required=True),
            "Z": _first_column(inj, ("Z_kpc", "Z", "z_kpc"), required=True),
            "logq_Z": _first_column(inj, ("logq_Z", "logq_z"), required=True),
            "pdet": _first_column(inj, ("pdet", "p_det", "Pdet"), required=True),
            "parent_index": _first_column(
                inj,
                ("selection_parent_index",),
                required=True,
            ),
            "scramble_index": _first_column(
                inj,
                ("selection_rqmc_scramble",),
                required=True,
            ),
        }

    coordinate_samples = _fixed_coordinate_samples(det, parent, R, phi, Z, cfg)
    payload = LikelihoodPayload(
        R=_as_float_array(R),
        phi=_as_float_array(phi),
        Z=_as_float_array(Z),
        sigma_Z=_as_float_array(sig),
        alpha_chunk_size=alpha_chunk_size,
        coordinate_source_chunk_size=coordinate_source_chunk_size,
        coordinate_covariance_semantics=covariance_contract[
            "covariance_semantics"
        ],
        config_fingerprint=likelihood_config_fingerprint(cfg),
        n_resolved_before_quality=n_before_quality,
        n_resolved_after_quality=n_after_quality,
    )
    if coordinate_samples is not None:
        (
            payload.coordinate_R_samples,
            payload.coordinate_phi_samples,
            payload.coordinate_Z_samples,
            payload.coordinate_log_weights,
            payload.coordinate_marginalization_method,
            payload.parent_prior_method,
        ) = coordinate_samples

    if inj_values is not None:
        inj_pdet = np.clip(_as_float_array(inj_values["pdet"]), 0.0, 1.0)
        if not np.all((inj_pdet == 0.0) | (inj_pdet == 1.0)):
            raise ValueError(
                "Publication likelihood closure requires binary pdet from the same hard "
                "rho_network threshold used to construct the observed catalogue."
            )
        inj_logq_Z = _as_float_array(inj_values["logq_Z"])
        inj_R = _as_float_array(inj_values["R"])
        inj_phi = _as_float_array(inj_values["phi"])
        inj_Z = _as_float_array(inj_values["Z"])
        parent_index = np.asarray(inj_values["parent_index"], dtype=np.int64)
        scramble_index = np.asarray(inj_values["scramble_index"], dtype=np.int64)
        active = selection_active_parent_rows(
            parent_index,
            inj_pdet,
        )
        payload.inj_R = inj_R[active]
        payload.inj_phi = inj_phi[active]
        payload.inj_Z = inj_Z[active]
        payload.inj_logq_Z = inj_logq_Z[active]
        payload.inj_pdet = inj_pdet[active]
        payload.inj_parent_index = np.ascontiguousarray(parent_index[active])
        payload.inj_scramble_index = np.ascontiguousarray(scramble_index[active])
        base_stable = float(
            (inj.attrs.get("selection_base_stable_sum", {}) or {}).get(
                "pdet",
                0.0,
            )
        )
        payload.inj_stable_sum = base_stable + float(
            np.sum(inj_pdet[~active], dtype=np.float64)
        )
        payload.n_inj_total = int(
            inj.attrs.get("selection_n_total", len(inj_pdet))
        )

    return payload


def save_likelihood_payload(payload: LikelihoodPayload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "payload_version": np.array([LIKELIHOOD_PAYLOAD_VERSION]),
        "R": payload.R,
        "phi": payload.phi,
        "Z": payload.Z,
        "sigma_Z": payload.sigma_Z,
        "coordinate_marginalization_method": np.array([payload.coordinate_marginalization_method]),
        "coordinate_covariance_semantics": np.array(
            [payload.coordinate_covariance_semantics]
        ),
        "parent_prior_method": np.array([payload.parent_prior_method]),
        "config_fingerprint": np.array([payload.config_fingerprint]),
        "n_resolved_before_quality": np.array([payload.n_resolved_before_quality], dtype=np.int64),
        "n_resolved_after_quality": np.array([payload.n_resolved_after_quality], dtype=np.int64),
        "alpha_chunk_size": np.array([payload.alpha_chunk_size], dtype=np.int64),
        "coordinate_source_chunk_size": np.array([payload.coordinate_source_chunk_size], dtype=np.int64),
        "n_inj_total": np.array([payload.n_inj_total], dtype=np.int64),
        "inj_stable_sum": np.array([payload.inj_stable_sum], dtype=float),
    }
    if payload.has_coordinate_samples:
        arrays["coordinate_R_samples"] = payload.coordinate_R_samples
        arrays["coordinate_phi_samples"] = payload.coordinate_phi_samples
        arrays["coordinate_Z_samples"] = payload.coordinate_Z_samples
        arrays["coordinate_log_weights"] = payload.coordinate_log_weights
    for name in (
        "inj_R",
        "inj_phi",
        "inj_Z",
        "inj_logq_Z",
        "inj_pdet",
        "inj_parent_index",
        "inj_scramble_index",
    ):
        val = getattr(payload, name)
        if val is not None:
            arrays[name] = val
    np.savez_compressed(path, **arrays)
    return path


def load_likelihood_payload(path) -> LikelihoodPayload:
    path = Path(path)
    with np.load(path, allow_pickle=False) as d:
        version = str(d["payload_version"][0]) if "payload_version" in d else ""
        if version != LIKELIHOOD_PAYLOAD_VERSION:
            raise ValueError(
                f"Likelihood cache {path} has version {version or 'legacy'}; "
                f"expected {LIKELIHOOD_PAYLOAD_VERSION}."
            )
        return LikelihoodPayload(
            R=np.ascontiguousarray(d["R"]),
            phi=np.ascontiguousarray(d["phi"]),
            Z=np.ascontiguousarray(d["Z"]),
            sigma_Z=np.ascontiguousarray(d["sigma_Z"]),
            coordinate_R_samples=np.ascontiguousarray(d["coordinate_R_samples"]) if "coordinate_R_samples" in d else None,
            coordinate_phi_samples=np.ascontiguousarray(d["coordinate_phi_samples"]) if "coordinate_phi_samples" in d else None,
            coordinate_Z_samples=np.ascontiguousarray(d["coordinate_Z_samples"]) if "coordinate_Z_samples" in d else None,
            coordinate_log_weights=np.ascontiguousarray(d["coordinate_log_weights"]) if "coordinate_log_weights" in d else None,
            coordinate_marginalization_method=str(d["coordinate_marginalization_method"][0]) if "coordinate_marginalization_method" in d else "none",
            coordinate_covariance_semantics=str(
                d["coordinate_covariance_semantics"][0]
            ),
            parent_prior_method=str(d["parent_prior_method"][0]) if "parent_prior_method" in d else "none",
            config_fingerprint=str(d["config_fingerprint"][0]) if "config_fingerprint" in d else "",
            coordinate_source_chunk_size=int(d["coordinate_source_chunk_size"][0]) if "coordinate_source_chunk_size" in d else 128,
            n_resolved_before_quality=int(d["n_resolved_before_quality"][0]) if "n_resolved_before_quality" in d else len(d["R"]),
            n_resolved_after_quality=int(d["n_resolved_after_quality"][0]) if "n_resolved_after_quality" in d else len(d["R"]),
            inj_R=np.ascontiguousarray(d["inj_R"]) if "inj_R" in d else None,
            inj_phi=np.ascontiguousarray(d["inj_phi"]) if "inj_phi" in d else None,
            inj_Z=np.ascontiguousarray(d["inj_Z"]) if "inj_Z" in d else None,
            inj_logq_Z=np.ascontiguousarray(d["inj_logq_Z"]) if "inj_logq_Z" in d else None,
            inj_pdet=np.ascontiguousarray(d["inj_pdet"]) if "inj_pdet" in d else None,
            inj_parent_index=np.ascontiguousarray(d["inj_parent_index"], dtype=np.int64) if "inj_parent_index" in d else None,
            inj_scramble_index=np.ascontiguousarray(d["inj_scramble_index"], dtype=np.int64) if "inj_scramble_index" in d else None,
            inj_stable_sum=float(d["inj_stable_sum"][0]) if "inj_stable_sum" in d else 0.0,
            n_inj_total=int(d["n_inj_total"][0]) if "n_inj_total" in d else 0,
            alpha_chunk_size=int(d["alpha_chunk_size"][0]) if "alpha_chunk_size" in d else 500_000,
        )


def build_or_load_likelihood_payload(
    det,
    inj=None,
    cfg: dict[str, Any] | None = None,
    outdir=None,
    *,
    parent_population=None,
) -> LikelihoodPayload:
    cfg = cfg or {}
    lc = (cfg.get("nested_sampling", {}) or {}).get("likelihood_cache", {}) or {}
    if not lc.get("enabled", True):
        return build_likelihood_payload(
            det,
            inj,
            cfg,
            parent_population=parent_population,
        )
    path = lc.get("path") if outdir is None else lc.get("path", str(Path(outdir) / "likelihood_payload.npz"))
    if path is None:
        return build_likelihood_payload(
            det,
            inj,
            cfg,
            parent_population=parent_population,
        )
    path = Path(path)
    if path.exists() and not lc.get("rebuild", False):
        try:
            cached = load_likelihood_payload(path)
            if cached.config_fingerprint != likelihood_config_fingerprint(cfg):
                raise ValueError("Likelihood cache configuration fingerprint changed.")
            return cached
        except ValueError:
            print("[likelihood] Cached payload is incompatible; rebuilding it.")
    payload = build_likelihood_payload(
        det,
        inj,
        cfg,
        parent_population=parent_population,
    )
    save_likelihood_payload(payload, path)
    return payload


def log_sech2_pdf(z, mu, h):
    h = np.maximum(h, 1e-8)
    u = (z - mu) / h
    au = np.abs(u)
    logcosh = au + np.log1p(np.exp(-2 * au)) - np.log(2)
    return -np.log(2 * h) - 2 * logcosh


def convolved_logpdf(Zobs, sigmaZ, mu, h):
    vals = [np.log(w) + log_sech2_pdf(Zobs + np.sqrt(2) * sigmaZ * x, mu, h) for x, w in zip(gh_x, gh_w)]
    return logsumexp(np.vstack(vals), axis=0)


def unpack(theta, model):
    if model == "flat":
        return {"z0": theta[0], "h0": np.exp(theta[1])}
    if model == "matched_flare_only":
        return {"z0": theta[0], "h_ref": np.exp(theta[1])}
    if model == "matched_warp_only":
        return {
            "z0": theta[0],
            "h_ref": np.exp(theta[1]),
            "A20": theta[2],
            "Cw": outer_amplitude_to_coefficient(theta[2], theta[3], theta[4]),
            "beta": theta[3],
            "Rw": theta[4],
            "phiw": theta[5],
        }
    if model == "matched_static_warp_flare":
        return {
            "z0": theta[0],
            "h_ref": np.exp(theta[1]),
            "A20": theta[2],
            "Cw": outer_amplitude_to_coefficient(theta[2], theta[3], theta[4]),
            "beta": theta[3],
            "Rw": theta[4],
            "phiw": theta[5],
        }
    if model == "native_twisted_warp_flare":
        return {
            "z0": theta[0],
            "A0": theta[1],
            "Rw": theta[2],
            "beta": theta[3],
            "phi0": theta[4],
            "k_phi": theta[5],
            "h0": theta[6],
            "Rf": theta[7],
        }
    raise ValueError(model)


def _m1_warp(R, phi, Cw, beta, Rw, phiw):
    x = np.maximum(np.asarray(R, dtype=float) - Rw, 0.0)
    return Cw * x**beta * np.sin(np.asarray(phi, dtype=float) - phiw)


def native_twisted_components(theta, R):
    """Evaluate the eight-parameter native warp, phase and flare profiles."""
    p = unpack(theta, "native_twisted_warp_flare")
    R = np.asarray(R, dtype=float)
    radial = np.maximum(R - p["Rw"], 0.0) / NATIVE_AMPLITUDE_SCALE_RADIUS_KPC
    amplitude = p["A0"] * radial ** p["beta"]
    phase = p["phi0"] + p["k_phi"] * (R - NATIVE_REFERENCE_RADIUS_KPC)
    height = p["h0"] * np.exp(
        np.clip((R - NATIVE_REFERENCE_RADIUS_KPC) / p["Rf"], -50.0, 50.0)
    )
    return amplitude, phase, height


def z_h_model(theta, model, R, phi):
    p = unpack(theta, model)
    R = np.asarray(R, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if model == "flat":
        return np.full_like(R, p["z0"]), np.full_like(R, p["h0"])
    if model == "matched_flare_only":
        return np.full_like(R, p["z0"]), p["h_ref"] * uppal2024_flare_shape(R)
    if model == "matched_warp_only":
        mu = p["z0"] + _m1_warp(R, phi, p["Cw"], p["beta"], p["Rw"], p["phiw"])
        return mu, np.full_like(R, p["h_ref"])
    if model == "matched_static_warp_flare":
        mu = p["z0"] + _m1_warp(R, phi, p["Cw"], p["beta"], p["Rw"], p["phiw"])
        return mu, p["h_ref"] * uppal2024_flare_shape(R)
    if model == "native_twisted_warp_flare":
        amplitude, phase, height = native_twisted_components(theta, R)
        return p["z0"] + amplitude * np.sin(phi - phase), height
    raise ValueError(model)


def log_population_density_Z(theta, model, R, phi, Z):
    mu, h = z_h_model(theta, model, R, phi)
    return log_sech2_pdf(Z, mu, h)


def log_alpha(theta, model, inj):
    if isinstance(inj, LikelihoodPayload):
        payload = inj
        if not payload.has_selection:
            return 0.0
        total = float(payload.inj_stable_sum)
        chunk = max(1, int(payload.alpha_chunk_size))
        log_weight = np.empty(len(payload.inj_pdet), dtype=float)
        for lo in range(0, len(payload.inj_pdet), chunk):
            ii = slice(lo, min(lo + chunk, len(payload.inj_pdet)))
            logp = log_population_density_Z(
                theta, model, payload.inj_R[ii], payload.inj_phi[ii], payload.inj_Z[ii]
            )
            log_weight[ii] = logp - payload.inj_logq_Z[ii]
        if len(log_weight):
            if not np.all(np.isfinite(log_weight)) or float(np.max(log_weight)) > 700.0:
                raise FloatingPointError(
                    "Selection importance weights are non-finite or overflow float64."
                )
            control = crossfit_parent_detection_control(
                payload.inj_parent_index,
                payload.inj_scramble_index,
                payload.inj_pdet,
                log_weight,
            )
            weight = np.exp(log_weight)
            total += float(
                np.sum(
                    control + (payload.inj_pdet - control) * weight,
                    dtype=np.float64,
                )
            )
        alpha = total / float(payload.n_inj_total)
        return float(np.log(alpha)) if np.isfinite(alpha) and alpha > 0.0 else -np.inf

    if "logq_Z" not in inj:
        raise KeyError("Selection injections must contain conditional proposal column logq_Z.")
    required_design = {"selection_parent_index", "selection_rqmc_scramble"}
    if not required_design.issubset(inj.columns):
        raise KeyError(
            "Selection injections must contain parent and scramble indices "
            "for parameter-adaptive cross-fitting."
        )
    pdet = np.clip(inj["pdet"].to_numpy(), 0, 1)
    parent = inj["selection_parent_index"].to_numpy(dtype=np.int64)
    scramble = inj["selection_rqmc_scramble"].to_numpy(dtype=np.int64)
    compact_total = inj.attrs.get("selection_n_total")
    compact_stable_sum = inj.attrs.get("selection_stable_sum")
    if compact_total is not None or compact_stable_sum is not None:
        if compact_total is None or compact_stable_sum is None:
            raise ValueError(
                "Compact selection views require both total-count and stable-sum metadata."
            )
        n_total = int(compact_total)
        if n_total < len(inj):
            raise ValueError("Compact selection total cannot be smaller than its active rows.")
        active = np.ones(len(inj), dtype=bool)
        total = float(compact_stable_sum)
    else:
        active = selection_active_parent_rows(parent, pdet)
        total = float(np.sum(pdet[~active], dtype=np.float64))
        n_total = len(inj)
    if np.any(active):
        logp = log_population_density_Z(
            theta,
            model,
            inj["R_kpc"].to_numpy(dtype=float)[active],
            inj["phi_rad"].to_numpy(dtype=float)[active],
            inj["Z_kpc"].to_numpy(dtype=float)[active],
        )
        log_weight = logp - inj["logq_Z"].to_numpy(dtype=float)[active]
        if not np.all(np.isfinite(log_weight)) or float(np.max(log_weight)) > 700.0:
            raise FloatingPointError(
                "Selection importance weights are non-finite or overflow float64."
            )
        control = crossfit_parent_detection_control(
            parent[active],
            scramble[active],
            pdet[active],
            log_weight,
        )
        weight = np.exp(log_weight)
        total += float(
            np.sum(
                control + (pdet[active] - control) * weight,
                dtype=np.float64,
            )
        )
    alpha = total / float(n_total)
    return float(np.log(alpha)) if np.isfinite(alpha) and alpha > 0.0 else -np.inf


def loglike_resolved(theta, model, det, inj=None, use_selection=True):
    if isinstance(det, LikelihoodPayload):
        payload = det
        if payload.has_coordinate_samples:
            weights = payload.coordinate_log_weights
            if weights.ndim == 1:
                weights = weights[None, :]
            lp = 0.0
            source_chunk = max(1, int(payload.coordinate_source_chunk_size))
            for lo in range(0, len(payload.R), source_chunk):
                hi = min(lo + source_chunk, len(payload.R))
                logp = log_population_density_Z(
                    theta,
                    model,
                    payload.coordinate_R_samples[lo:hi],
                    payload.coordinate_phi_samples[lo:hi],
                    payload.coordinate_Z_samples[lo:hi],
                )
                chunk_weights = weights if weights.shape[0] == 1 else weights[lo:hi]
                lp += float(np.sum(logsumexp(logp + chunk_weights, axis=1)))
        else:
            mu, h = z_h_model(theta, model, payload.R, payload.phi)
            lp = np.sum(convolved_logpdf(payload.Z, payload.sigma_Z, mu, h))
        if use_selection and payload.has_selection:
            la = log_alpha(theta, model, payload)
            if not np.isfinite(la):
                return -np.inf
            lp -= len(payload.R) * la
        return float(lp) if np.isfinite(lp) else -np.inf

    R_column = "R_observed_kpc" if "R_observed_kpc" in det else "R_kpc"
    phi_column = "phi_observed_rad" if "phi_observed_rad" in det else "phi_rad"
    R = det[R_column].to_numpy()
    phi = det[phi_column].to_numpy()
    z_column = "Z_observed_kpc" if "Z_observed_kpc" in det else "Z_kpc"
    Z = det[z_column].to_numpy()
    sig = det["sigma_Z_kpc"].to_numpy() if "sigma_Z_kpc" in det else np.full(len(det), 0.2)
    mu, h = z_h_model(theta, model, R, phi)
    lp = np.sum(convolved_logpdf(Z, sig, mu, h))
    if use_selection and inj is not None:
        la = log_alpha(theta, model, inj)
        if not np.isfinite(la):
            return -np.inf
        lp -= len(det) * la
    return float(lp) if np.isfinite(lp) else -np.inf


BOUNDS = {
    "flat": [(-1, 1), (np.log(0.03), np.log(5.0))],
    "matched_flare_only": [(-1, 1), (np.log(0.03), np.log(5.0))],
    "matched_warp_only": [(-1, 1), (np.log(0.03), np.log(5.0)), (0, OUTER_WARP_AMPLITUDE_MAX_KPC), (0.2, 3.5), (4, 12), (-np.pi, np.pi)],
    "matched_static_warp_flare": [(-1, 1), (np.log(0.03), np.log(5.0)), (0, OUTER_WARP_AMPLITUDE_MAX_KPC), (0.2, 3.5), (4, 12), (-np.pi, np.pi)],
    # h0 and Rf use log-uniform transforms below, while the stored parameters
    # remain the physical h0 [kpc] and Rf [kpc] requested by the native model.
    "native_twisted_warp_flare": [
        (-1.0, 1.0),
        (0.0, 8.0),
        (4.0, 12.0),
        (0.2, 3.5),
        (-np.pi, np.pi),
        (-NATIVE_TWIST_MAX_RAD_PER_KPC, NATIVE_TWIST_MAX_RAD_PER_KPC),
        (0.03, 5.0),
        (1.0, 40.0),
    ],
}


def prior_transform(u, model):
    if model == "native_twisted_warp_flare":
        u = np.asarray(u, dtype=float)
        if len(u) != 8:
            raise ValueError(f"Native prior expected 8 dimensions, received {len(u)}.")
        out = np.asarray(
            [lo + (hi - lo) * ui for ui, (lo, hi) in zip(u, BOUNDS[model])],
            dtype=float,
        )
        out[6] = np.exp(np.log(0.03) + u[6] * np.log(5.0 / 0.03))
        out[7] = np.exp(np.log(1.0) + u[7] * np.log(40.0))
        return out
    return np.array([lo + (hi - lo) * ui for ui, (lo, hi) in zip(u, BOUNDS[model])])


def audit_strict_2x2_closure(atol=1.0e-12):
    """Verify the H0--H3 factorial family shares exactly matched components."""
    R = np.linspace(4.0, 20.0, 73)
    phi = np.linspace(-np.pi, np.pi, 73)
    z0, h_ref = 0.13, 0.41
    coefficient, beta, Rw, phiw = (0.087, 1.33, 7.51, -0.19)
    warp = (
        float(coefficient_to_outer_amplitude(coefficient, beta, Rw)),
        beta,
        Rw,
        phiw,
    )
    theta = {
        "flat": np.asarray([z0, np.log(h_ref)]),
        "matched_flare_only": np.asarray([z0, np.log(h_ref)]),
        "matched_warp_only": np.asarray([z0, np.log(h_ref), *warp]),
        "matched_static_warp_flare": np.asarray([z0, np.log(h_ref), *warp]),
    }
    values = {name: z_h_model(th, name, R, phi) for name, th in theta.items()}
    checks = {
        "flat_midplane_H0_equals_H1": np.allclose(values["flat"][0], values["matched_flare_only"][0], rtol=0.0, atol=atol),
        "constant_height_H0_equals_H2": np.allclose(values["flat"][1], values["matched_warp_only"][1], rtol=0.0, atol=atol),
        "matched_flare_H1_equals_H3": np.allclose(values["matched_flare_only"][1], values["matched_static_warp_flare"][1], rtol=0.0, atol=atol),
        "matched_warp_H2_equals_H3": np.allclose(values["matched_warp_only"][0], values["matched_static_warp_flare"][0], rtol=0.0, atol=atol),
        "shared_z0_prior": BOUNDS["flat"][0] == BOUNDS["matched_flare_only"][0] == BOUNDS["matched_warp_only"][0] == BOUNDS["matched_static_warp_flare"][0],
        "shared_h_ref_prior": BOUNDS["flat"][1] == BOUNDS["matched_flare_only"][1] == BOUNDS["matched_warp_only"][1] == BOUNDS["matched_static_warp_flare"][1],
        "shared_warp_priors": BOUNDS["matched_warp_only"][2:] == BOUNDS["matched_static_warp_flare"][2:],
        "bounded_outer_warp_amplitude": BOUNDS["matched_static_warp_flare"][2] == (0, OUTER_WARP_AMPLITUDE_MAX_KPC),
    }
    result = {"models": list(STRICT_2X2_MODELS), "checks": checks, "all_closed": bool(all(checks.values()))}
    if not result["all_closed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("H0--H3 closure audit failed: " + ", ".join(failed))
    return result
