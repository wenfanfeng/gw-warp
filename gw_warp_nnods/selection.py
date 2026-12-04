from __future__ import annotations

from pathlib import Path
import copy
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .catalogue import catalogue_cache_is_current
from .coordinates import (
    cart_to_cyl,
    cyl_to_cart,
    galactic_to_ecliptic,
    galactocentric_to_heliocentric,
    sun_position_from_config,
)
from .likelihood import (
    PARAMETER_NAMES,
    SELECTION_CONTROL_VARIATE_VERSION,
    coefficient_to_outer_amplitude,
    model_prior_contract,
    parameter_names,
    prior_transform,
    z_h_model,
)
from .model_registry import NATIVE_RECOVERY_MODEL, requested_models
from .snr import compute_snr_catalogue, snr_cache_is_current
from .fisher import compute_fisher, fisher_config_fingerprint
from .quality import (
    information_quality_config,
    information_quality_mask,
    information_quality_summary_columns,
)
from .analysis_domain import (
    radial_analysis_domain,
    radial_analysis_fingerprint,
    restrict_radial_analysis,
)
from .selection_support import (
    PILOT_PARAMETER_DESIGN,
    pilot_support_fingerprint,
)
from .utils import KPC_IN_SECONDS, TSUN
from .tdi_gwspace import CARRIER_PHASE_AVERAGE_METHOD
from .warp_models import UPPAL_FLARE_PIVOT_KPC, uppal2024_flare_polynomial


SELECTION_POOL_VERSION = (
    "hard-rho7-measurement-fisher-parent-stratified-digital-rqmc-r17-native8-v14"
)
SELECTION_PROPOSAL = "case_specific_prior_predictive_defensive_mixture"
SELECTION_RQMC_METHOD = "parent_stratified_digitally_shifted_sobol"
SELECTION_VALIDATION_VERSION = (
    "single-model-recovery-or-all-pairwise-evidence-support-v2"
)
SELECTION_SEED_SCHEMA_VERSION = "scientific-index-seed-v1"
M3_MODEL = "matched_static_warp_flare"


def _hash_payload(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _selection_random_seed(cfg):
    """Return the fixed numerical-integration seed, independent of injections."""
    selection = cfg.get("selection", {}) or {}
    return int(selection.get("random_seed", cfg.get("random_seed", 1234)))


def _proposal_contract(cfg):
    selection = cfg.get("selection", {}) or {}
    proposal = str(selection.get("proposal", "")).lower()
    if proposal != SELECTION_PROPOSAL:
        raise ValueError(
            "Selection inference requires selection.proposal to be "
            f"{SELECTION_PROPOSAL!r}."
        )
    mixture = selection.get("proposal_mixture", {}) or {}
    contract = {
        "proposal": proposal,
        "components": int(mixture.get("components", 64)),
        "defensive_components": int(mixture.get("defensive_components", 8)),
        "anchor_seed_offset": int(mixture.get("anchor_seed_offset", 424242)),
    }
    if contract["components"] < 64:
        raise ValueError("selection.proposal_mixture.components must be at least 64.")
    if contract["defensive_components"] != 8:
        raise ValueError(
            "The publication proposal has exactly eight audited defensive components."
        )
    if contract["components"] < contract["defensive_components"]:
        raise ValueError(
            "selection.proposal_mixture.components cannot be smaller than "
            "defensive_components."
        )
    return contract


def _proposal_density_chunk_size(cfg):
    selection = cfg.get("selection", {}) or {}
    mixture = selection.get("proposal_mixture", {}) or {}
    chunk_size = int(mixture.get("density_chunk_size", 250_000))
    if chunk_size < 10_000:
        raise ValueError(
            "selection.proposal_mixture.density_chunk_size must be at least 10000."
        )
    return chunk_size


def selection_full_config_fingerprint(cfg):
    selection = cfg.get("selection", {}) or {}
    observing = cfg.get("observing", {}) or {}
    radial_domain = radial_analysis_domain(cfg)
    payload = {
        "version": SELECTION_POOL_VERSION,
        "random_seed": _selection_random_seed(cfg),
        "observing": observing,
        "proposal": _proposal_contract(cfg),
        "model_priors": (
            (cfg.get("nested_sampling", {}) or {}).get("model_priors", {}) or {}
        ),
        "integration": selection.get("integration", {}),
        "smooth_detection": selection.get("smooth_detection", {}),
        "information_quality": information_quality_config(cfg),
        "fisher_config_fingerprint": fisher_config_fingerprint(cfg),
        "selection_parent_radial_domain": {
            key: radial_domain[key]
            for key in ("enabled", "R_min_kpc", "R_max_kpc", "upper_bound")
        },
    }
    return _hash_payload(payload)


def selection_resolution_audits(cfg):
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    configured = validation.get("resolution_audits", {}) or {}

    def audit(name):
        value = configured.get(name, {}) or {}
        if not isinstance(value, dict):
            raise ValueError(
                f"selection.validation.resolution_audits.{name} must be a mapping."
            )
        return value

    node = audit("node_doubling")
    time = audit("time_grid")
    return {
        "node_doubling_enabled": bool(node.get("enabled", True)),
        "time_grid_enabled": bool(time.get("enabled", True)),
        "deferred_nodes_per_parent": (
            int(node["deferred_nodes_per_parent"])
            if node.get("deferred_nodes_per_parent") is not None
            else None
        ),
        "deferred_time_samples": (
            int(time["deferred_time_samples"])
            if time.get("deferred_time_samples") is not None
            else None
        ),
    }


def selection_coarse_config_fingerprint(cfg):
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    full_samples = int((cfg.get("observing", {}) or {}).get("n_time_samples", 4096))
    audits = selection_resolution_audits(cfg)
    if audits["time_grid_enabled"]:
        # Preserve the established publication-pool fingerprint exactly.
        # Adding the new mode flag here would force an unnecessary 2048-grid
        # rebuild even though the enabled numerical contract is unchanged.
        payload = {
            "version": SELECTION_POOL_VERSION,
            "full_fingerprint": selection_full_config_fingerprint(cfg),
            "coarse_time_samples": int(
                validation.get("coarse_time_samples", full_samples // 2)
            ),
        }
    else:
        payload = {
            "version": SELECTION_POOL_VERSION,
            "full_fingerprint": selection_full_config_fingerprint(cfg),
            "time_grid_audit_enabled": False,
            "coarse_time_samples": None,
            "deferred_time_samples": audits["deferred_time_samples"],
        }
    return _hash_payload(payload)


def selection_config_fingerprint(cfg):
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    validation_models = requested_models(cfg)
    design = str(validation.get("parameter_design", "")).lower()
    support_fingerprint = (
        pilot_support_fingerprint(cfg, validation_models)
        if design == PILOT_PARAMETER_DESIGN
        else None
    )
    return _hash_payload(
        {
            "version": SELECTION_POOL_VERSION,
            "coarse_fingerprint": selection_coarse_config_fingerprint(cfg),
            "selection_estimator": SELECTION_CONTROL_VARIATE_VERSION,
            "selection_validation_version": SELECTION_VALIDATION_VERSION,
            "radial_analysis_fingerprint": radial_analysis_fingerprint(cfg),
            "validation": validation,
            "validation_models": validation_models,
            "pilot_support_fingerprint": support_fingerprint,
        }
    )


def _parent_coordinates(base):
    if {"xGx", "yGx"}.issubset(base.columns):
        x = base["xGx"].to_numpy(dtype=float)
        y = base["yGx"].to_numpy(dtype=float)
        return cart_to_cyl(x, y, np.zeros(len(base)))[:2]
    if {"R_original_kpc", "phi_rad"}.issubset(base.columns):
        return (
            base["R_original_kpc"].to_numpy(dtype=float),
            base["phi_rad"].to_numpy(dtype=float),
        )
    if {"R_kpc", "phi_rad"}.issubset(base.columns):
        return (
            base["R_kpc"].to_numpy(dtype=float),
            base["phi_rad"].to_numpy(dtype=float),
        )
    raise KeyError(
        "The selection proposal requires parent Galactocentric R and phi. "
        "Expected xGx/yGx, R_original_kpc/phi_rad, or R_kpc/phi_rad."
    )


def _selection_analysis_parents(intrinsic_df, cfg):
    """Return parents in the common latent radial likelihood domain.

    The input catalogue may retain an outer cylindrical buffer for provenance
    and diagnostics, but the formal selection normalization must use exactly
    the same half-open latent-R domain as the detected forecast sample.
    """
    domain = radial_analysis_domain(cfg)
    if not domain["enabled"]:
        return intrinsic_df.reset_index(drop=True)
    selected = restrict_radial_analysis(
        intrinsic_df,
        cfg,
        population="intrinsic",
    )
    if len(selected) == 0:
        raise ValueError(
            "The configured radial analysis domain removed every selection parent."
        )
    print(
        "[selection] radial analysis parents: "
        f"{len(selected):,}/{len(intrinsic_df):,} in "
        f"[{domain['R_min_kpc']:.3f}, {domain['R_max_kpc']:.3f}) kpc"
    )
    return selected


def _log_sech2_proposal(z, h, mu=0.0):
    u = (
        np.asarray(z, dtype=float) - np.asarray(mu, dtype=float)
    ) / np.maximum(np.asarray(h, dtype=float), 1.0e-12)
    au = np.abs(u)
    logcosh = au + np.log1p(np.exp(-2.0 * au)) - np.log(2.0)
    return -np.log(2.0 * h) - 2.0 * logcosh


def _proposal_components(cfg):
    """Return a deterministic defensive mixture for the configured case."""
    contract = _proposal_contract(cfg)
    count = contract["components"]
    seed = _selection_random_seed(cfg) + contract["anchor_seed_offset"]
    configured_models = requested_models(cfg)
    max_dimension = max(len(parameter_names(name)) for name in configured_models)
    theta = np.full((count, max_dimension), np.nan, dtype=float)
    models = np.empty(count, dtype=object)
    defensive_count = contract["defensive_components"]

    truth_a20 = float(coefficient_to_outer_amplitude(0.090, 1.40, 7.358))
    truth_h_ref = float(
        uppal2024_flare_polynomial(np.asarray([UPPAL_FLARE_PIVOT_KPC]))[0]
    )
    truth_theta = np.asarray(
        [
            0.0,
            np.log(truth_h_ref),
            truth_a20,
            1.40,
            7.358,
            np.deg2rad(-2.03),
        ],
        dtype=float,
    )
    power = int(np.ceil(np.log2(count)))
    cube = qmc.Sobol(
        d=max_dimension,
        scramble=True,
        seed=seed,
    ).random_base2(power)[:count]
    for index in range(defensive_count, count):
        model = configured_models[(index - defensive_count) % len(configured_models)]
        dimension = len(parameter_names(model))
        models[index] = model
        theta[index, :dimension] = prior_transform(
            cube[index, :dimension],
            model,
        )

    if configured_models == [NATIVE_RECOVERY_MODEL]:
        twist = np.deg2rad(20.0)
        defensive = [
            (NATIVE_RECOVERY_MODEL, [0.0, 2.0, 8.0, 1.4, 0.0, 0.0, 0.5, 8.0]),
            (NATIVE_RECOVERY_MODEL, [-1.0, 0.0, 4.0, 0.2, -np.pi, -twist, 0.03, 1.0]),
            (NATIVE_RECOVERY_MODEL, [1.0, 0.0, 12.0, 3.5, np.pi, twist, 5.0, 40.0]),
            (NATIVE_RECOVERY_MODEL, [0.0, 8.0, 4.0, 0.2, 0.0, -twist, 0.03, 40.0]),
            (NATIVE_RECOVERY_MODEL, [0.0, 8.0, 12.0, 3.5, 0.5 * np.pi, twist, 5.0, 1.0]),
            (NATIVE_RECOVERY_MODEL, [0.0, 8.0, 8.0, 1.0, -0.5 * np.pi, 0.0, 0.2, 5.0]),
            ("flat", [0.0, np.log(20.0)]),
            (NATIVE_RECOVERY_MODEL, [0.0, 0.5, 6.0, 2.5, np.pi, 0.5 * twist, 5.0, 40.0]),
        ]
    else:
        defensive = [
            (M3_MODEL, truth_theta),
            ("flat", [-1.0, np.log(0.03)]),
            ("flat", [1.0, np.log(0.03)]),
            ("matched_warp_only", [0.0, np.log(0.03), 8.0, 0.2, 4.0, -np.pi]),
            ("matched_warp_only", [0.0, np.log(0.03), 8.0, 3.5, 12.0, 0.5 * np.pi]),
            (M3_MODEL, [0.0, np.log(0.03), 8.0, 0.2, 4.0, 0.0]),
            ("flat", [0.0, np.log(20.0)]),
            ("matched_warp_only", [0.0, np.log(20.0), 8.0, 1.0, 8.0, 0.0]),
        ]
    if len(defensive) != defensive_count:
        raise ValueError(
            "selection.proposal_mixture.defensive_components must match the "
            f"{len(defensive)} implemented defensive anchors."
        )
    for index, (model, values) in enumerate(defensive):
        models[index] = model
        theta[index, : len(values)] = np.asarray(values, dtype=float)
    return theta, models


def _proposal_location_scale(theta, models, R, phi, component_index):
    """Evaluate the selected component for every proposal row."""
    mu = np.empty(len(R), dtype=float)
    h = np.empty(len(R), dtype=float)
    for component in np.unique(component_index):
        mask = component_index == component
        model = str(models[component])
        dimension = len(parameter_names(model))
        mu[mask], h[mask] = z_h_model(
            theta[component, :dimension],
            model,
            R[mask],
            phi[mask],
        )
    return mu, h


def _log_prior_predictive_proposal(
    Z,
    R,
    phi,
    theta,
    models,
    chunk_size=None,
):
    """Evaluate the exact density of the fixed equal-weight proposal mixture."""
    Z = np.asarray(Z, dtype=float)
    R = np.asarray(R, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if not (len(Z) == len(R) == len(phi)):
        raise ValueError("Z, R and phi must have equal lengths.")
    block = len(Z) if chunk_size is None else max(1, int(chunk_size))
    logq = np.empty(len(Z), dtype=float)
    grouped_components = {}
    for component, model in enumerate(models):
        model = str(model)
        dimension = len(parameter_names(model))
        key = (
            model,
            tuple(np.asarray(theta[component, :dimension], dtype=float)),
        )
        grouped_components[key] = grouped_components.get(key, 0) + 1

    for start in range(0, len(Z), block):
        stop = min(start + block, len(Z))
        block_logq = np.full(stop - start, -np.inf, dtype=float)
        for (model, values), multiplicity in grouped_components.items():
            component_theta = np.asarray(values, dtype=float)
            mu, h = z_h_model(
                component_theta,
                model,
                R[start:stop],
                phi[start:stop],
            )
            component_logq = _log_sech2_proposal(
                Z[start:stop],
                h,
                mu,
            )
            if multiplicity > 1:
                component_logq = component_logq + np.log(multiplicity)
            np.logaddexp(block_logq, component_logq, out=block_logq)
        logq[start:stop] = block_logq - np.log(len(models))
    return logq


def _rqmc_parent_census_range(
    n_parent,
    cfg,
    parent_start=0,
    parent_stop=None,
):
    """Return a parent census with independent digitally shifted Sobol nets.

    Every parent receives the same number of points. This removes the Poisson
    parent-count noise of the former iid injection pool.  Within every
    independent global replicate, every parent receives its own independent
    base-2 digital shift of the same nested Sobol net.  This preserves the
    low-discrepancy node structure but prevents one shared scramble from
    correlating threshold errors across tens of thousands of parents.

    ``nodes_per_parent`` is the total over all scrambles.  The node index is
    nested within each scramble, so the first half and full net implement a
    genuine node-doubling audit at fixed independent replicates.
    """
    n_parent = int(n_parent)
    parent_start = int(parent_start)
    parent_stop = n_parent if parent_stop is None else int(parent_stop)
    if (
        n_parent < 1
        or parent_start < 0
        or parent_stop <= parent_start
        or parent_stop > n_parent
    ):
        raise ValueError(
            "RQMC parent range must satisfy "
            "0 <= parent_start < parent_stop <= n_parent."
        )
    selection = cfg.get("selection", {}) or {}
    integration = selection.get("integration", {}) or {}
    method = str(
        integration.get("method", SELECTION_RQMC_METHOD)
    ).lower().replace("-", "_")
    if method != SELECTION_RQMC_METHOD:
        raise ValueError(
            "Publication selection requires integration.method: "
            f"{SELECTION_RQMC_METHOD}."
        )
    nodes_per_parent = int(integration.get("nodes_per_parent", 64))
    scrambles = int(integration.get("scrambles", 8))
    if scrambles < 2:
        raise ValueError("selection.integration.scrambles must be at least 2.")
    if nodes_per_parent < 2 or nodes_per_parent % scrambles:
        raise ValueError("selection.integration.nodes_per_parent must be divisible by scrambles.")
    nodes_per_scramble = nodes_per_parent // scrambles
    if nodes_per_scramble < 2 or nodes_per_scramble & (nodes_per_scramble - 1):
        raise ValueError(
            "selection.integration.nodes_per_parent / scrambles must be a "
            "power of two of at least two."
        )
    seed0 = _selection_random_seed(cfg) + int(
        integration.get("seed_offset", 31415)
    )
    parents = np.arange(parent_start, parent_stop, dtype=np.int64)
    n_selected_parent = len(parents)
    parent_indices = np.repeat(parents, nodes_per_parent)
    scramble_ids = np.tile(
        np.repeat(
            np.arange(scrambles, dtype=np.int16),
            nodes_per_scramble,
        ),
        n_selected_parent,
    )
    node_ids = np.tile(
        np.arange(nodes_per_scramble, dtype=np.int16),
        n_selected_parent * scrambles,
    )
    unit = np.empty(
        (
            n_selected_parent,
            scrambles,
            nodes_per_scramble,
            4,
        ),
        dtype=float,
    )

    power = int(np.log2(nodes_per_scramble))
    base = qmc.Sobol(d=4, scramble=False).random_base2(power)
    bit_count = 53
    scale_int = 1 << bit_count
    scale_float = float(scale_int)
    base_bits = np.floor(base * scale_float).astype(np.uint64)
    parent_key = parents.astype(np.uint64)[:, None]
    dimension_key = np.arange(4, dtype=np.uint64)[None, :]

    def scientific_shift(scramble):
        # A counter/hash construction makes every digital shift a pure
        # function of (selection seed, global parent, scramble, dimension).
        # It therefore neither generates nor skips preceding shards.
        scramble_salt = np.uint64(
            (
                (scramble + 1)
                * 0xCA5A826395121157
            )
            & ((1 << 64) - 1)
        )
        value = (
            np.uint64(seed0 & ((1 << 64) - 1))
            ^ (
                parent_key
                * np.uint64(0xD2B74407B1CE6E93)
            )
            ^ scramble_salt
            ^ (
                (dimension_key + np.uint64(1))
                * np.uint64(0x9E3779B97F4A7C15)
            )
        )
        value = (
            (value ^ (value >> np.uint64(30)))
            * np.uint64(0xBF58476D1CE4E5B9)
        )
        value = (
            (value ^ (value >> np.uint64(27)))
            * np.uint64(0x94D049BB133111EB)
        )
        value ^= value >> np.uint64(31)
        return value & np.uint64(scale_int - 1)

    for scramble in range(scrambles):
        shifts = scientific_shift(scramble)
        shifted = np.bitwise_xor(
            base_bits[None, :, :],
            shifts[:, None, :],
        )
        unit[:, scramble, :, :] = shifted / scale_float
    return (
        parent_indices,
        unit.reshape(-1, 4),
        scramble_ids,
        node_ids,
        nodes_per_parent,
        scrambles,
    )


def _rqmc_parent_census(n_parent, cfg):
    return _rqmc_parent_census_range(
        n_parent,
        cfg,
        0,
        n_parent,
    )


def _clean_selection_evaluation_input(base):
    """Remove earlier SNR/Fisher decisions before a fresh grid evaluation.

    The coarse audit starts from a saved full-grid checkpoint.  Passing those
    derived columns back through ``compute_snr_catalogue``/``compute_fisher``
    creates duplicate names, after which the canonical name can still refer to
    the old full-grid value.  Keep all physical/proposal columns but remove
    every derived detection, Fisher and measurement column.
    """
    exact = {
        "carrier_phase_average",
        "snr_schema_version",
        "snr_config_fingerprint",
        "detection_rule",
        "pdet",
        "pdet_snr",
        "pdet_time_coarse",
        "pdet_snr_time_coarse",
        "information_quality_pass",
        "information_quality_pass_time_coarse",
        "fdot_significance_selection",
        "fractional_distance_error_selection",
        "selection_mode",
        "selection_threshold",
        "selection_time_samples_coarse",
        "selection_coarse_config_fingerprint",
        "selection_config_fingerprint",
        "ln_distance_observed",
        "sun_X_kpc",
        "sun_Y_kpc",
        "sun_Z_kpc",
        "galactocentric_covariance_valid",
        "cartesian_covariance_valid",
        "observational_covariance_valid",
        "position_covariance_valid",
        "position_covariance_min_eigenvalue",
        "cartesian_covariance_min_eigenvalue",
        "observational_covariance_min_eigenvalue",
    }
    prefixes = (
        "rho_",
        "detected_",
        "fisher_",
        "sigma_",
        "cov_",
        "fractional_chirp_mass_error_",
        "fractional_distance_error_",
        "distance_inference_valid_",
        "distance_from_f_fdot_A_",
        "distance_relation_",
        "chirp_mass_from_f_fdot_",
        "chirp_mass_measurement_informative_",
        "distance_measurement_informative_",
        "formal_fisher_distance_uncertainty_",
        "distance_uncertainty_regime_",
        "carrier_phase_average_",
        "measurement_",
    )
    observed_markers = (
        "_observed_",
        "_observed_kpc",
        "_observed_rad",
        "_observed_deg",
    )
    drop = [
        column
        for column in base.columns
        if (
            str(column) in exact
            or str(column).startswith(prefixes)
            or "__dup" in str(column)
            or any(marker in str(column) for marker in observed_markers)
        )
    ]
    return base.drop(columns=drop, errors="ignore").copy()


def _evaluate_hard_selection(base, cfg, label):
    """Evaluate the shared hard SNR and exact-Fisher information cuts."""
    selection = cfg.get("selection", {}) or {}
    evaluation_input = _clean_selection_evaluation_input(base)
    snr = compute_snr_catalogue(evaluation_input, cfg, outfile=None)
    threshold = float(cfg.get("observing", {}).get("detection_snr_threshold", 7.0))
    smooth = selection.get("smooth_detection", {}) or {}
    if bool(smooth.get("enabled", False)):
        raise ValueError(
            "Publication selection closure requires the same hard rho_network >= threshold rule "
            "for the observed catalogue and selection integral; disable smooth_detection."
        )
    snr_pass = snr["rho_network"].to_numpy(dtype=float) >= threshold
    snr["pdet_snr"] = snr_pass.astype(float)
    qcfg = information_quality_config(cfg)
    if bool(qcfg.get("enabled", False)):
        if str(qcfg.get("estimator", "exact_fisher")) != "exact_fisher":
            raise ValueError(
                "Publication selection closure requires information_quality.estimator: exact_fisher."
            )
        detector = str(qcfg.get("detector_set", "Network"))
        fisher_input = snr.loc[snr_pass].copy()
        fisher_cfg = copy.deepcopy(cfg)
        fisher_cfg.setdefault("fisher", {})["detectors_to_compute"] = [detector]
        fisher_cfg["fisher"]["write_csv"] = False
        fisher_cfg.setdefault("inference", {})["simulate_measurement_noise"] = False
        print(
            f"[selection:{label}] Computing exact {detector} Fisher information cuts for "
            f"{len(fisher_input):,}/{len(snr):,} hard-SNR injections"
        )
        fisher_selected = compute_fisher(fisher_input, fisher_cfg, outfile=None)
        quality_pass_selected = information_quality_mask(fisher_selected, cfg, require_columns=True)
        fdot_significance, fractional_distance = information_quality_summary_columns(
            fisher_selected, cfg
        )
        id_values = fisher_selected["selection_injection_id"].to_numpy(dtype=np.int64)
        all_ids = snr["selection_injection_id"].to_numpy(dtype=np.int64)
        first_id = int(all_ids[0]) if len(all_ids) else 0
        expected_ids = np.arange(
            first_id,
            first_id + len(snr),
            dtype=np.int64,
        )
        if not np.array_equal(all_ids, expected_ids):
            raise ValueError(
                "selection_injection_id must remain a contiguous increasing "
                "scientific-index range."
            )
        local_ids = id_values - first_id
        if (
            np.any(local_ids < 0)
            or np.any(local_ids >= len(snr))
            or np.any(id_values[1:] <= id_values[:-1])
        ):
            raise ValueError(
                "Exact-Fisher output must preserve unique increasing injection IDs."
            )
        quality_by_id = np.zeros(len(snr), dtype=bool)
        fdot_by_id = np.full(len(snr), np.nan, dtype=float)
        distance_by_id = np.full(len(snr), np.nan, dtype=float)
        quality_by_id[local_ids] = quality_pass_selected
        fdot_by_id[local_ids] = fdot_significance
        distance_by_id[local_ids] = fractional_distance
        quality_pass = quality_by_id
        snr["fdot_significance_selection"] = fdot_by_id
        snr["fractional_distance_error_selection"] = distance_by_id
        snr["information_quality_pass"] = quality_pass
        snr["pdet"] = (snr_pass & quality_pass).astype(float)
        snr["selection_mode"] = "hard_network_snr_plus_exact_fisher_information_quality"
    else:
        snr["information_quality_pass"] = True
        snr["pdet"] = snr_pass.astype(float)
        snr["selection_mode"] = "hard_network_snr_threshold"
    status = np.full(len(snr), "BELOW_SNR", dtype=object)
    status[snr_pass] = "QUALITY_FAILED"
    status[snr["pdet"].to_numpy(dtype=bool)] = "PASSES_SELECTION"
    snr["selection_status"] = status
    snr["selection_threshold"] = threshold
    return snr


def make_injection_pool_parent_range(
    intrinsic_df,
    cfg,
    parent_start=0,
    parent_stop=None,
):
    """Build a fixed selection pool matched to the preserved parent population.

    Parent rows supply the joint distribution of intrinsic parameters, R and
    phi. Z is drawn from a fixed prior-predictive mixture with explicit thin,
    broad and strongly warped defensive components. Consequently the parent
    terms cancel in the importance ratio and the selection integral uses
    ``p_theta(Z | R, phi) / q_Z(Z | R, phi)``.
    """
    _proposal_contract(cfg)
    model_prior_contract(cfg)

    if len(intrinsic_df) == 0:
        raise ValueError("Cannot build a selection pool from an empty parent catalogue.")
    intrinsic_df = _selection_analysis_parents(intrinsic_df, cfg)
    n_parent = len(intrinsic_df)
    parent_stop = n_parent if parent_stop is None else int(parent_stop)
    idx, unit, scramble_id, node_id, nodes_per_parent, scrambles = (
        _rqmc_parent_census_range(
            n_parent,
            cfg,
            parent_start,
            parent_stop,
        )
    )
    n = len(idx)
    base = intrinsic_df.iloc[idx].reset_index(drop=True).copy()
    nodes_per_scramble = nodes_per_parent // scrambles
    base["selection_injection_id"] = (
        (
            idx.astype(np.int64) * scrambles
            + scramble_id.astype(np.int64)
        )
        * nodes_per_scramble
        + node_id.astype(np.int64)
    )
    base["selection_parent_index"] = idx
    base["selection_rqmc_scramble"] = scramble_id
    base["selection_rqmc_node_within_scramble"] = node_id
    base["selection_nodes_per_parent"] = nodes_per_parent
    base["selection_scramble_count"] = scrambles
    R, phi = _parent_coordinates(base)

    component_theta, component_models = _proposal_components(cfg)
    eps = np.finfo(float).eps
    unit = np.clip(unit, eps, 1.0 - eps)
    component_index = np.minimum(
        (unit[:, 0] * len(component_models)).astype(np.int64),
        len(component_models) - 1,
    )
    proposal_mu, proposal_h = _proposal_location_scale(
        component_theta,
        component_models,
        R,
        phi,
        component_index,
    )
    Z = proposal_mu + proposal_h * np.arctanh(2.0 * unit[:, 1] - 1.0)
    logq_z = _log_prior_predictive_proposal(
        Z,
        R,
        phi,
        component_theta,
        component_models,
        chunk_size=_proposal_density_chunk_size(cfg),
    )
    if not np.all(np.isfinite(logq_z)):
        raise FloatingPointError("The selection proposal produced a non-finite log density.")
    cos_iota = 2.0 * unit[:, 2] - 1.0
    base["cos_iota"] = cos_iota
    base["iota_rad"] = np.arccos(cos_iota)
    base["psi_rad"] = np.pi * unit[:, 3]
    base["phi0_rad"] = 0.0
    base["orientation_source"] = (
        "selection_scrambled_sobol_with_analytic_carrier_phase_average"
    )

    base["R_kpc"] = R
    base["phi_rad"] = phi
    base["Z_kpc"] = Z
    base["logq_Z"] = logq_z
    base["selection_proposal_component"] = component_index
    base["selection_proposal_component_count"] = len(component_models)
    base["selection_proposal_version"] = SELECTION_POOL_VERSION
    base["selection_rqmc_method"] = SELECTION_RQMC_METHOD
    base["selection_seed_schema_version"] = (
        SELECTION_SEED_SCHEMA_VERSION
    )
    base["selection_carrier_phase_average"] = CARRIER_PHASE_AVERAGE_METHOD
    base["selection_full_config_fingerprint"] = selection_full_config_fingerprint(cfg)

    sun_position = sun_position_from_config(cfg)
    X, Y, _ = cyl_to_cart(R, phi, Z)
    D, l, b = galactocentric_to_heliocentric(X, Y, Z, sun_position)
    theta, phi_ecl = galactic_to_ecliptic(l, b)
    m1 = base.get("mass_1", pd.Series(np.full(n, 0.6))).to_numpy(dtype=float)
    m2 = base.get("mass_2", pd.Series(np.full(n, 0.3))).to_numpy(dtype=float)
    f = base["f_gw"].to_numpy(dtype=float)
    mc = (m1 * m2) ** (3.0 / 5.0) / (m1 + m2) ** (1.0 / 5.0)
    amplitude = 2.0 * (mc * TSUN) ** (5.0 / 3.0) / (D * KPC_IN_SECONDS) * (np.pi * f) ** (2.0 / 3.0)

    base["X_kpc"] = X
    base["Y_kpc"] = Y
    base["distance_kpc"] = D
    base["l_deg"] = np.degrees(l) % 360.0
    base["b_deg"] = np.degrees(b)
    base["thetaS_rad"] = theta
    base["phiS_rad"] = phi_ecl
    base["gw_amplitude"] = amplitude
    base["lnA"] = np.log(np.maximum(amplitude, 1.0e-300))
    base["sun_x_kpc"], base["sun_y_kpc"], base["sun_z_kpc"] = sun_position

    snr = _evaluate_hard_selection(base, cfg, "full")
    full_samples = int((cfg.get("observing", {}) or {}).get("n_time_samples", 4096))
    snr["selection_time_samples_full"] = full_samples
    return snr


def make_injection_pool(intrinsic_df, cfg, outfile):
    """Legacy single-file builder retained for non-dataset configurations."""
    snr = make_injection_pool_parent_range(intrinsic_df, cfg)
    path = Path(outfile)
    path.parent.mkdir(parents=True, exist_ok=True)
    snr.to_parquet(path, index=False)
    if selection_resolution_audits(cfg)["time_grid_enabled"]:
        print(
            f"[selection] Saved reusable full-Fisher checkpoint to {path}; "
            "computing the coarse time-grid audit."
        )
        snr = _attach_coarse_validation(snr, cfg)
        snr.to_parquet(path, index=False)
    else:
        print(
            f"[selection] Saved reusable high-resolution Fisher pool to {path}; "
            "the lower-resolution time-grid audit is deferred by configuration."
        )
    return snr


def _attach_coarse_validation(full, cfg):
    """Attach or refresh only the coarse time-grid validation columns."""
    selection = cfg.get("selection", {}) or {}
    validation = selection.get("validation", {}) or {}
    full_samples = int((cfg.get("observing", {}) or {}).get("n_time_samples", 4096))
    coarse_samples = int(validation.get("coarse_time_samples", full_samples // 2))
    if coarse_samples < 1 or coarse_samples >= full_samples:
        raise ValueError(
            "selection.validation.coarse_time_samples must be positive and smaller "
            "than observing.n_time_samples."
        )
    refreshed = full.copy()
    coarse_cfg = copy.deepcopy(cfg)
    coarse_cfg.setdefault("observing", {})["n_time_samples"] = coarse_samples
    coarse_cfg.setdefault("fisher", {})["n_time_samples"] = coarse_samples
    coarse = _evaluate_hard_selection(refreshed, coarse_cfg, f"time{coarse_samples}")
    refreshed["pdet_time_coarse"] = coarse["pdet"].to_numpy(dtype=float)
    refreshed["pdet_snr_time_coarse"] = coarse["pdet_snr"].to_numpy(dtype=float)
    refreshed["information_quality_pass_time_coarse"] = coarse[
        "information_quality_pass"
    ].to_numpy(dtype=bool)
    refreshed["selection_time_samples_coarse"] = coarse_samples
    refreshed["selection_time_samples_full"] = full_samples
    refreshed["selection_coarse_config_fingerprint"] = (
        selection_coarse_config_fingerprint(cfg)
    )
    return refreshed


def _pool_full_is_compatible(pool, cfg):
    required = {
        "logq_Z",
        "pdet",
        "selection_proposal_version",
        "selection_rqmc_method",
        "selection_carrier_phase_average",
        "selection_full_config_fingerprint",
        "selection_parent_index",
        "selection_rqmc_scramble",
        "selection_rqmc_node_within_scramble",
        "selection_nodes_per_parent",
        "selection_scramble_count",
        "selection_time_samples_full",
    }
    if not required.issubset(pool.columns) or len(pool) == 0:
        return False
    versions = set(pool["selection_proposal_version"].dropna().astype(str).unique())
    if versions != {SELECTION_POOL_VERSION}:
        return False
    if set(pool["selection_rqmc_method"].dropna().astype(str).unique()) != {
        SELECTION_RQMC_METHOD
    }:
        return False
    # The seed schema is mandatory for the partitioned dataset. The version and
    # full configuration fingerprint above deliberately reject every v11 pool,
    # because those exact-Fisher quality decisions included physical-prior
    # curvature.
    if (
        "selection_seed_schema_version" in pool
        and set(
            pool["selection_seed_schema_version"]
            .dropna()
            .astype(str)
            .unique()
        )
        != {SELECTION_SEED_SCHEMA_VERSION}
    ):
        return False
    phase_methods = set(
        pool["selection_carrier_phase_average"].dropna().astype(str).unique()
    )
    if phase_methods != {CARRIER_PHASE_AVERAGE_METHOD}:
        return False
    fingerprints = set(
        pool["selection_full_config_fingerprint"].dropna().astype(str).unique()
    )
    if fingerprints != {selection_full_config_fingerprint(cfg)}:
        return False
    full_samples = int((cfg.get("observing", {}) or {}).get("n_time_samples", 4096))
    if set(pool["selection_time_samples_full"].astype(int).unique()) != {full_samples}:
        return False
    quality_enabled = bool(information_quality_config(cfg).get("enabled", False))
    expected_mode = (
        "hard_network_snr_plus_exact_fisher_information_quality"
        if quality_enabled
        else "hard_network_snr_threshold"
    )
    if "selection_mode" not in pool or set(pool["selection_mode"].astype(str).unique()) != {expected_mode}:
        return False
    if quality_enabled and (
        "information_quality_pass" not in pool
        or "fdot_significance_selection" not in pool
        or "fractional_distance_error_selection" not in pool
    ):
        return False
    threshold = float(cfg.get("observing", {}).get("detection_snr_threshold", 7.0))
    if "selection_threshold" not in pool or not np.allclose(
        pool["selection_threshold"].to_numpy(dtype=float), threshold, rtol=0.0, atol=0.0
    ):
        return False
    if not catalogue_cache_is_current(pool, cfg):
        return False
    if not snr_cache_is_current(pool, cfg):
        return False
    sun = sun_position_from_config(cfg)
    for column, expected in zip(("sun_x_kpc", "sun_y_kpc", "sun_z_kpc"), sun):
        if column not in pool or not np.allclose(pool[column].iloc[0], expected, rtol=0.0, atol=1.0e-12):
            return False
    return True


def _pool_coarse_is_compatible(pool, cfg):
    if not selection_resolution_audits(cfg)["time_grid_enabled"]:
        return _pool_full_is_compatible(pool, cfg)
    required = {
        "pdet_time_coarse",
        "pdet_snr_time_coarse",
        "information_quality_pass_time_coarse",
        "selection_time_samples_coarse",
        "selection_coarse_config_fingerprint",
    }
    if not _pool_full_is_compatible(pool, cfg) or not required.issubset(pool.columns):
        return False
    fingerprints = set(
        pool["selection_coarse_config_fingerprint"].dropna().astype(str).unique()
    )
    if fingerprints != {selection_coarse_config_fingerprint(cfg)}:
        return False
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    full_samples = int((cfg.get("observing", {}) or {}).get("n_time_samples", 4096))
    coarse_samples = int(validation.get("coarse_time_samples", full_samples // 2))
    return set(pool["selection_time_samples_coarse"].astype(int).unique()) == {
        coarse_samples
    }


def _pool_is_compatible(pool, cfg):
    # The expensive pool is immutable numerical data.  Validation points,
    # tolerances and requested nested models belong only to the small status
    # file and must not force a Parquet rewrite (or race between calibration
    # members sharing the same pool).
    return _pool_coarse_is_compatible(pool, cfg)


def ensure_injection_pool(intrinsic_df, cfg):
    selection = cfg.get("selection", {}) or {}
    from .selection_dataset import (
        SelectionDataset,
        selection_dataset_config,
    )

    if selection_dataset_config(cfg)["enabled"]:
        try:
            return SelectionDataset.from_config(cfg)
        except (FileNotFoundError, ValueError):
            if not bool(selection.get("compute_pool_if_missing", True)):
                raise
            raise FileNotFoundError(
                "The partitioned selection dataset is not finalized. Run "
                "--stage selection_prepare, all configured selection_shard "
                "array tasks, and --stage selection_finalize. No monolithic "
                "fallback is allowed for this configuration."
            )
    path = Path(selection["injection_pool_path"])
    rebuild = bool(selection.get("rebuild", False))
    if path.exists() and not rebuild:
        pool = pd.read_parquet(path)
        if _pool_is_compatible(pool, cfg):
            audit_label = (
                "full/coarse"
                if selection_resolution_audits(cfg)["time_grid_enabled"]
                else "high-resolution-only"
            )
            print(
                f"[selection] Reusing compatible immutable {audit_label} "
                f"Fisher pool: {path}"
            )
            return pool
        if _pool_full_is_compatible(pool, cfg):
            if _pool_coarse_is_compatible(pool, cfg):
                print("[selection] Reusing immutable full and coarse Fisher pool.")
                return pool
            if not bool(selection.get("compute_pool_if_missing", True)):
                raise ValueError(
                    f"Selection pool {path} has a reusable full-Fisher checkpoint "
                    "but its coarse validation cache is stale."
                )
            print(
                "[selection] Reusing the compatible full-Fisher checkpoint and "
                "refreshing only the coarse time-grid audit."
            )
            pool = _attach_coarse_validation(pool, cfg)
            pool.to_parquet(path, index=False)
            return pool
        if not bool(selection.get("compute_pool_if_missing", True)):
            raise ValueError(
                f"Selection pool {path} is incompatible with {SELECTION_POOL_VERSION}; "
                "enable selection.rebuild or regenerate the pool."
            )
        print("[selection] Cached injection pool is incompatible; rebuilding it.")
    elif path.exists() and rebuild:
        print("[selection] Rebuilding the injection pool as requested by the configuration.")
    elif not bool(selection.get("compute_pool_if_missing", True)):
        raise FileNotFoundError(path)
    return make_injection_pool(intrinsic_df, cfg, path)
