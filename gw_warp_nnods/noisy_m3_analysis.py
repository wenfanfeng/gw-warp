from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml

from .asimov_closure import (
    ASIMOV_MODEL,
    _closure_table,
    _plot_joint_posteriors,
    _plot_marginals,
    _plot_parameter_closure,
    asimov_root,
    require_asimov_closure_pass,
)
from .catalogue import resolve_catalogue_source
from .model_registry import inference_case
from .plots import (
    CONTROLLED_RECOVERY_PLOT_VERSION,
    POSTERIOR_CURVE_QUANTILE_METHOD,
    RECOVERY_RESIDUAL_DEFINITION,
    plot_resolved_tomography_summary,
)
from .selection import (
    selection_config_fingerprint,
    selection_full_config_fingerprint,
)
from .selection_convergence import selection_loglike_tolerances
from .selection_support import PILOT_PARAMETER_DESIGN, pilot_support_fingerprint
from .utils import load_config


NOISY_M3_ANALYSIS_VERSION = "formal-single-noisy-M3-diagnostic-v2"
NOISY_M3_SELECTION_SCOPE = (
    "matched_static_warp_flare_posterior_only_no_cross_model_evidence"
)


def noisy_m3_analysis_root(cfg) -> Path:
    return Path(cfg["output_dir"]) / "noisy_M3_analysis"


def noisy_m3_status_path(cfg) -> Path:
    return noisy_m3_analysis_root(cfg) / "noisy_M3_analysis_status.json"


def noisy_m3_member_config_path(cfg) -> Path:
    return noisy_m3_analysis_root(cfg) / "noisy_M3_member_config.yaml"


def prepare_noisy_m3_member_config(config_path, cfg=None) -> Path:
    """Write a formal M3-only member config without changing shared data settings."""
    config_path = Path(config_path).resolve()
    base = resolve_catalogue_source(
        copy.deepcopy(cfg if cfg is not None else load_config(config_path))
    )
    if inference_case(base) != "controlled":
        raise ValueError("The noisy M3 workflow requires publication.case: controlled.")
    configured = list((base.get("nested_sampling", {}) or {}).get("models", []))
    if ASIMOV_MODEL not in configured:
        raise ValueError(f"Formal M3 is missing from nested_sampling.models={configured}.")
    if not bool(
        (base.get("inference", {}) or {}).get("simulate_measurement_noise", False)
    ):
        raise ValueError("The formal noisy M3 member requires measurement noise.")

    member = copy.deepcopy(base)
    member.setdefault("nested_sampling", {})["models"] = [ASIMOV_MODEL]
    member.setdefault("selection", {}).setdefault("validation", {})["models"] = [
        ASIMOV_MODEL
    ]
    member["noisy_m3_stage"] = {
        "scientific_scope": NOISY_M3_SELECTION_SCOPE,
        "base_config": str(config_path),
        "cross_model_evidence_authorized": False,
    }
    path = noisy_m3_member_config_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(member, sort_keys=False), encoding="utf-8")
    return path


def _archive_completed_cross_model_audit(selection_dir, status_path, table_path, status):
    fingerprint = str(status.get("selection_config_fingerprint", "unknown"))[:16]
    status_archive = selection_dir / f"selection_convergence_cross_model_{fingerprint}.json"
    table_archive = selection_dir / f"selection_convergence_cross_model_{fingerprint}.csv"
    for source, destination in (
        (status_path, status_archive),
        (table_path, table_archive),
    ):
        if destination.is_file():
            if destination.read_bytes() != source.read_bytes():
                raise ValueError(
                    f"Existing selection-audit archive differs from {source}: {destination}"
                )
        else:
            shutil.copy2(source, destination)
    return status_archive, table_archive


def _boolean_series(values: pd.Series) -> np.ndarray:
    """Parse CSV booleans without treating the string ``False`` as true."""
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.to_numpy(dtype=bool)
    normalized = values.astype(str).str.strip().str.lower()
    allowed = {"true", "false", "1", "0"}
    unexpected = sorted(set(normalized).difference(allowed))
    if unexpected:
        raise ValueError(f"Cannot parse boolean selection values {unexpected}.")
    return normalized.isin({"true", "1"}).to_numpy(dtype=bool)


def authorize_noisy_m3_selection_from_full_audit(base_cfg, member_cfg) -> dict:
    """Reuse completed M3 rows from a failed cross-model validation.

    The derived status authorizes only the M3 posterior.  The archived failed
    cross-model audit remains the binding result for any later Bayes-factor run.
    """
    base_cfg = resolve_catalogue_source(copy.deepcopy(base_cfg))
    member_cfg = resolve_catalogue_source(copy.deepcopy(member_cfg))
    if list((member_cfg.get("nested_sampling", {}) or {}).get("models", [])) != [
        ASIMOV_MODEL
    ]:
        raise ValueError("The derived selection status requires an M3-only member config.")

    selection_dir = Path(base_cfg["output_dir"]) / "selection"
    status_path = _require_file(
        selection_dir / "selection_convergence.json",
        "completed formal selection validation status",
    )
    status = json.loads(status_path.read_text(encoding="utf-8"))
    target_fingerprint = selection_config_fingerprint(member_cfg)
    if (
        status.get("selection_config_fingerprint") == target_fingerprint
        and status.get("authorization_scope") == NOISY_M3_SELECTION_SCOPE
        and bool(status.get("all_selection_gates_pass", False))
    ):
        return status

    if status.get("selection_error_gate_scope") != (
        "all_pairwise_cross_model_evidence_support_differences"
    ):
        raise ValueError(
            "The current selection status is neither a reusable cross-model audit "
            "nor an existing M3-only authorization."
        )
    if status.get("selection_full_config_fingerprint") != (
        selection_full_config_fingerprint(member_cfg)
    ):
        raise ValueError("The completed selection audit and M3 member config disagree.")

    source_summary = (status.get("model_gate_summary", {}) or {}).get(ASIMOV_MODEL)
    if not source_summary or not bool(
        source_summary.get("reference_shape_diagnostic_pass", False)
    ):
        raise RuntimeError(
            "The completed cross-model audit does not contain a passing M3 "
            "within-model posterior-shape diagnostic."
        )
    table_path = _require_file(
        selection_dir / str(status.get("table", "selection_convergence.csv")),
        "completed formal selection validation table",
    )
    table = pd.read_csv(table_path)
    m3_table = table.loc[table.model.astype(str) == ASIMOV_MODEL].copy()
    if len(m3_table) < 2:
        raise ValueError("The completed selection table has no M3 support rows.")
    reference = _boolean_series(m3_table.is_reference)
    tested = m3_table.loc[~reference].copy()
    resolution_tolerance, rqmc_tolerance = selection_loglike_tolerances(member_cfg)
    passes = {
        "node_doubling_pass": bool(
            (tested.node_doubling_absolute_shift <= resolution_tolerance).all()
        ),
        "time_grid_pass": bool(
            (tested.time_grid_absolute_shift <= resolution_tolerance).all()
        ),
        "rqmc_uncertainty_pass": bool(
            (tested.rqmc_95_halfwidth <= rqmc_tolerance).all()
        ),
    }
    if not all(passes.values()):
        raise RuntimeError(
            "The M3 rows in the completed selection audit do not pass the "
            f"configured posterior-shape limits: {passes}."
        )

    status_archive, table_archive = _archive_completed_cross_model_audit(
        selection_dir, status_path, table_path, status
    )
    for column, metric, tolerance in (
        ("node_doubling_pass", "node_doubling_absolute_shift", resolution_tolerance),
        ("time_grid_pass", "time_grid_absolute_shift", resolution_tolerance),
        ("rqmc_uncertainty_pass", "rqmc_95_halfwidth", rqmc_tolerance),
    ):
        m3_table[column] = m3_table[metric] <= tolerance
        m3_table.loc[reference, column] = True
    m3_table.to_csv(selection_dir / "selection_convergence.csv", index=False)

    maxima = {
        "max_node_doubling_absolute_shift": float(
            tested.node_doubling_absolute_shift.max()
        ),
        "max_time_grid_absolute_shift": float(tested.time_grid_absolute_shift.max()),
        "max_rqmc_95_halfwidth": float(tested.rqmc_95_halfwidth.max()),
    }

    def worst(metric):
        row = tested.loc[tested[metric].idxmax()]
        return {
            "model": ASIMOV_MODEL,
            "point_index": int(row.point_index),
            "value": float(row[metric]),
        }

    derived = copy.deepcopy(status)
    derived.update(
        {
            "selection_config_fingerprint": target_fingerprint,
            "parameter_points_tested": int(len(tested)),
            "selection_error_gate_scope": (
                "within_model_recovery_shape_relative_to_injected_reference"
            ),
            "validation_scope": "configured_models_evidence_posterior_support",
            "models_tested": [ASIMOV_MODEL],
            "validated_models": [ASIMOV_MODEL],
            "parameter_reference_by_model": {
                ASIMOV_MODEL: (
                    status.get("parameter_reference_by_model", {}) or {}
                ).get(ASIMOV_MODEL, {})
            },
            "authorization_scope": NOISY_M3_SELECTION_SCOPE,
            "cross_model_evidence_gate_required": False,
            "cross_model_evidence_authorized": False,
            "node_doubling_status": "passed",
            "time_grid_status": "passed",
            "node_doubling_pass": True,
            "time_grid_pass": True,
            "rqmc_uncertainty_pass": True,
            "enabled_selection_gates_pass": True,
            "all_selection_gates_pass": True,
            "publication_selection_gates_pass": True,
            "scientific_status": "formal_single_model_posterior_selection_validated",
            "table": "selection_convergence.csv",
            "worst_cases": {
                metric: worst(metric)
                for metric in (
                    "node_doubling_absolute_shift",
                    "time_grid_absolute_shift",
                    "rqmc_95_halfwidth",
                )
            },
            "derived_from_completed_cross_model_audit": {
                "status_archive": status_archive.name,
                "table_archive": table_archive.name,
                "cross_model_evidence_gate_pass": bool(
                    status.get("all_selection_gates_pass", False)
                ),
                "max_node_doubling_absolute_shift": status.get(
                    "max_node_doubling_absolute_shift"
                ),
                "max_time_grid_absolute_shift": status.get(
                    "max_time_grid_absolute_shift"
                ),
                "max_rqmc_95_halfwidth": status.get("max_rqmc_95_halfwidth"),
            },
            **maxima,
        }
    )
    model_summary = copy.deepcopy(source_summary)
    model_summary.update(
        {
            **maxima,
            "reference_shape_diagnostic_pass": True,
            "cross_model_evidence_gate_required": False,
            "cross_model_evidence_gate_pass": False,
            "all_selection_gates_pass": True,
        }
    )
    derived["model_gate_summary"] = {ASIMOV_MODEL: model_summary}
    design = str(derived.get("parameter_design", "")).lower()
    derived["pilot_support_fingerprint"] = (
        pilot_support_fingerprint(member_cfg, [ASIMOV_MODEL])
        if design == PILOT_PARAMETER_DESIGN
        else None
    )
    status_path.write_text(json.dumps(derived, indent=2), encoding="utf-8")
    (selection_dir / "selection_convergence_m3_posterior.json").write_text(
        json.dumps(derived, indent=2), encoding="utf-8"
    )
    return derived


def _require_file(path: Path, description: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return path


def _asimov_comparison(cfg, noisy_table: pd.DataFrame) -> pd.DataFrame:
    require_asimov_closure_pass(cfg)
    path = _require_file(
        asimov_root(cfg) / "asimov_M3_parameter_closure.csv",
        "accepted Asimov M3 parameter table",
    )
    asimov = pd.read_csv(path).set_index("parameter")
    noisy = noisy_table.set_index("parameter")
    if list(noisy.index) != list(asimov.index):
        raise ValueError(
            "Noisy and Asimov M3 parameter tables do not have the same ordering."
        )
    scale = np.maximum(
        np.abs(noisy["sigma68"].to_numpy(dtype=float)),
        np.finfo(float).tiny,
    )
    asimov_scale = np.maximum(
        np.abs(asimov["sigma68"].to_numpy(dtype=float)),
        np.finfo(float).tiny,
    )
    difference = (
        noisy["median"].to_numpy(dtype=float)
        - asimov["median"].to_numpy(dtype=float)
    )
    return pd.DataFrame(
        {
            "parameter": noisy.index,
            "truth": noisy["truth"].to_numpy(dtype=float),
            "asimov_median": asimov["median"].to_numpy(dtype=float),
            "noisy_median": noisy["median"].to_numpy(dtype=float),
            "asimov_sigma68": asimov_scale,
            "noisy_sigma68": scale,
            "noisy_minus_asimov_median": difference,
            "noisy_minus_asimov_in_noisy_sigma68": difference / scale,
            "noisy_to_asimov_sigma68_ratio": scale / asimov_scale,
            "noisy_truth_in_1sigma": noisy["truth_in_1sigma"].to_numpy(
                dtype=bool
            ),
            "noisy_truth_in_2sigma": noisy["truth_in_2sigma"].to_numpy(
                dtype=bool
            ),
            "noisy_truth_in_3sigma": noisy["truth_in_3sigma"].to_numpy(
                dtype=bool
            ),
        }
    )


def _measurement_realisation_audit(detected_path: Path, cfg) -> dict:
    columns = pd.read_parquet(
        detected_path,
        columns=[
            "measurement_realisation",
            "measurement_seed",
            "measurement_log_distance_draw_clipped",
            "measurement_radial_draw_clipped",
        ],
    )
    expected_seed = int(
        (cfg.get("inference", {}) or {}).get("measurement_noise_seed", -1)
    )
    methods = columns["measurement_realisation"].astype(str)
    stochastic = bool(len(methods) > 0 and methods.str.startswith("gaussian_").all())
    seed_match = bool(
        len(columns) > 0
        and np.all(columns["measurement_seed"].to_numpy(dtype=int) == expected_seed)
    )
    return {
        "row_count": int(len(columns)),
        "methods": {
            str(key): int(value)
            for key, value in methods.value_counts(dropna=False).items()
        },
        "expected_seed": expected_seed,
        "all_measurement_centres_stochastic": stochastic,
        "all_measurement_seeds_match": seed_match,
        "log_distance_draw_clipped_count": int(
            columns["measurement_log_distance_draw_clipped"]
            .astype(bool)
            .sum()
        ),
        "radial_draw_clipped_count": int(
            columns["measurement_radial_draw_clipped"].astype(bool).sum()
        ),
    }


def analyze_noisy_m3(cfg) -> dict:
    cfg = resolve_catalogue_source(copy.deepcopy(cfg))
    if inference_case(cfg) != "controlled":
        raise ValueError("The noisy M3 diagnostic requires publication.case: controlled.")
    require_asimov_closure_pass(cfg)

    root = Path(cfg["output_dir"])
    nested_dir = root / "nested"
    selection_status_path = _require_file(
        root / "selection" / "selection_convergence.json",
        "formal selection-convergence status",
    )
    samples_path = _require_file(
        nested_dir / f"nested_samples_{ASIMOV_MODEL}.csv",
        "formal noisy M3 nested samples",
    )
    summary_path = _require_file(
        nested_dir / f"nested_summary_{ASIMOV_MODEL}.json",
        "formal noisy M3 nested summary",
    )
    detected_path = _require_file(
        root / "detected_with_errors.parquet",
        "formal noisy Fisher catalogue",
    )

    samples = pd.read_csv(samples_path)
    nested_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    selection_status = json.loads(
        selection_status_path.read_text(encoding="utf-8")
    )
    measurement = _measurement_realisation_audit(detected_path, cfg)
    table = _closure_table(samples)
    table["diagnostic_role"] = (
        "single_noisy_measurement_realization_no_closure_gate"
    )

    outdir = noisy_m3_analysis_root(cfg)
    outdir.mkdir(parents=True, exist_ok=True)
    table_path = outdir / "noisy_M3_parameter_diagnostics.csv"
    table.to_csv(table_path, index=False)
    comparison = _asimov_comparison(cfg, table)
    comparison_path = outdir / "noisy_M3_vs_asimov_parameters.csv"
    comparison.to_csv(comparison_path, index=False)

    parameter_figure = outdir / "noisy_M3_parameter_offsets.pdf"
    _plot_parameter_closure(
        table,
        parameter_figure,
        title=r"Single noisy realization $M_3$ parameter offsets",
    )
    marginal_figure = outdir / "noisy_M3_posterior_marginals.pdf"
    _plot_marginals(
        samples,
        table,
        marginal_figure,
        title=r"Single noisy realization $M_3$ posterior marginals",
    )
    joint_figure = outdir / "noisy_M3_joint_posteriors.pdf"
    _plot_joint_posteriors(
        samples,
        table,
        joint_figure,
        title=r"Single noisy realization $M_3$ joint posteriors",
    )

    recovery_cfg = copy.deepcopy(cfg)
    recovery_cfg.setdefault("paper", {})["posterior_recovery_model"] = ASIMOV_MODEL
    recovery_figure = outdir / "noisy_M3_warp_flare_recovery.pdf"
    recovery_table = plot_resolved_tomography_summary(
        pd.DataFrame(index=np.arange(measurement["row_count"])),
        recovery_cfg,
        recovery_figure,
        model_name=recovery_cfg["spatial_model"]["fiducial_warp"],
        nested_dir=nested_dir,
    )

    nested_cfg = cfg.get("nested_sampling", {}) or {}
    marginalization = (
        (cfg.get("inference", {}) or {}).get("coordinate_marginalization", {})
        or {}
    )
    rqmc = marginalization.get("scrambled_sobol", {}) or {}
    expected_coordinate_nodes = int(rqmc.get("scrambles", 0)) * int(
        rqmc.get("nodes_per_scramble", 0)
    )
    contracts = {
        "controlled_case": inference_case(cfg) == "controlled",
        "model_is_M3": nested_summary.get("model") == ASIMOV_MODEL,
        "formal_not_pilot": not bool(nested_summary.get("pilot_run", True)),
        "scientific_nested_result": bool(
            nested_summary.get("scientific_valid", False)
        ),
        "selection_used": bool(
            nested_summary.get("selection_used_in_likelihood", False)
        ),
        "selection_publication_gates_pass": bool(
            selection_status.get("publication_selection_gates_pass", False)
        ),
        "selection_m3_validated": ASIMOV_MODEL
        in set(selection_status.get("validated_models", [])),
        "selection_scope_is_m3_posterior_only": (
            selection_status.get("selection_error_gate_scope")
            == "within_model_recovery_shape_relative_to_injected_reference"
            and selection_status.get("models_tested") == [ASIMOV_MODEL]
            and not bool(
                selection_status.get("cross_model_evidence_authorized", False)
            )
        ),
        "measurement_likelihood_covariance": (
            nested_summary.get("coordinate_covariance_semantics")
            == "measurement_likelihood"
        ),
        "production_coordinate_nodes": int(
            nested_summary.get("coordinate_integration_nodes", -1)
        )
        == expected_coordinate_nodes,
        "production_nlive": int(nested_summary.get("nlive", -1))
        == int(nested_cfg.get("nlive", -2)),
        "production_dlogz": np.isclose(
            float(nested_summary.get("dlogz", np.nan)),
            float(nested_cfg.get("dlogz", np.nan)),
        ),
        "measurement_noise_enabled": bool(
            (cfg.get("inference", {}) or {}).get(
                "simulate_measurement_noise", False
            )
        ),
        "stochastic_measurement_centres": measurement[
            "all_measurement_centres_stochastic"
        ],
        "measurement_seed_match": measurement["all_measurement_seeds_match"],
    }
    all_contracts = bool(all(contracts.values()))
    status = {
        "version": NOISY_M3_ANALYSIS_VERSION,
        "scientific_name": "Single noisy-realization M3 recovery diagnostic",
        "scientific_role": (
            "budget-gated formal M3 review before H0-H2 and numerical refinement"
        ),
        "model": ASIMOV_MODEL,
        "contracts": {key: bool(value) for key, value in contracts.items()},
        "all_contracts_pass": all_contracts,
        "analysis_ready_for_scientific_review": all_contracts,
        "scientific_status": (
            "formal_noisy_M3_ready_for_review"
            if all_contracts
            else "formal_noisy_M3_contract_failed"
        ),
        "single_realization_truth_coverage_is_diagnostic_only": True,
        "estimator_bias_or_coverage_claim_allowed": False,
        "all_parameters_truth_in_1sigma": bool(table.truth_in_1sigma.all()),
        "all_parameters_truth_in_2sigma": bool(table.truth_in_2sigma.all()),
        "all_parameters_truth_in_3sigma": bool(table.truth_in_3sigma.all()),
        "max_absolute_median_shift_sigma": float(
            table.absolute_median_shift_sigma.max()
        ),
        "max_absolute_noisy_minus_asimov_median_in_noisy_sigma68": float(
            np.max(
                np.abs(
                    comparison[
                        "noisy_minus_asimov_in_noisy_sigma68"
                    ].to_numpy(dtype=float)
                )
            )
        ),
        "posterior_curve_quantile_method": POSTERIOR_CURVE_QUANTILE_METHOD,
        "recovery_plot_version": CONTROLLED_RECOVERY_PLOT_VERSION,
        "recovery_residual_definition": RECOVERY_RESIDUAL_DEFINITION,
        "joint_posterior_region_method": (
            "weighted_2d_histogram_hpd_fixed_binomial_kernel_v1"
        ),
        "measurement_realisation": measurement,
        "selection_validation": {
            "models_tested": selection_status.get("models_tested", []),
            "validated_models": selection_status.get("validated_models", []),
            "authorization_scope": selection_status.get("authorization_scope"),
            "cross_model_evidence_authorized": bool(
                selection_status.get("cross_model_evidence_authorized", False)
            ),
            "max_node_doubling_absolute_shift": selection_status.get(
                "max_node_doubling_absolute_shift"
            ),
            "max_time_grid_absolute_shift": selection_status.get(
                "max_time_grid_absolute_shift"
            ),
            "max_rqmc_95_halfwidth": selection_status.get(
                "max_rqmc_95_halfwidth"
            ),
        },
        "products": {
            "parameter_table": table_path.name,
            "asimov_comparison_table": comparison_path.name,
            "parameter_figure": parameter_figure.name,
            "posterior_marginals_figure": marginal_figure.name,
            "joint_posteriors_figure": joint_figure.name,
            "warp_flare_recovery_table": recovery_figure.with_suffix(
                ".csv"
            ).name,
            "warp_flare_recovery_figure": recovery_figure.name,
        },
        "parameter_count": int(len(table)),
        "recovery_radius_points": int(len(recovery_table)),
    }
    noisy_m3_status_path(cfg).write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status


def require_noisy_m3_ready(cfg) -> dict:
    cfg = resolve_catalogue_source(copy.deepcopy(cfg))
    path = noisy_m3_status_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Finish and analyze the formal noisy M3 run first."
        )
    status = json.loads(path.read_text(encoding="utf-8"))
    if (
        status.get("version") != NOISY_M3_ANALYSIS_VERSION
        or not bool(status.get("analysis_ready_for_scientific_review", False))
    ):
        raise RuntimeError(f"The formal noisy M3 diagnostic is not ready: {path}")
    return status


def main():
    parser = argparse.ArgumentParser(
        description="Analyze or validate the budget-gated formal noisy M3 run."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--action",
        choices=(
            "prepare-m3-config",
            "authorize-m3-selection",
            "analyze",
            "require-ready",
        ),
        required=True,
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.action == "prepare-m3-config":
        path = prepare_noisy_m3_member_config(args.config, cfg)
        result = {
            "member_config": str(path),
            "selection_scope": NOISY_M3_SELECTION_SCOPE,
            "cross_model_evidence_authorized": False,
        }
    elif args.action == "authorize-m3-selection":
        path = prepare_noisy_m3_member_config(args.config, cfg)
        result = authorize_noisy_m3_selection_from_full_audit(
            cfg, load_config(path)
        )
    elif args.action == "analyze":
        result = analyze_noisy_m3(cfg)
    else:
        result = require_noisy_m3_ready(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
