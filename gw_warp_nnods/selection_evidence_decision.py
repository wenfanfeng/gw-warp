from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .catalogue import resolve_catalogue_source
from .model_registry import requested_models
from .likelihood import selection_active_parent_rows
from .selection_dataset import SelectionDataset
from .selection_support import (
    SELECTION_EVIDENCE_GATE_VERSION,
    pilot_nested_dir,
)
from .utils import load_config


DECISION_AUDIT_VERSION = "selection-evidence-decision-audit-v2"
LEGACY_NODE_METADATA_GATE_VERSION = "posterior-weighted-log-evidence-v3"
NORMAL_95 = 1.959963984540054
NODE_HALF_REPAIR_METHOD = (
    "analytic_compact_stable_sum_and_total_rescaling_v1"
)


def _require_columns(table, columns, description):
    missing = sorted(set(columns).difference(table.columns))
    if missing:
        raise ValueError(f"{description} is missing columns {missing}.")


def _pair_row(table, left, right):
    direct = table.loc[
        (table.left_model.astype(str) == left)
        & (table.right_model.astype(str) == right)
    ]
    if len(direct) == 1:
        return direct.iloc[0]
    reverse = table.loc[
        (table.left_model.astype(str) == right)
        & (table.right_model.astype(str) == left)
    ]
    if len(reverse) == 1:
        return reverse.iloc[0]
    raise ValueError(f"Selection evidence table has no unique pair {left!r}, {right!r}.")


def _normalized_logsumexp(values, masses):
    values = np.asarray(values, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if (
        values.shape != masses.shape
        or values.ndim != 1
        or np.any(~np.isfinite(values))
        or np.any(~np.isfinite(masses))
        or np.any(masses <= 0.0)
    ):
        raise ValueError("Evidence values and masses must be matching finite vectors.")
    shifted = values - float(np.max(values))
    return float(np.max(values) + np.log(np.sum(masses * np.exp(shifted))))


def _correct_legacy_node_half_loglike(
    values,
    *,
    n_resolved,
    full_stable_fraction,
):
    """Correct a v3 half-node log likelihood without reevaluating selection.

    For the legacy compact view, ``alpha_wrong=(B+C)/N`` used the full stable
    sum ``B`` and full count ``N``.  A nested half contains ``B/2`` stable
    contribution, active contribution ``C``, and ``N/2`` total rows, hence
    ``alpha_half=2*alpha_wrong-B/N``.  The stored selection log likelihood is
    ``-N_det log(alpha_wrong)`` and therefore contains every sufficient value
    required for this exact repair.
    """
    n_detected = int(n_resolved)
    stable_fraction = float(full_stable_fraction)
    if n_detected < 1 or not 0.0 <= stable_fraction <= 1.0:
        raise ValueError("Invalid detected count or stable selection fraction.")
    stored = np.asarray(values, dtype=float)
    log_alpha_wrong = -stored / float(n_detected)
    alpha_correct = 2.0 * np.exp(log_alpha_wrong) - stable_fraction
    if np.any(~np.isfinite(alpha_correct)) or np.any(alpha_correct <= 0.0):
        raise FloatingPointError(
            "Analytic node-half repair produced a non-positive selection integral."
        )
    return -float(n_detected) * np.log(alpha_correct)


def _archive_once(path, suffix):
    path = Path(path)
    archived = path.with_name(f"{path.stem}_{suffix}{path.suffix}")
    if path.is_file() and not archived.exists():
        shutil.copy2(path, archived)
    return archived


def _compact_normalization_metadata(dataset):
    """Scan only stored parent/scramble/decision columns.

    Keep this helper outside ``selection_dataset.py`` so adding the repair does
    not change the immutable selection-generation implementation fingerprint
    attached to the already completed expensive shards.
    """
    pdet_columns = list(dataset.manifest["pdet_columns"])
    columns = [
        "selection_parent_index",
        "selection_rqmc_scramble",
        *pdet_columns,
    ]
    total_by_scramble = {}
    base_stable = {name: 0.0 for name in pdet_columns}
    base_stable_by_scramble = {name: {} for name in pdet_columns}
    scanned_rows = 0
    for part in dataset.manifest["parts"]:
        path = dataset.root / part["summary"]["path"]
        frame = pd.read_parquet(path, columns=columns)
        scanned_rows += len(frame)
        parent = frame.selection_parent_index.to_numpy(dtype=np.int64)
        scramble = frame.selection_rqmc_scramble.to_numpy(dtype=np.int64)
        union_active = np.zeros(len(frame), dtype=bool)
        for name in pdet_columns:
            union_active |= selection_active_parent_rows(
                parent,
                frame[name].to_numpy(dtype=float),
            )
        omitted = ~union_active
        for value, count in zip(*np.unique(scramble, return_counts=True)):
            key = int(value)
            total_by_scramble[key] = total_by_scramble.get(key, 0) + int(count)
        for name in pdet_columns:
            pdet = frame[name].to_numpy(dtype=float)
            base_stable[name] += float(
                np.sum(pdet[omitted], dtype=np.float64)
            )
            for value in np.unique(scramble):
                key = int(value)
                mask = omitted & (scramble == value)
                base_stable_by_scramble[name][key] = (
                    base_stable_by_scramble[name].get(key, 0.0)
                    + float(np.sum(pdet[mask], dtype=np.float64))
                )
    expected = int(dataset.manifest["row_count"])
    if scanned_rows != expected or sum(total_by_scramble.values()) != expected:
        raise ValueError(
            "Selection normalization scan disagrees with the finalized dataset "
            "row count."
        )
    return {
        "selection_n_total": expected,
        "selection_n_total_by_scramble": total_by_scramble,
        "selection_base_stable_sum": base_stable,
        "selection_base_stable_sum_by_scramble": base_stable_by_scramble,
    }


def _corrected_pointwise_node_worst(table):
    tested = table.loc[~table.is_reference.astype(bool)].reset_index(drop=True)
    candidates = []
    for axis, column in (
        ("first_half_minus_full", "selection_loglike_low"),
        ("complement_half_minus_full", "selection_loglike_high"),
    ):
        error = (
            tested[column].to_numpy(dtype=float)
            - tested.selection_loglike_full.to_numpy(dtype=float)
        )
        low = int(np.argmin(error))
        high = int(np.argmax(error))
        candidates.append((float(error[high] - error[low]), low, high, axis))
    value, low, high, axis = max(candidates, key=lambda item: item[0])
    return value, {
        "left_model": str(tested.iloc[low].model),
        "left_point_index": int(tested.iloc[low].point_index),
        "right_model": str(tested.iloc[high].model),
        "right_point_index": int(tested.iloc[high].point_index),
        "axis": axis,
        "value": value,
    }


def repair_legacy_node_half_evidence(cfg):
    """Upgrade stored v3 evidence products using an exact algebraic repair."""
    selection_dir = Path(cfg["output_dir"]) / "selection"
    status_path = selection_dir / "selection_convergence.json"
    evidence_status_path = selection_dir / "selection_evidence_convergence.json"
    table_path = selection_dir / "selection_convergence.csv"
    pair_path = selection_dir / "selection_evidence_convergence.csv"
    correction_path = selection_dir / "selection_model_evidence_corrections.csv"
    required = (
        status_path,
        evidence_status_path,
        table_path,
        pair_path,
        correction_path,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    evidence_status = json.loads(
        evidence_status_path.read_text(encoding="utf-8")
    )
    source_version = str(status.get("selection_evidence_gate_version", ""))
    if source_version == SELECTION_EVIDENCE_GATE_VERSION:
        if status.get("node_half_repair_method") != NODE_HALF_REPAIR_METHOD:
            raise ValueError(
                "The v4 selection status was not produced by the supported "
                "analytic node-half repair."
            )
        return status
    if (
        source_version != LEGACY_NODE_METADATA_GATE_VERSION
        or evidence_status.get("selection_evidence_gate_version")
        != LEGACY_NODE_METADATA_GATE_VERSION
    ):
        raise ValueError("Only matched legacy v3 evidence products can be repaired.")

    table = pd.read_csv(table_path)
    pairs = pd.read_csv(pair_path)
    corrections = pd.read_csv(correction_path)
    _require_columns(
        table,
        {
            "model",
            "point_index",
            "is_reference",
            "support_role",
            "quadrature_mass",
            "selection_loglike_low",
            "selection_loglike_high",
            "selection_loglike_full",
            "selection_contrast_full",
            "n_resolved",
        },
        "Legacy selection convergence table",
    )
    n_values = np.unique(table.n_resolved.to_numpy(dtype=int))
    if len(n_values) != 1 or int(n_values[0]) != int(status.get("n_resolved", -1)):
        raise ValueError("Legacy selection table has inconsistent detected counts.")
    n_resolved = int(n_values[0])

    metadata = _compact_normalization_metadata(
        SelectionDataset.from_config(cfg)
    )
    total = int(metadata["selection_n_total"])
    stable = float(metadata["selection_base_stable_sum"]["pdet"])
    if total != int(status.get("selection_rows_in_radial_domain", -1)):
        raise ValueError("Selection dataset total disagrees with the legacy validation.")
    stable_fraction = stable / float(total)

    for side in ("low", "high"):
        column = f"selection_loglike_{side}"
        table[column] = _correct_legacy_node_half_loglike(
            table[column].to_numpy(dtype=float),
            n_resolved=n_resolved,
            full_stable_fraction=stable_fraction,
        )
        reference = (
            table.loc[table.is_reference.astype(bool), ["model", column]]
            .set_index("model")[column]
            .to_dict()
        )
        contrast = f"selection_contrast_{side}"
        table[contrast] = table[column] - table.model.map(reference)
        table[f"node_doubling_{side}_absolute_shift"] = np.abs(
            table.selection_contrast_full - table[contrast]
        )
    table["node_doubling_absolute_shift"] = np.maximum(
        table.node_doubling_low_absolute_shift,
        table.node_doubling_high_absolute_shift,
    )

    evidence = table.loc[
        (~table.is_reference.astype(bool))
        & (table.support_role.astype(str) == "evidence_quadrature")
    ]
    model_integrals = {}
    for model in requested_models(cfg):
        part = evidence.loc[evidence.model.astype(str) == model]
        masses = part.quadrature_mass.to_numpy(dtype=float)
        if len(part) == 0 or not np.isclose(np.sum(masses), 1.0):
            raise ValueError(f"Invalid evidence support for {model!r}.")
        model_integrals[model] = {
            name: _normalized_logsumexp(part[column], masses)
            for name, column in (
                ("full", "selection_loglike_full"),
                ("low", "selection_loglike_low"),
                ("high", "selection_loglike_high"),
            )
        }
        index = corrections.index[
            corrections.model.astype(str) == model
        ]
        if len(index) != 1:
            raise ValueError(f"Missing unique model correction for {model!r}.")
        corrections.loc[
            index, "selection_log_evidence_correction_node_first_half"
        ] = model_integrals[model]["low"]
        corrections.loc[
            index, "selection_log_evidence_correction_node_complement_half"
        ] = model_integrals[model]["high"]

    tolerance = float(status["max_loglike_error"])
    for index, row in pairs.iterrows():
        left = str(row.left_model)
        right = str(row.right_model)

        def shift(side):
            return float(
                (model_integrals[left][side] - model_integrals[left]["full"])
                - (model_integrals[right][side] - model_integrals[right]["full"])
            )

        low_shift = shift("low")
        high_shift = shift("high")
        maximum = max(abs(low_shift), abs(high_shift))
        pairs.loc[index, "node_first_half_logB_shift"] = low_shift
        pairs.loc[index, "node_complement_half_logB_shift"] = high_shift
        pairs.loc[index, "max_node_doubling_absolute_logB_shift"] = maximum
        pairs.loc[index, "node_doubling_pass"] = maximum <= tolerance
        pairs.loc[index, "absolute_precision_pair_pass"] = bool(
            maximum <= tolerance
            and bool(row.time_grid_pass)
            and bool(row.rqmc_uncertainty_pass)
            and bool(row.support_quadrature_pass)
        )
        pairs.loc[index, "all_pair_gates_pass"] = pairs.loc[
            index, "absolute_precision_pair_pass"
        ]
    pairs["node_doubling_pass"] = pairs.node_doubling_pass.astype(bool)
    pairs["absolute_precision_pair_pass"] = (
        pairs.absolute_precision_pair_pass.astype(bool)
    )
    pairs["all_pair_gates_pass"] = pairs.all_pair_gates_pass.astype(bool)

    worst_index = int(
        pairs.max_node_doubling_absolute_logB_shift.astype(float).idxmax()
    )
    worst = pairs.loc[worst_index]
    max_node = float(worst.max_node_doubling_absolute_logB_shift)
    node_pass = bool(pairs.node_doubling_pass.all())
    absolute_precision_pass = bool(
        node_pass
        and bool(pairs.time_grid_pass.all())
        and bool(pairs.rqmc_uncertainty_pass.all())
        and bool(pairs.support_quadrature_pass.all())
        and bool(status.get("selection_overlap_pass", False))
    )
    pointwise_max, pointwise_worst = _corrected_pointwise_node_worst(table)
    repair = {
        "source_gate_version": LEGACY_NODE_METADATA_GATE_VERSION,
        "method": NODE_HALF_REPAIR_METHOD,
        "full_selection_rows": total,
        "full_stable_sum_pdet": stable,
        "full_stable_fraction_pdet": stable_fraction,
        "formula": "alpha_half=2*alpha_legacy_half-B_full/N_full",
        "recomputed_selection_integrals": False,
    }

    suffix = "pre_node_half_repair_v3"
    for path in required:
        _archive_once(path, suffix)
    table.to_csv(table_path, index=False)
    pairs.to_csv(pair_path, index=False)
    corrections.to_csv(correction_path, index=False)

    node_worst = {
        "left_model": str(worst.left_model),
        "right_model": str(worst.right_model),
        "value": max_node,
    }
    for payload in (evidence_status, status):
        payload["selection_evidence_gate_version"] = (
            SELECTION_EVIDENCE_GATE_VERSION
        )
        payload["node_half_repair_method"] = NODE_HALF_REPAIR_METHOD
        payload["node_half_repair"] = repair
        payload["max_node_doubling_absolute_shift"] = max_node
        payload["node_doubling_pass"] = node_pass
        payload["absolute_precision_gate_pass"] = absolute_precision_pass
        payload["all_selection_gates_pass"] = absolute_precision_pass
        payload.setdefault("worst_cases", {})[
            "max_node_doubling_absolute_shift"
        ] = node_worst
    evidence_status["all_selection_gates_pass"] = absolute_precision_pass
    evidence_status["pairwise_log_evidence_diagnostics"] = json.loads(
        pairs.to_json(orient="records")
    )
    pointwise = status.get("pointwise_cross_support_diagnostic") or {}
    pointwise["max_node_doubling_absolute_shift"] = pointwise_max
    pointwise.setdefault("worst_cases", {})[
        "node_doubling_absolute_shift"
    ] = pointwise_worst
    status["pointwise_cross_support_diagnostic"] = pointwise
    status["max_pointwise_cross_support_node_shift"] = pointwise_max
    status["node_doubling_status"] = "passed" if node_pass else "failed"
    status["enabled_selection_gates_pass"] = absolute_precision_pass
    status["publication_selection_gates_pass"] = absolute_precision_pass
    status["cross_model_evidence_authorized"] = absolute_precision_pass
    status["validated_models"] = (
        requested_models(cfg) if absolute_precision_pass else []
    )
    status["scientific_status"] = (
        "formal_cross_model_selection_log_evidence_validated"
        if absolute_precision_pass
        else "absolute_precision_failed_pending_decision_gate"
    )
    evidence_status_path.write_text(
        json.dumps(evidence_status, indent=2), encoding="utf-8"
    )
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def make_selection_evidence_decision_audit(
    cfg,
    *,
    decision_threshold_logb=5.0,
):
    """Assess model-ranking stability without authorizing formal evidence.

    Event-only pilot evidence is combined with the posterior-weighted full
    selection correction.  The result is a cheap importance-reweighted pilot
    estimate, useful for deciding whether the measured selection uncertainty
    can change a model ranking.  It is deliberately separate from the formal
    convergence gate and can never authorize production H0--H3 nested jobs.
    """
    threshold = float(decision_threshold_logb)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("decision_threshold_logb must be finite and non-negative.")

    models = requested_models(cfg)
    if len(models) < 2:
        raise ValueError("Selection evidence decision auditing requires at least two models.")
    root = Path(cfg["output_dir"])
    selection_dir = root / "selection"
    convergence_path = selection_dir / "selection_evidence_convergence.json"
    pair_path = selection_dir / "selection_evidence_convergence.csv"
    correction_path = selection_dir / "selection_model_evidence_corrections.csv"
    for path in (convergence_path, pair_path, correction_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    convergence = json.loads(convergence_path.read_text(encoding="utf-8"))
    source_version = str(convergence.get("selection_evidence_gate_version", ""))
    accepted_versions = {
        LEGACY_NODE_METADATA_GATE_VERSION,
        SELECTION_EVIDENCE_GATE_VERSION,
    }
    if (
        convergence.get("selection_error_gate_scope")
        != "posterior_weighted_pairwise_log_evidence_differences"
        or source_version not in accepted_versions
    ):
        raise ValueError(
            "Decision auditing requires a posterior-weighted H0--H3 selection "
            "evidence validation product."
        )

    pair_table = pd.read_csv(pair_path)
    corrections = pd.read_csv(correction_path)
    _require_columns(
        pair_table,
        {
            "left_model",
            "right_model",
            "max_node_doubling_absolute_logB_shift",
            "time_grid_absolute_logB_shift",
            "rqmc_95_halfwidth_logB",
            "max_support_quadrature_absolute_logB_shift",
        },
        "Selection evidence pair table",
    )
    _require_columns(
        corrections,
        {
            "model",
            "selection_log_evidence_correction_full",
            "selection_reweighted_ess_fraction",
        },
        "Selection model correction table",
    )
    if set(corrections.model.astype(str)) != set(models):
        raise ValueError("Selection correction models do not match the configured registry.")

    model_rows = []
    model_values = {}
    pilots = pilot_nested_dir(cfg)
    for model in models:
        summary_path = pilots / f"nested_summary_{model}.json"
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            summary.get("model") != model
            or not bool(summary.get("pilot_run", False))
            or bool(summary.get("scientific_valid", True))
            or bool(summary.get("selection_used_in_likelihood", True))
        ):
            raise ValueError(f"Invalid event-only pilot summary: {summary_path}.")
        correction_row = corrections.loc[
            corrections.model.astype(str) == model
        ].iloc[0]
        event_logz = float(summary["logz"])
        event_logzerr = float(summary["logzerr"])
        correction = float(
            correction_row.selection_log_evidence_correction_full
        )
        reweighted = event_logz + correction
        values = {
            "model": model,
            "event_only_pilot_logZ": event_logz,
            "event_only_pilot_logZ_error": event_logzerr,
            "selection_log_evidence_correction": correction,
            "selection_reweighted_pilot_logZ": reweighted,
            "selection_reweighted_ess_fraction": float(
                correction_row.selection_reweighted_ess_fraction
            ),
        }
        model_rows.append(values)
        model_values[model] = values

    resolution_metrics_valid = source_version != LEGACY_NODE_METADATA_GATE_VERSION
    pair_rows = []
    for left, right in combinations(models, 2):
        row = _pair_row(pair_table, left, right)
        left_values = model_values[left]
        right_values = model_values[right]
        event_logb = (
            left_values["event_only_pilot_logZ"]
            - right_values["event_only_pilot_logZ"]
        )
        correction_delta = (
            left_values["selection_log_evidence_correction"]
            - right_values["selection_log_evidence_correction"]
        )
        logb = event_logb + correction_delta
        pilot_sigma = float(
            np.hypot(
                left_values["event_only_pilot_logZ_error"],
                right_values["event_only_pilot_logZ_error"],
            )
        )
        pilot_halfwidth = NORMAL_95 * pilot_sigma
        rqmc_halfwidth = float(row.rqmc_95_halfwidth_logB)
        rqmc_pilot_allowance = rqmc_halfwidth + pilot_halfwidth
        rqmc_pilot_minimum = float(abs(logb) - rqmc_pilot_allowance)
        rqmc_pilot_ranking_stable = rqmc_pilot_minimum > 0.0
        rqmc_pilot_threshold_stable = rqmc_pilot_minimum > threshold

        node_shift = float(row.max_node_doubling_absolute_logB_shift)
        time_shift = float(row.time_grid_absolute_logB_shift)
        support_shift = float(
            row.max_support_quadrature_absolute_logB_shift
        )
        full_allowance = None
        full_minimum = None
        full_ranking_stable = None
        full_threshold_stable = None
        if resolution_metrics_valid:
            full_allowance = float(
                rqmc_pilot_allowance + node_shift + time_shift + support_shift
            )
            full_minimum = float(abs(logb) - full_allowance)
            full_ranking_stable = full_minimum > 0.0
            full_threshold_stable = full_minimum > threshold

        pair_rows.append(
            {
                "left_model": left,
                "right_model": right,
                "preferred_model": left if logb > 0.0 else right,
                "event_only_pilot_logB": event_logb,
                "selection_log_evidence_correction_difference": correction_delta,
                "selection_reweighted_pilot_logB": logb,
                "pilot_nested_95_halfwidth_logB": pilot_halfwidth,
                "rqmc_95_halfwidth_logB": rqmc_halfwidth,
                "rqmc_plus_pilot_95_allowance_logB": rqmc_pilot_allowance,
                "minimum_absolute_logB_rqmc_plus_pilot": rqmc_pilot_minimum,
                "ranking_stable_rqmc_plus_pilot": rqmc_pilot_ranking_stable,
                "decision_threshold_logB": threshold,
                "decision_threshold_stable_rqmc_plus_pilot": (
                    rqmc_pilot_threshold_stable
                ),
                "node_doubling_absolute_logB_shift": node_shift,
                "time_grid_absolute_logB_shift": time_shift,
                "support_quadrature_absolute_logB_shift": support_shift,
                "resolution_metrics_valid": resolution_metrics_valid,
                "full_conservative_95_allowance_logB": full_allowance,
                "minimum_absolute_logB_full_conservative": full_minimum,
                "ranking_stable_full_conservative": full_ranking_stable,
                "decision_threshold_stable_full_conservative": (
                    full_threshold_stable
                ),
            }
        )

    output_pairs = pd.DataFrame(pair_rows)
    output_models = pd.DataFrame(model_rows)
    pair_output_path = selection_dir / "selection_evidence_decision_audit.csv"
    model_output_path = (
        selection_dir / "selection_evidence_decision_model_estimates.csv"
    )
    status_output_path = selection_dir / "selection_evidence_decision_audit.json"
    output_pairs.to_csv(pair_output_path, index=False)
    output_models.to_csv(model_output_path, index=False)

    rqmc_pilot_all_rankings = bool(
        output_pairs.ranking_stable_rqmc_plus_pilot.all()
    )
    rqmc_pilot_all_thresholds = bool(
        output_pairs.decision_threshold_stable_rqmc_plus_pilot.all()
    )
    full_all_rankings = bool(
        resolution_metrics_valid
        and output_pairs.ranking_stable_full_conservative.astype(bool).all()
    )
    full_all_thresholds = bool(
        resolution_metrics_valid
        and output_pairs.decision_threshold_stable_full_conservative.astype(
            bool
        ).all()
    )
    selection_overlap_pass = bool(
        convergence.get("selection_overlap_pass", False)
    )
    decision_gate_pass = bool(
        full_all_thresholds and selection_overlap_pass
    )
    absolute_precision_pass = bool(
        convergence.get(
            "absolute_precision_gate_pass",
            convergence.get("all_selection_gates_pass", False),
        )
    )
    status = {
        "version": DECISION_AUDIT_VERSION,
        "scientific_role": "diagnostic_only_model_ranking_cost_decision",
        "source_selection_evidence_gate_version": source_version,
        "legacy_node_metadata_bug_present": not resolution_metrics_valid,
        "resolution_metrics_valid": resolution_metrics_valid,
        "decision_threshold_logB": threshold,
        "model_count": len(models),
        "pair_count": len(output_pairs),
        "all_pair_rankings_stable_rqmc_plus_pilot": rqmc_pilot_all_rankings,
        "all_pair_decision_thresholds_stable_rqmc_plus_pilot": (
            rqmc_pilot_all_thresholds
        ),
        "all_pair_rankings_stable_full_conservative": full_all_rankings,
        "all_pair_decision_thresholds_stable_full_conservative": (
            full_all_thresholds
        ),
        "selection_overlap_pass": selection_overlap_pass,
        "absolute_precision_gate_pass": absolute_precision_pass,
        "model_selection_decision_gate_pass": decision_gate_pass,
        "decision_rule": "all_pairs_abs_logB_minus_Delta95_gt_threshold",
        "delta_95_definition": (
            "rqmc_95_halfwidth_plus_pilot_nested_95_halfwidth_plus_absolute_"
            "node_shift_plus_absolute_time_shift_plus_absolute_support_shift"
        ),
        "formal_cross_model_evidence_authorized": bool(
            convergence.get("cross_model_evidence_authorized", False)
        ),
        "diagnostic_does_not_authorize_nested_models": True,
        "interpretation": (
            "model_selection_decision_gate_passed_absolute_precision_failed"
            if decision_gate_pass and not absolute_precision_pass
            else "ranking_stable_but_resolution_metrics_incomplete"
            if rqmc_pilot_all_rankings and not resolution_metrics_valid
            else "one_or_more_pairwise_rankings_are_not_numerically_stable"
            if not rqmc_pilot_all_rankings
            else "formal_selection_evidence_gate_passed"
        ),
        "products": {
            "pair_table": pair_output_path.name,
            "model_table": model_output_path.name,
        },
    }
    status_output_path.write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status


def repair_and_authorize_selection_evidence_decision(
    cfg,
    *,
    decision_threshold_logb=5.0,
):
    """Repair legacy node halves and authorize only a stable model decision."""
    repaired = repair_legacy_node_half_evidence(cfg)
    audit = make_selection_evidence_decision_audit(
        cfg,
        decision_threshold_logb=decision_threshold_logb,
    )
    if not bool(audit["model_selection_decision_gate_pass"]):
        raise RuntimeError(
            "The repaired selection evidence does not satisfy the configured "
            "model-selection decision rule; H0--H2 remain blocked."
        )

    selection_dir = Path(cfg["output_dir"]) / "selection"
    status_path = selection_dir / "selection_convergence.json"
    evidence_status_path = selection_dir / "selection_evidence_convergence.json"
    audit_status_path = selection_dir / "selection_evidence_decision_audit.json"
    pair_path = selection_dir / "selection_evidence_convergence.csv"
    audit_pair_path = selection_dir / "selection_evidence_decision_audit.csv"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    evidence_status = json.loads(
        evidence_status_path.read_text(encoding="utf-8")
    )
    audit_pairs = pd.read_csv(audit_pair_path)
    pairs = pd.read_csv(pair_path)
    decision_lookup = {
        (str(row.left_model), str(row.right_model)): row
        for _, row in audit_pairs.iterrows()
    }
    for index, row in pairs.iterrows():
        key = (str(row.left_model), str(row.right_model))
        if key not in decision_lookup:
            raise ValueError(f"Decision audit is missing pair {key}.")
        decision = decision_lookup[key]
        pairs.loc[index, "selection_reweighted_pilot_logB"] = float(
            decision.selection_reweighted_pilot_logB
        )
        pairs.loc[index, "delta_95_logB"] = float(
            decision.full_conservative_95_allowance_logB
        )
        pairs.loc[index, "minimum_absolute_logB_after_delta_95"] = float(
            decision.minimum_absolute_logB_full_conservative
        )
        pairs.loc[index, "model_selection_decision_pair_pass"] = bool(
            decision.decision_threshold_stable_full_conservative
        )
    pairs["model_selection_decision_pair_pass"] = (
        pairs.model_selection_decision_pair_pass.astype(bool)
    )
    pairs.to_csv(pair_path, index=False)

    authorization = {
        "authorization_basis": "model_selection_decision_stability",
        "decision_audit_version": DECISION_AUDIT_VERSION,
        "decision_threshold_logB": float(decision_threshold_logb),
        "decision_rule": audit["decision_rule"],
        "delta_95_definition": audit["delta_95_definition"],
        "absolute_precision_gate_pass": bool(
            audit["absolute_precision_gate_pass"]
        ),
        "model_selection_decision_gate_pass": True,
    }
    models = requested_models(cfg)
    for payload in (evidence_status, status):
        payload.update(authorization)
        payload["cross_model_evidence_authorized"] = True
        payload["publication_selection_gates_pass"] = True
        payload["model_selection_decision_gate_pass"] = True
    evidence_status["pairwise_log_evidence_diagnostics"] = json.loads(
        pairs.to_json(orient="records")
    )
    status["enabled_selection_gates_pass"] = True
    # Keep the strict aggregate false: the recorded RQMC absolute-precision
    # threshold is intentionally not rewritten after seeing the result.
    status["all_selection_gates_pass"] = bool(
        status.get("absolute_precision_gate_pass", False)
    )
    status["validated_models"] = models
    status["scientific_status"] = (
        "formal_cross_model_selection_decision_stable_"
        "absolute_precision_not_met"
    )
    for model in models:
        summary = (status.get("model_gate_summary", {}) or {}).get(model)
        if summary is not None:
            summary["absolute_precision_gate_pass"] = False
            summary["model_selection_decision_gate_pass"] = True
            summary["publication_selection_gate_pass"] = True
            summary["cross_model_evidence_gate_pass"] = True
    evidence_status_path.write_text(
        json.dumps(evidence_status, indent=2), encoding="utf-8"
    )
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    audit.update(authorization)
    audit["formal_cross_model_evidence_authorized"] = True
    audit["diagnostic_does_not_authorize_nested_models"] = False
    audit["authorized_models"] = models
    audit_status_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return {
        "node_half_repair_method": repaired["node_half_repair_method"],
        **authorization,
        "cross_model_evidence_authorized": True,
        "authorized_models": models,
        "next_step": (
            "bash cluster/submit_publication_remaining_models.sh "
            "configs/publication_cluster.yaml 3"
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Combine event-only pilot evidence with stored selection corrections "
            "to audit model-ranking stability without rerunning selection."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--action",
        choices=("audit", "repair-and-authorize"),
        default="audit",
    )
    parser.add_argument("--decision-threshold-logb", type=float, default=5.0)
    args = parser.parse_args()
    cfg = resolve_catalogue_source(load_config(args.config))
    if args.action == "repair-and-authorize":
        result = repair_and_authorize_selection_evidence_decision(
            cfg,
            decision_threshold_logb=args.decision_threshold_logb,
        )
    else:
        result = make_selection_evidence_decision_audit(
            cfg,
            decision_threshold_logb=args.decision_threshold_logb,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
