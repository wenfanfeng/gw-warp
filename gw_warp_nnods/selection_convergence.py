from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import qmc, t as student_t

from .analysis_domain import radial_analysis_domain, restrict_radial_analysis
from .likelihood import (
    PARAMETER_NAMES,
    SELECTION_CONTROL_VARIATE_VERSION,
    log_alpha,
    matched_m3_reference_theta,
    parameter_names,
    prior_transform,
    selection_active_parent_rows,
)
from .selection_support import (
    EVIDENCE_QUADRATURE_ROLE,
    EVIDENCE_SUPPORT_VERSION,
    PILOT_PARAMETER_DESIGN,
    SELECTION_EVIDENCE_GATE_VERSION,
    SHAPE_DIAGNOSTIC_ROLE,
    NATIVE_POSTERIOR_SHAPE_GATE_VERSION,
    load_pilot_support_table,
    pilot_support_fingerprint,
)
from .model_registry import (
    NATIVE_RECOVERY_MODEL,
    NATIVE_RECOVERY_MODELS,
    inference_case,
    requested_models,
)
from .quality import information_quality_mask
from .selection import (
    SELECTION_POOL_VERSION,
    SELECTION_RQMC_METHOD,
    SELECTION_VALIDATION_VERSION,
    selection_coarse_config_fingerprint,
    selection_config_fingerprint,
    selection_full_config_fingerprint,
    selection_resolution_audits,
)
from .utils import load_config
from .tdi_gwspace import CARRIER_PHASE_AVERAGE_METHOD
M3_MODEL = "matched_static_warp_flare"
DEFAULT_MAX_LOGLIKE_ERROR = 0.1
DEFAULT_MAX_RQMC_LOGLIKE_ERROR = 0.15
DEFAULT_MAX_SUPPORT_LOGEVIDENCE_ERROR = 0.1
DEFAULT_MIN_SELECTION_REWEIGHTED_ESS_FRACTION = 0.25
PRIOR_PARAMETER_DESIGN = "per_model_antithetic_prior_sobol"
M3_TRUTH = matched_m3_reference_theta()


def selection_loglike_tolerances(cfg):
    """Return resolution and RQMC log-likelihood error limits.

    An older config with only ``max_loglike_error`` retains its original
    single-limit semantics. New configs can relax only the finite-scramble
    RQMC uncertainty without weakening node-doubling or time-grid audits.
    """
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    resolution = float(
        validation.get("max_loglike_error", DEFAULT_MAX_LOGLIKE_ERROR)
    )
    rqmc_default = (
        resolution
        if "max_loglike_error" in validation
        else DEFAULT_MAX_RQMC_LOGLIKE_ERROR
    )
    rqmc = float(validation.get("max_rqmc_loglike_error", rqmc_default))
    return resolution, rqmc


def selection_time_grid_tolerance(cfg):
    """Return the time-grid-specific log-likelihood error limit.

    By default this is exactly the node-doubling resolution tolerance. A
    separate value is permitted so a case-specific time-grid audit can be
    documented without silently weakening the node-doubling gate.
    """
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    resolution, _ = selection_loglike_tolerances(cfg)
    tolerance = float(
        validation.get("max_time_grid_loglike_error", resolution)
    )
    if tolerance <= 0.0:
        raise ValueError("max_time_grid_loglike_error must be positive.")
    return tolerance


def selection_evidence_support_tolerances(cfg):
    """Return posterior-quadrature accuracy and overlap requirements."""
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    support = float(
        validation.get(
            "max_support_logevidence_error",
            DEFAULT_MAX_SUPPORT_LOGEVIDENCE_ERROR,
        )
    )
    min_ess_fraction = float(
        validation.get(
            "min_selection_reweighted_ess_fraction",
            DEFAULT_MIN_SELECTION_REWEIGHTED_ESS_FRACTION,
        )
    )
    if support <= 0.0:
        raise ValueError("max_support_logevidence_error must be positive.")
    if not 0.0 < min_ess_fraction <= 1.0:
        raise ValueError(
            "min_selection_reweighted_ess_fraction must lie in (0, 1]."
        )
    return support, min_ess_fraction


def _archive_previous_validation(outdir):
    """Preserve an earlier gate result before a new fingerprint overwrites it."""
    outdir = Path(outdir)
    status_path = outdir / "selection_convergence.json"
    if not status_path.is_file():
        return
    try:
        previous = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    fingerprint = str(
        previous.get("selection_full_config_fingerprint", "unknown")
    )[:16]
    archive_status = (
        outdir / f"selection_convergence_previous_{fingerprint}.json"
    )
    if not archive_status.exists():
        shutil.copy2(status_path, archive_status)
    table_path = outdir / "selection_convergence.csv"
    archive_table = (
        outdir / f"selection_convergence_previous_{fingerprint}.csv"
    )
    if table_path.is_file() and not archive_table.exists():
        shutil.copy2(table_path, archive_table)
    for field in (
        "evidence_convergence_table",
        "evidence_convergence_status",
        "evidence_replicates",
        "model_evidence_corrections_table",
    ):
        name = previous.get(field)
        if not name:
            continue
        source = outdir / str(name)
        archive = outdir / f"{source.stem}_previous_{fingerprint}{source.suffix}"
        if source.is_file() and not archive.exists():
            shutil.copy2(source, archive)


def _model_reference(model):
    """Return a physically matched reference point for contrast errors."""
    if model in {"flat", "matched_flare_only"}:
        return M3_TRUTH[:2].copy()
    if model in {"matched_warp_only", M3_MODEL}:
        return M3_TRUTH.copy()
    if model == NATIVE_RECOVERY_MODEL:
        return np.asarray([0.0, 2.0, 8.0, 1.4, 0.0, 0.0, 0.5, 8.0])
    raise ValueError(f"Unsupported selection-validation model {model!r}.")


def _parameter_points(cfg, model=M3_MODEL):
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    count = int(validation.get("parameter_points", 32))
    design = str(
        validation.get("parameter_design", PRIOR_PARAMETER_DESIGN)
    ).lower()
    if count < 2 or count % 2:
        raise ValueError(
            "selection.validation.parameter_points must be a positive even "
            "number for an antithetic parameter design."
        )
    half_count = count // 2
    power = int(np.ceil(np.log2(half_count)))
    seed = (
        int(
            (cfg.get("selection", {}) or {}).get(
                "random_seed",
                cfg.get("random_seed", 1234),
            )
        )
        + int(validation.get("parameter_seed_offset", 161803))
        + 1009 * list(PARAMETER_NAMES).index(model)
    )
    if design == PILOT_PARAMETER_DESIGN:
        support = load_pilot_support_table(cfg, model)
        evidence_count = int(
            np.count_nonzero(
                support.support_role.astype(str) == EVIDENCE_QUADRATURE_ROLE
            )
        )
        if evidence_count != count:
            raise ValueError(
                f"Pilot support for {model} has {evidence_count} evidence "
                f"quadrature points; expected {count}."
            )
        points = support[
            [f"theta{i}" for i in range(len(parameter_names(model)))]
        ].to_numpy(dtype=float)
        return np.vstack([_model_reference(model), points])
    if design == PRIOR_PARAMETER_DESIGN:
        dimension = len(parameter_names(model))
        cube = qmc.Sobol(
            d=dimension,
            scramble=True,
            seed=seed,
        ).random_base2(power)[:half_count]
        antithetic = np.vstack([cube, 1.0 - cube])
        points = np.asarray(
            [prior_transform(row, model) for row in antithetic],
            dtype=float,
        )
        return np.vstack([_model_reference(model), points])

    raise ValueError(
        "selection.validation.parameter_design must be "
        f"{PILOT_PARAMETER_DESIGN!r} or {PRIOR_PARAMETER_DESIGN!r}; "
        f"received {design!r}."
    )


def _selection_loglike(pool, theta, model, n_resolved):
    return -float(n_resolved) * log_alpha(theta, model, pool)


def _validation_models(cfg):
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    configured = requested_models(cfg)
    if not configured:
        configured = [M3_MODEL]
    models = list(dict.fromkeys(validation.get("models", configured)))
    unknown = sorted(set(models).difference(PARAMETER_NAMES))
    if unknown:
        raise ValueError(f"Unknown selection-validation models: {unknown}.")
    missing = sorted(set(configured).difference(models))
    if missing:
        raise ValueError(
            "Selection validation must include every configured nested model; "
            f"missing {missing}."
        )
    return models


def _controlled_likelihood_view(pool, pdet_column):
    columns = [
        "R_kpc",
        "phi_rad",
        "Z_kpc",
        "logq_Z",
        "selection_parent_index",
        "selection_rqmc_scramble",
    ]
    view = pool[columns].copy()
    view["pdet"] = pool[pdet_column].to_numpy(dtype=float)
    base_total = int(pool.attrs.get("selection_n_total", len(view)))
    base_stable = float(
        (pool.attrs.get("selection_base_stable_sum", {}) or {}).get(
            pdet_column,
            0.0,
        )
    )
    active = selection_active_parent_rows(
        view.selection_parent_index.to_numpy(dtype=np.int64),
        view.pdet.to_numpy(dtype=float),
    )
    parent = view.selection_parent_index.to_numpy(dtype=np.int64)
    active_parent_count = len(np.unique(parent[active]))
    manifest = pool.attrs.get("selection_dataset_manifest", {}) or {}
    total_parent_count = int(
        manifest.get("parent_count", len(np.unique(parent)))
    )
    stable_sum = base_stable + float(
        np.sum(view.pdet.to_numpy(dtype=float)[~active])
    )
    compact = view.loc[active].reset_index(drop=True)
    compact.attrs["selection_n_total"] = base_total
    compact.attrs["selection_stable_sum"] = stable_sum
    compact.attrs["selection_active_fraction"] = (
        float(np.count_nonzero(active) / base_total)
        if base_total
        else 0.0
    )
    compact.attrs["selection_active_parent_fraction"] = (
        float(active_parent_count / total_parent_count)
        if total_parent_count
        else 0.0
    )
    return compact


def _selection_node_half(pool, mask):
    """Return one nested node half with matching compact normalization.

    A partitioned selection dataset stores only parents whose hard detection
    decision changes across nodes.  Counts and stable-parent sums for the
    omitted rows live in ``DataFrame.attrs``.  Pandas preserves those attrs
    when rows are sliced, so a naive half-node slice incorrectly retains the
    full-dataset normalization and stable sum.  The nested first/complement
    designs contain exactly half of the nodes in every scramble; rescale all
    compact metadata at the same time as the rows.
    """
    keep = np.asarray(mask, dtype=bool)
    if keep.ndim != 1 or len(keep) != len(pool):
        raise ValueError("Selection node-half mask must match the pool rows.")
    subset = pool.loc[keep].reset_index(drop=True)
    subset.attrs = dict(pool.attrs)
    if not bool(pool.attrs.get("selection_dataset", False)):
        return subset

    total_by_scramble = {
        int(key): int(value)
        for key, value in (
            pool.attrs.get("selection_n_total_by_scramble", {}) or {}
        ).items()
    }
    if not total_by_scramble or any(value % 2 for value in total_by_scramble.values()):
        raise ValueError(
            "Compact node doubling requires an even stored row count in every "
            "RQMC scramble."
        )
    half_total_by_scramble = {
        key: value // 2 for key, value in total_by_scramble.items()
    }
    subset.attrs["selection_n_total_by_scramble"] = half_total_by_scramble
    subset.attrs["selection_n_total"] = int(
        sum(half_total_by_scramble.values())
    )

    stable_by_scramble = (
        pool.attrs.get("selection_base_stable_sum_by_scramble", {}) or {}
    )
    base_stable = pool.attrs.get("selection_base_stable_sum", {}) or {}
    if set(stable_by_scramble) != set(base_stable):
        raise ValueError(
            "Compact node doubling requires matching global and per-scramble "
            "stable-parent sums."
        )
    half_stable_by_scramble = {}
    half_stable = {}
    expected_scrambles = set(half_total_by_scramble)
    for name, values in stable_by_scramble.items():
        normalized = {int(key): float(value) for key, value in values.items()}
        if set(normalized) != expected_scrambles:
            raise ValueError(
                f"Stable-parent sums for {name!r} do not cover every scramble."
            )
        half_values = {key: 0.5 * value for key, value in normalized.items()}
        half_stable_by_scramble[name] = half_values
        half_stable[name] = float(sum(half_values.values()))
        if not np.isclose(
            half_stable[name],
            0.5 * float(base_stable[name]),
            rtol=0.0,
            atol=1.0e-10,
        ):
            raise ValueError(
                f"Global and per-scramble stable-parent sums disagree for {name!r}."
            )
    subset.attrs["selection_base_stable_sum"] = half_stable
    subset.attrs[
        "selection_base_stable_sum_by_scramble"
    ] = half_stable_by_scramble
    return subset


def _without_scramble(pool, scramble):
    """Remove one scientific RQMC replicate without losing dataset totals."""
    scramble = int(scramble)
    keep = (
        pool.selection_rqmc_scramble.to_numpy(dtype=int) != scramble
    )
    subset = pool.loc[keep].reset_index(drop=True)
    subset.attrs = dict(pool.attrs)
    if bool(pool.attrs.get("selection_dataset", False)):
        total_by_scramble = dict(
            pool.attrs.get("selection_n_total_by_scramble", {}) or {}
        )
        subset.attrs["selection_n_total"] = int(
            pool.attrs["selection_n_total"]
        ) - int(total_by_scramble.pop(scramble, 0))
        subset.attrs["selection_n_total_by_scramble"] = total_by_scramble
        stable = {
            name: float(value)
            for name, value in (
                pool.attrs.get("selection_base_stable_sum", {}) or {}
            ).items()
        }
        stable_by_scramble = {}
        for name, values in (
            pool.attrs.get(
                "selection_base_stable_sum_by_scramble",
                {},
            )
            or {}
        ).items():
            remaining = {
                int(key): float(value)
                for key, value in values.items()
                if int(key) != scramble
            }
            stable[name] = stable.get(name, 0.0) - float(
                values.get(scramble, values.get(str(scramble), 0.0))
            )
            stable_by_scramble[name] = remaining
        subset.attrs["selection_base_stable_sum"] = stable
        subset.attrs[
            "selection_base_stable_sum_by_scramble"
        ] = stable_by_scramble
    return subset


def _active_fractions(view):
    return (
        float(view.attrs["selection_active_fraction"]),
        float(view.attrs["selection_active_parent_fraction"]),
    )


def _cross_model_gate_metrics(table, delete_one_values, critical_value):
    """Return worst pairwise numerical error across evidence-support rows."""
    if len(table) < 2:
        raise ValueError("Cross-model selection validation requires at least two rows.")
    rows = table.reset_index(drop=True)
    replicates = np.asarray(delete_one_values, dtype=float)
    if replicates.shape[0] != len(rows) or replicates.ndim != 2:
        raise ValueError("Delete-one selection values do not match validation rows.")

    def range_metric(column):
        values = rows[column].to_numpy(dtype=float)
        low = int(np.argmin(values))
        high = int(np.argmax(values))
        return float(values[high] - values[low]), low, high

    low_error = (
        rows.selection_loglike_low.to_numpy(dtype=float)
        - rows.selection_loglike_full.to_numpy(dtype=float)
    )
    high_error = (
        rows.selection_loglike_high.to_numpy(dtype=float)
        - rows.selection_loglike_full.to_numpy(dtype=float)
    )
    time_error = (
        rows.selection_loglike_time_coarse.to_numpy(dtype=float)
        - rows.selection_loglike_full.to_numpy(dtype=float)
    )
    rows = rows.assign(
        _node_low_error=low_error,
        _node_high_error=high_error,
        _time_error=time_error,
    )
    low_value, low_i, low_j = range_metric("_node_low_error")
    high_value, high_i, high_j = range_metric("_node_high_error")
    if high_value > low_value:
        node_value, node_i, node_j = high_value, high_i, high_j
        node_axis = "complement_half_minus_full"
    else:
        node_value, node_i, node_j = low_value, low_i, low_j
        node_axis = "first_half_minus_full"
    time_value, time_i, time_j = range_metric("_time_error")

    centred = replicates - np.mean(replicates, axis=1, keepdims=True)
    gram = centred @ centred.T
    diagonal = np.diag(gram)
    squared = np.maximum(
        diagonal[:, None] + diagonal[None, :] - 2.0 * gram,
        0.0,
    )
    squared *= (replicates.shape[1] - 1.0) / replicates.shape[1]
    np.fill_diagonal(squared, -np.inf)
    rqmc_i, rqmc_j = np.unravel_index(int(np.argmax(squared)), squared.shape)
    rqmc_value = float(critical_value * np.sqrt(squared[rqmc_i, rqmc_j]))

    def pair(left, right, value, **extra):
        return {
            "left_model": str(rows.iloc[left].model),
            "left_point_index": int(rows.iloc[left].point_index),
            "right_model": str(rows.iloc[right].model),
            "right_point_index": int(rows.iloc[right].point_index),
            "value": float(value),
            **extra,
        }

    return {
        "max_node_doubling_absolute_shift": float(node_value),
        "max_time_grid_absolute_shift": float(time_value),
        "max_rqmc_95_halfwidth": float(rqmc_value),
        "worst_cases": {
            "node_doubling_absolute_shift": pair(
                node_i,
                node_j,
                node_value,
                node_axis=node_axis,
            ),
            "time_grid_absolute_shift": pair(time_i, time_j, time_value),
            "rqmc_95_halfwidth": pair(rqmc_i, rqmc_j, rqmc_value),
        },
    }


def _normalized_logsumexp(values, masses):
    values = np.asarray(values, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if values.ndim != 1 or masses.shape != values.shape:
        raise ValueError("Evidence values and quadrature masses must be matching vectors.")
    if (
        not np.all(np.isfinite(values))
        or not np.all(np.isfinite(masses))
        or np.any(masses <= 0.0)
    ):
        raise ValueError("Evidence quadrature requires finite values and positive masses.")
    return float(logsumexp(np.log(masses) + values) - np.log(np.sum(masses)))


def _evidence_integrated_cross_model_gate_metrics(
    table,
    delete_one_values,
    critical_value,
    *,
    resolution_tolerance,
    rqmc_tolerance,
    support_tolerance,
    min_ess_fraction,
    time_grid_tolerance=None,
):
    """Propagate selection variants through each model evidence before gating.

    The pilot samples represent the event-only posterior.  Equal posterior-mass
    quadrature therefore gives ``Z_with_selection / Z_event_only`` by averaging
    ``exp(selection_loglike)``.  Numerical variants are compared only after this
    integration, which is the quantity entering a Bayes factor.
    """
    if time_grid_tolerance is None:
        time_grid_tolerance = resolution_tolerance
    rows = table.reset_index(drop=True)
    replicates = np.asarray(delete_one_values, dtype=float)
    if replicates.ndim != 2 or replicates.shape[0] != len(rows):
        raise ValueError("Delete-one selection values do not match validation rows.")
    required = {
        "model",
        "support_role",
        "quadrature_mass",
        "quadrature_half",
        "selection_loglike_full",
        "selection_loglike_low",
        "selection_loglike_high",
        "selection_loglike_time_coarse",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"Evidence-integrated validation lacks columns {missing}.")
    evidence = rows.support_role.astype(str) == EVIDENCE_QUADRATURE_ROLE
    evidence_rows = rows.loc[evidence].copy()
    evidence_replicates = replicates[evidence.to_numpy(dtype=bool)]
    models = list(dict.fromkeys(evidence_rows.model.astype(str)))
    if len(models) < 2:
        raise ValueError("Evidence-integrated validation requires at least two models.")

    model_values = {}
    delete_one_by_model = []
    for model in models:
        mask = evidence_rows.model.astype(str).to_numpy() == model
        part = evidence_rows.loc[mask].copy()
        part_replicates = evidence_replicates[mask]
        masses = part.quadrature_mass.to_numpy(dtype=float)
        halves = part.quadrature_half.to_numpy(dtype=int)
        if set(halves) != {0, 1}:
            raise ValueError(f"Evidence support for {model} lacks both half designs.")
        if not np.isclose(masses.sum(), 1.0, rtol=0.0, atol=1.0e-12):
            raise ValueError(f"Evidence quadrature masses for {model} do not sum to one.")

        integrated = {
            name: _normalized_logsumexp(
                part[column].to_numpy(dtype=float),
                masses,
            )
            for name, column in (
                ("full", "selection_loglike_full"),
                ("low", "selection_loglike_low"),
                ("high", "selection_loglike_high"),
                ("time_coarse", "selection_loglike_time_coarse"),
            )
        }
        full_values = part.selection_loglike_full.to_numpy(dtype=float)
        normalized = np.exp(
            np.log(masses)
            + full_values
            - logsumexp(np.log(masses) + full_values)
        )
        ess = float(1.0 / np.sum(normalized**2))
        integrated["selection_reweighted_ess"] = ess
        integrated["selection_reweighted_ess_fraction"] = ess / len(part)
        for half in (0, 1):
            half_mask = halves == half
            integrated[f"support_half_{half}"] = _normalized_logsumexp(
                full_values[half_mask],
                masses[half_mask],
            )
        delete_one = np.asarray(
            [
                _normalized_logsumexp(part_replicates[:, scramble], masses)
                for scramble in range(replicates.shape[1])
            ],
            dtype=float,
        )
        integrated["delete_one"] = delete_one
        model_values[model] = integrated
        delete_one_by_model.append(delete_one)

    pair_rows = []
    pair_delete_one = []
    for left, right in combinations(models, 2):
        left_values = model_values[left]
        right_values = model_values[right]

        def variant_shift(name):
            return float(
                (left_values[name] - left_values["full"])
                - (right_values[name] - right_values["full"])
            )

        node_low = variant_shift("low")
        node_high = variant_shift("high")
        time_shift = variant_shift("time_coarse")
        support_shifts = []
        for half in (0, 1):
            support_shifts.append(
                float(
                    (
                        left_values[f"support_half_{half}"]
                        - right_values[f"support_half_{half}"]
                    )
                    - (left_values["full"] - right_values["full"])
                )
            )
        delete_one_bayes = np.asarray(
            left_values["delete_one"] - right_values["delete_one"],
            dtype=float,
        )
        delete_one_mean = float(np.mean(delete_one_bayes))
        jackknife_se = float(
            np.sqrt(
                (replicates.shape[1] - 1.0)
                / replicates.shape[1]
                * np.sum((delete_one_bayes - delete_one_mean) ** 2)
            )
        )
        rqmc_halfwidth = float(critical_value * jackknife_se)
        max_node = max(abs(node_low), abs(node_high))
        max_support = max(map(abs, support_shifts))
        pair_rows.append(
            {
                "left_model": left,
                "right_model": right,
                "node_first_half_logB_shift": node_low,
                "node_complement_half_logB_shift": node_high,
                "max_node_doubling_absolute_logB_shift": max_node,
                "time_grid_logB_shift": time_shift,
                "time_grid_absolute_logB_shift": abs(time_shift),
                "rqmc_jackknife_se_logB": jackknife_se,
                "rqmc_95_halfwidth_logB": rqmc_halfwidth,
                "support_half_0_logB_shift": support_shifts[0],
                "support_half_1_logB_shift": support_shifts[1],
                "max_support_quadrature_absolute_logB_shift": max_support,
                "node_doubling_pass": max_node <= resolution_tolerance,
                "time_grid_pass": abs(time_shift) <= time_grid_tolerance,
                "rqmc_uncertainty_pass": rqmc_halfwidth <= rqmc_tolerance,
                "support_quadrature_pass": max_support <= support_tolerance,
            }
        )
        pair_delete_one.append(delete_one_bayes)
    pair_table = pd.DataFrame(pair_rows)
    for column in (
        "node_doubling_pass",
        "time_grid_pass",
        "rqmc_uncertainty_pass",
        "support_quadrature_pass",
    ):
        pair_table[column] = pair_table[column].astype(bool)
    pair_table["all_pair_gates_pass"] = pair_table[
        [
            "node_doubling_pass",
            "time_grid_pass",
            "rqmc_uncertainty_pass",
            "support_quadrature_pass",
        ]
    ].all(axis=1)

    ess_table = pd.DataFrame(
        [
            {
                "model": model,
                "selection_log_evidence_correction_full": model_values[model][
                    "full"
                ],
                "selection_log_evidence_correction_node_first_half": (
                    model_values[model]["low"]
                ),
                "selection_log_evidence_correction_node_complement_half": (
                    model_values[model]["high"]
                ),
                "selection_log_evidence_correction_time_coarse": (
                    model_values[model]["time_coarse"]
                ),
                "selection_log_evidence_correction_support_half_0": (
                    model_values[model]["support_half_0"]
                ),
                "selection_log_evidence_correction_support_half_1": (
                    model_values[model]["support_half_1"]
                ),
                "selection_reweighted_ess": model_values[model][
                    "selection_reweighted_ess"
                ],
                "evidence_quadrature_points": int(
                    np.count_nonzero(evidence_rows.model.astype(str) == model)
                ),
                "selection_reweighted_ess_fraction": model_values[model][
                    "selection_reweighted_ess_fraction"
                ],
                "minimum_required_ess_fraction": min_ess_fraction,
                "selection_overlap_pass": model_values[model][
                    "selection_reweighted_ess_fraction"
                ]
                >= min_ess_fraction,
            }
            for model in models
        ]
    )

    metric_columns = {
        "max_node_doubling_absolute_shift": (
            "max_node_doubling_absolute_logB_shift"
        ),
        "max_time_grid_absolute_shift": "time_grid_absolute_logB_shift",
        "max_rqmc_95_halfwidth": "rqmc_95_halfwidth_logB",
        "max_support_quadrature_absolute_shift": (
            "max_support_quadrature_absolute_logB_shift"
        ),
    }
    maxima = {}
    worst_cases = {}
    for output_name, column in metric_columns.items():
        index = int(pair_table[column].idxmax())
        worst = pair_table.loc[index]
        maxima[output_name] = float(worst[column])
        worst_cases[output_name] = {
            "left_model": str(worst.left_model),
            "right_model": str(worst.right_model),
            "value": float(worst[column]),
        }

    replicate_payload = {
        "models": np.asarray(models, dtype="U64"),
        "model_delete_one_log_evidence_correction": np.vstack(
            delete_one_by_model
        ),
        "pair_left_model": pair_table.left_model.to_numpy(dtype="U64"),
        "pair_right_model": pair_table.right_model.to_numpy(dtype="U64"),
        "pair_delete_one_log_bayes_correction": np.vstack(pair_delete_one),
    }
    return {
        **maxima,
        "worst_cases": worst_cases,
        "pair_table": pair_table,
        "ess_table": ess_table,
        "replicate_payload": replicate_payload,
        "node_doubling_pass": bool(pair_table.node_doubling_pass.all()),
        "time_grid_pass": bool(pair_table.time_grid_pass.all()),
        "rqmc_uncertainty_pass": bool(pair_table.rqmc_uncertainty_pass.all()),
        "support_quadrature_pass": bool(
            pair_table.support_quadrature_pass.all()
        ),
        "selection_overlap_pass": bool(ess_table.selection_overlap_pass.all()),
    }


def _cross_model_rqmc_halfwidth(table, delete_one_values, critical_value):
    rows = table.reset_index(drop=True)
    replicates = np.asarray(delete_one_values, dtype=float)
    if (
        len(rows) < 2
        or replicates.ndim != 2
        or replicates.shape[0] != len(rows)
    ):
        raise ValueError(
            "Cross-model RQMC validation requires at least two matched rows."
        )
    centred = replicates - np.mean(replicates, axis=1, keepdims=True)
    gram = centred @ centred.T
    diagonal = np.diag(gram)
    squared = np.maximum(
        diagonal[:, None] + diagonal[None, :] - 2.0 * gram,
        0.0,
    )
    squared *= (replicates.shape[1] - 1.0) / replicates.shape[1]
    np.fill_diagonal(squared, -np.inf)
    left, right = np.unravel_index(int(np.argmax(squared)), squared.shape)
    value = float(critical_value * np.sqrt(squared[left, right]))
    return value, {
        "left_model": str(rows.iloc[left].model),
        "left_point_index": int(rows.iloc[left].point_index),
        "right_model": str(rows.iloc[right].model),
        "right_point_index": int(rows.iloc[right].point_index),
        "value": value,
    }


def _native_posterior_shape_gate_metrics(
    table,
    delete_one_values,
    critical_value,
    *,
    resolution_tolerance,
    rqmc_tolerance,
    time_grid_tolerance=None,
):
    """Validate native posterior shape after removing common-mode error.

    The native catalogue has no injected parameter vector.  Its former static
    reference was far outside the pilot posterior and converted a harmless,
    parameter-independent selection offset into a large apparent recovery
    error.  For a single-model parameter posterior, any common additive shift
    in the selection log likelihood cancels on normalization.  The binding
    diagnostic must therefore measure only variation across posterior support.

    Common modes are computed with the target-posterior masses of the formal
    evidence-quadrature points. Event-only support is importance reweighted;
    selection-aware support is used directly so selection is never counted
    twice. Marginal 0.5/99.5-percent shape points remain in the output table as
    non-binding tail diagnostics.
    """
    if time_grid_tolerance is None:
        time_grid_tolerance = resolution_tolerance
    rows = table.reset_index(drop=True).copy()
    replicates = np.asarray(delete_one_values, dtype=float)
    if replicates.ndim != 2 or replicates.shape[0] != len(rows):
        raise ValueError(
            "Native delete-one selection values do not match validation rows."
        )
    row_models = set(rows.model.astype(str))
    if len(row_models) != 1 or not row_models.issubset(NATIVE_RECOVERY_MODELS):
        raise ValueError(
            "The native posterior-shape gate requires exactly one allowed "
            "native recovery model, not a cross-model evidence comparison."
        )
    required = {
        "support_role",
        "quadrature_mass",
        "selection_loglike_full",
        "selection_loglike_low",
        "selection_loglike_high",
        "selection_loglike_time_coarse",
        "pilot_selection_used_in_likelihood",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(
            f"Native posterior-shape validation lacks columns {missing}."
        )

    binding = (
        rows.support_role.astype(str).to_numpy() == EVIDENCE_QUADRATURE_ROLE
    )
    if np.count_nonzero(binding) < 4:
        raise ValueError(
            "Native posterior-shape validation requires at least four "
            "evidence-quadrature points."
        )
    masses = rows.loc[binding, "quadrature_mass"].to_numpy(dtype=float)
    if (
        not np.all(np.isfinite(masses))
        or np.any(masses <= 0.0)
        or not np.isclose(masses.sum(), 1.0, rtol=0.0, atol=1.0e-12)
    ):
        raise ValueError(
            "Native evidence-quadrature masses must be finite, positive, "
            "and sum to one."
        )
    pilot_selection_flags = rows.loc[
        binding, "pilot_selection_used_in_likelihood"
    ].to_numpy(dtype=bool)
    if not np.all(pilot_selection_flags == pilot_selection_flags[0]):
        raise ValueError(
            "Native support mixes event-only and selection-aware pilot rows."
        )
    pilot_selection_used = bool(pilot_selection_flags[0])
    full = rows.selection_loglike_full.to_numpy(dtype=float)
    if pilot_selection_used:
        # The quadrature masses already approximate the selection-corrected
        # posterior. Applying exp(selection_loglike_full) here again would
        # double count the selection normalization.
        posterior_weights = masses.copy()
        overlap_mode = "selection_aware_pilot_no_reweighting"
    else:
        log_weights = np.log(masses) + full[binding]
        posterior_weights = np.exp(log_weights - logsumexp(log_weights))
        overlap_mode = "event_only_pilot_importance_reweighted"
    posterior_ess = float(1.0 / np.sum(posterior_weights**2))

    def centred_error(column):
        error = rows[column].to_numpy(dtype=float) - full
        common = float(np.sum(posterior_weights * error[binding]))
        return error - common, common

    low, low_common = centred_error("selection_loglike_low")
    high, high_common = centred_error("selection_loglike_high")
    time, time_common = centred_error("selection_loglike_time_coarse")
    node = np.maximum(np.abs(low), np.abs(high))

    # Each delete-one-scramble realization receives its own posterior-weighted
    # centering.  This removes only a parameter-independent normalization and
    # preserves every scramble-dependent distortion of the posterior shape.
    replicate_common = posterior_weights @ replicates[binding]
    centred_replicates = replicates - replicate_common[None, :]
    replicate_mean = np.mean(centred_replicates, axis=1)
    jackknife_se = np.sqrt(
        (replicates.shape[1] - 1.0)
        / replicates.shape[1]
        * np.sum(
            (centred_replicates - replicate_mean[:, None]) ** 2,
            axis=1,
        )
    )
    rqmc_halfwidth = float(critical_value) * jackknife_se

    rows["native_shape_gate_binding"] = binding
    rows["native_selection_posterior_weight"] = 0.0
    rows.loc[binding, "native_selection_posterior_weight"] = posterior_weights
    rows["native_node_low_common_mode_removed_shift"] = low
    rows["native_node_high_common_mode_removed_shift"] = high
    rows["native_node_common_mode_removed_absolute_shift"] = node
    rows["native_time_common_mode_removed_shift"] = time
    rows["native_time_common_mode_removed_absolute_shift"] = np.abs(time)
    rows["native_rqmc_common_mode_removed_jackknife_se"] = jackknife_se
    rows["native_rqmc_common_mode_removed_95_halfwidth"] = rqmc_halfwidth

    binding_rows = rows.loc[binding]

    def worst(column):
        index = int(binding_rows[column].idxmax())
        row = rows.loc[index]
        return {
            "model": str(row.model),
            "point_index": int(row.point_index),
            "value": float(row[column]),
        }

    node_max = float(
        binding_rows.native_node_common_mode_removed_absolute_shift.max()
    )
    time_max = float(
        binding_rows.native_time_common_mode_removed_absolute_shift.max()
    )
    rqmc_max = float(
        binding_rows.native_rqmc_common_mode_removed_95_halfwidth.max()
    )
    return {
        "table": rows,
        "max_node_doubling_absolute_shift": node_max,
        "max_time_grid_absolute_shift": time_max,
        "max_rqmc_95_halfwidth": rqmc_max,
        "node_doubling_pass": node_max <= resolution_tolerance,
        "time_grid_pass": time_max <= time_grid_tolerance,
        "rqmc_uncertainty_pass": rqmc_max <= rqmc_tolerance,
        "worst_cases": {
            "node_doubling_absolute_shift": worst(
                "native_node_common_mode_removed_absolute_shift"
            ),
            "time_grid_absolute_shift": worst(
                "native_time_common_mode_removed_absolute_shift"
            ),
            "rqmc_95_halfwidth": worst(
                "native_rqmc_common_mode_removed_95_halfwidth"
            ),
        },
        "common_modes": {
            "node_first_half_minus_full": low_common,
            "node_complement_half_minus_full": high_common,
            "time_coarse_minus_full": time_common,
        },
        "posterior_reweighted_ess": posterior_ess,
        "posterior_reweighted_ess_fraction": posterior_ess
        / float(np.count_nonzero(binding)),
        "pilot_selection_used_in_likelihood": pilot_selection_used,
        "selection_overlap_mode": overlap_mode,
        "binding_points": int(np.count_nonzero(binding)),
        "tail_diagnostic_points": int(np.count_nonzero(~binding)),
        "replicate_payload": {
            "point_index": rows.point_index.to_numpy(dtype=int),
            "support_role": rows.support_role.astype(str).to_numpy(dtype="U32"),
            "shape_gate_binding": binding,
            "posterior_weight": rows.native_selection_posterior_weight.to_numpy(
                dtype=float
            ),
            "delete_one_loglike_common_mode": np.asarray(
                replicate_common,
                dtype=float,
            ),
            "delete_one_loglike_common_mode_removed": centred_replicates,
        },
    }


def run_selection_convergence(pool, detected, cfg, outdir):
    """Audit nested node doubling, time resolution and independent RQMC shifts.

    Controlled-model errors are evaluated in the evidence quantity required by
    their declared comparison.  The native single-model recovery instead gates
    posterior-shape variation after removing the parameter-independent common
    mode; its static reference and marginal-tail values remain non-binding
    diagnostics.  Formal validation covers the configured deterministic
    parameter design for every requested nested model.
    """
    _archive_previous_validation(outdir)
    if hasattr(pool, "compact_likelihood_frame"):
        pool = pool.compact_likelihood_frame()
    audits = selection_resolution_audits(cfg)
    node_enabled = audits["node_doubling_enabled"]
    time_enabled = audits["time_grid_enabled"]
    if node_enabled != time_enabled:
        raise ValueError(
            "The current selection validator requires node-doubling and "
            "time-grid resolution audits to be enabled together."
        )
    if not node_enabled:
        raise ValueError(
            "Formal selection validation requires both node-doubling and "
            "time-grid resolution audits; deferred provisional validation "
            "has been removed."
        )
    required = {
        "selection_rqmc_scramble",
        "selection_rqmc_node_within_scramble",
        "selection_parent_index",
        "selection_nodes_per_parent",
        "selection_scramble_count",
        "selection_proposal_version",
        "selection_rqmc_method",
        "selection_carrier_phase_average",
        "selection_full_config_fingerprint",
        "selection_coarse_config_fingerprint",
        "pdet_time_coarse",
        "selection_time_samples_coarse",
        "selection_time_samples_full",
    }
    missing = sorted(required.difference(pool.columns))
    if missing:
        raise ValueError(f"Selection convergence requires RQMC columns {missing}.")
    versions = {
        str(value)
        for value in pd.unique(pool.selection_proposal_version.dropna())
    }
    if versions != {SELECTION_POOL_VERSION}:
        raise ValueError(f"Selection pool version is stale: {sorted(versions)}.")
    rqmc_methods = {
        str(value)
        for value in pd.unique(pool.selection_rqmc_method.dropna())
    }
    if rqmc_methods != {SELECTION_RQMC_METHOD}:
        raise ValueError(
            f"Selection pool RQMC method is stale: {sorted(rqmc_methods)}."
        )
    phase_methods = {
        str(value)
        for value in pd.unique(pool.selection_carrier_phase_average.dropna())
    }
    if phase_methods != {CARRIER_PHASE_AVERAGE_METHOD}:
        raise ValueError(
            "Selection pool does not use the analytic carrier-phase average."
        )
    expected_fingerprint = selection_config_fingerprint(cfg)
    expected_full_fingerprint = selection_full_config_fingerprint(cfg)
    if {
        str(value)
        for value in pd.unique(pool.selection_full_config_fingerprint.dropna())
    } != {
        expected_full_fingerprint
    }:
        raise ValueError("Selection pool/full-Fisher fingerprints disagree.")
    expected_coarse_fingerprint = selection_coarse_config_fingerprint(cfg)
    if {
        str(value)
        for value in pd.unique(pool.selection_coarse_config_fingerprint.dropna())
    } != {
        expected_coarse_fingerprint
    }:
        raise ValueError("Selection pool/coarse-Fisher fingerprints disagree.")

    pool_rows_before_domain = int(
        pool.attrs.get("selection_n_total", len(pool))
    )
    detected_rows_before_domain = int(len(detected))
    if not bool(pool.attrs.get("selection_dataset", False)):
        pool = restrict_radial_analysis(pool, cfg, population="selection")
    detected = restrict_radial_analysis(detected, cfg, population="detected")
    if len(pool) == 0 or len(detected) == 0:
        raise ValueError("The configured radial analysis domain removed all selection or detected rows.")

    nodes_per_parent_values = pool.selection_nodes_per_parent.astype(int).unique()
    scramble_values = pool.selection_scramble_count.astype(int).unique()
    if len(nodes_per_parent_values) != 1 or len(scramble_values) != 1:
        raise ValueError("Selection pool mixes RQMC designs.")
    nodes_per_parent = int(nodes_per_parent_values[0])
    scrambles = int(scramble_values[0])
    nodes_per_scramble = nodes_per_parent // scrambles
    if scrambles < 4:
        raise ValueError(
            "RQMC uncertainty validation requires at least four independent "
            "parent-shift replicates."
        )
    if nodes_per_scramble < 2 or nodes_per_scramble & (nodes_per_scramble - 1):
        raise ValueError(
            "Nested node doubling requires a power-of-two node count of at "
            "least two within every scramble."
        )
    low_nodes_per_scramble = nodes_per_scramble // 2
    node_index = pool.selection_rqmc_node_within_scramble.to_numpy(dtype=int)
    low_mask = node_index < low_nodes_per_scramble
    high_mask = ~low_mask
    likelihood_pool = _controlled_likelihood_view(pool, "pdet")
    low = _controlled_likelihood_view(
        _selection_node_half(pool, low_mask),
        "pdet",
    )
    high = _controlled_likelihood_view(
        _selection_node_half(pool, high_mask),
        "pdet",
    )
    coarse = _controlled_likelihood_view(pool, "pdet_time_coarse")

    quality = information_quality_mask(detected, cfg, require_columns=True)
    n_resolved = int(np.count_nonzero(quality))
    if n_resolved < 1:
        raise ValueError("Selection convergence requires at least one quality-selected source.")

    delete_one = [
        _controlled_likelihood_view(
            _without_scramble(pool, scramble),
            "pdet",
        )
        for scramble in range(scrambles)
    ]
    rqmc_critical_value = float(student_t.ppf(0.975, df=scrambles - 1))
    rows = []
    delete_one_selection_values = []
    models = _validation_models(cfg)
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    parameter_design = str(
        validation.get("parameter_design", PRIOR_PARAMETER_DESIGN)
    ).lower()
    if (
        inference_case(cfg) == "native"
        and parameter_design == PILOT_PARAMETER_DESIGN
    ):
        native_support = load_pilot_support_table(
            cfg, models[0]
        )
        if not bool(
            native_support.pilot_selection_used_in_likelihood.astype(bool).all()
        ):
            raise RuntimeError(
                "Native posterior-shape validation requires a selection-aware "
                "pilot support. The current event-only pilot has inadequate "
                "selection overlap; run the native selection-pilot continuation "
                "before selection_validate."
            )
    for model in models:
        points = _parameter_points(cfg, model)
        if parameter_design == PILOT_PARAMETER_DESIGN:
            support = load_pilot_support_table(cfg, model)
            point_metadata = [
                {
                    "support_role": "reference",
                    "quadrature_mass": 0.0,
                    "quadrature_half": -1,
                    "evidence_index": -1,
                    "shape_diagnostic": "",
                }
            ] + support[
                [
                    "support_role",
                    "quadrature_mass",
                    "quadrature_half",
                    "evidence_index",
                    "shape_diagnostic",
                    "pilot_selection_used_in_likelihood",
                ]
            ].to_dict("records")
        else:
            point_metadata = [
                {
                    "support_role": (
                        "reference" if index == 0 else "pointwise_diagnostic"
                    ),
                    "quadrature_mass": 0.0,
                    "quadrature_half": -1,
                    "evidence_index": -1,
                    "shape_diagnostic": "",
                    "pilot_selection_used_in_likelihood": False,
                }
                for index in range(len(points))
            ]
        if len(points) != len(point_metadata):
            raise ValueError(f"Selection support metadata is misaligned for {model}.")
        reference = points[0]
        full_reference = log_alpha(reference, model, likelihood_pool)
        low_reference = log_alpha(reference, model, low)
        high_reference = log_alpha(reference, model, high)
        coarse_reference = log_alpha(reference, model, coarse)
        delete_one_references = [
            log_alpha(reference, model, replicate) for replicate in delete_one
        ]
        names = parameter_names(model)
        for point_index, (theta, metadata) in enumerate(
            zip(points, point_metadata)
        ):
            full_value = _selection_loglike(
                likelihood_pool, theta, model, n_resolved
            )
            low_value = _selection_loglike(low, theta, model, n_resolved)
            high_value = _selection_loglike(high, theta, model, n_resolved)
            coarse_value = _selection_loglike(coarse, theta, model, n_resolved)
            full_contrast = full_value + n_resolved * full_reference
            low_contrast = low_value + n_resolved * low_reference
            high_contrast = high_value + n_resolved * high_reference
            coarse_contrast = coarse_value + n_resolved * coarse_reference
            delete_one_values = np.asarray(
                [
                    _selection_loglike(
                        replicate,
                        theta,
                        model,
                        n_resolved,
                    )
                    for replicate in delete_one
                ],
                dtype=float,
            )
            delete_one_contrasts = np.asarray(
                delete_one_values
                + n_resolved * np.asarray(delete_one_references, dtype=float),
            )
            delete_one_mean = float(np.mean(delete_one_contrasts))
            jackknife_se = float(
                np.sqrt(
                    (scrambles - 1.0)
                    / scrambles
                    * np.sum((delete_one_contrasts - delete_one_mean) ** 2)
                )
            )
            rqmc_halfwidth = rqmc_critical_value * jackknife_se
            rows.append(
                {
                    "model": model,
                    "point_index": point_index,
                    "is_reference": point_index == 0,
                    **metadata,
                    "parameter_names": ",".join(names),
                    **{
                        f"theta{i}": float(value)
                        for i, value in enumerate(theta)
                    },
                    "low_nodes_per_parent": (
                        scrambles * low_nodes_per_scramble
                    ),
                    "full_nodes_per_parent": nodes_per_parent,
                    "n_resolved": n_resolved,
                    "selection_contrast_low": low_contrast,
                    "selection_contrast_high": high_contrast,
                    "selection_contrast_full": full_contrast,
                    "selection_contrast_time_coarse": coarse_contrast,
                    "selection_loglike_low": low_value,
                    "selection_loglike_high": high_value,
                    "selection_loglike_full": full_value,
                    "selection_loglike_time_coarse": coarse_value,
                    "node_doubling_low_absolute_shift": abs(
                        full_contrast - low_contrast
                    ),
                    "node_doubling_high_absolute_shift": abs(
                        full_contrast - high_contrast
                    ),
                    "node_doubling_absolute_shift": max(
                        abs(full_contrast - low_contrast),
                        abs(full_contrast - high_contrast),
                    ),
                    "time_grid_absolute_shift": abs(
                        full_contrast - coarse_contrast
                    ),
                    "rqmc_jackknife_se": jackknife_se,
                    "rqmc_95_halfwidth": rqmc_halfwidth,
                }
            )
            delete_one_selection_values.append(delete_one_values)
    table = pd.DataFrame(rows)
    tolerance, rqmc_tolerance = selection_loglike_tolerances(cfg)
    time_grid_tolerance = selection_time_grid_tolerance(cfg)
    tested_mask = ~table.is_reference.to_numpy(dtype=bool)
    tested = table.loc[tested_mask].copy()
    delete_one_matrix = np.vstack(delete_one_selection_values)[tested_mask]
    cross_model_evidence_gate = len(models) > 1
    support_tolerance, min_ess_fraction = selection_evidence_support_tolerances(
        cfg
    )
    support_quadrature_pass = True
    selection_overlap_pass = True
    evidence_gate_metrics = None
    pointwise_gate_metrics = None
    native_shape_metrics = None
    absolute_precision_pass = None
    absolute_precision_worst_cases = None
    max_absolute_reference_node_shift = None
    max_absolute_reference_time_shift = None
    max_absolute_reference_rqmc_halfwidth = None
    if cross_model_evidence_gate:
        pointwise_gate_metrics = _cross_model_gate_metrics(
            tested, delete_one_matrix, rqmc_critical_value
        )
        if parameter_design == PILOT_PARAMETER_DESIGN:
            evidence_gate_metrics = _evidence_integrated_cross_model_gate_metrics(
                tested,
                delete_one_matrix,
                rqmc_critical_value,
                resolution_tolerance=tolerance,
                time_grid_tolerance=time_grid_tolerance,
                rqmc_tolerance=rqmc_tolerance,
                support_tolerance=support_tolerance,
                min_ess_fraction=min_ess_fraction,
            )
            max_node_shift = evidence_gate_metrics[
                "max_node_doubling_absolute_shift"
            ]
            max_time_shift = evidence_gate_metrics[
                "max_time_grid_absolute_shift"
            ]
            max_rqmc_halfwidth = evidence_gate_metrics[
                "max_rqmc_95_halfwidth"
            ]
            max_support_shift = evidence_gate_metrics[
                "max_support_quadrature_absolute_shift"
            ]
            worst_cases = evidence_gate_metrics["worst_cases"]
            node_pass = evidence_gate_metrics["node_doubling_pass"]
            time_pass = evidence_gate_metrics["time_grid_pass"]
            rqmc_pass = evidence_gate_metrics["rqmc_uncertainty_pass"]
            support_quadrature_pass = evidence_gate_metrics[
                "support_quadrature_pass"
            ]
            selection_overlap_pass = evidence_gate_metrics[
                "selection_overlap_pass"
            ]
            gate_scope = "posterior_weighted_pairwise_log_evidence_differences"
        else:
            max_node_shift = pointwise_gate_metrics[
                "max_node_doubling_absolute_shift"
            ]
            max_time_shift = pointwise_gate_metrics[
                "max_time_grid_absolute_shift"
            ]
            max_rqmc_halfwidth = pointwise_gate_metrics[
                "max_rqmc_95_halfwidth"
            ]
            max_support_shift = 0.0
            worst_cases = pointwise_gate_metrics["worst_cases"]
            node_pass = max_node_shift <= tolerance
            time_pass = max_time_shift <= time_grid_tolerance
            rqmc_pass = max_rqmc_halfwidth <= rqmc_tolerance
            gate_scope = "all_pairwise_cross_model_evidence_support_differences"
        tested["node_doubling_pass"] = node_pass
        tested["time_grid_pass"] = time_pass
        tested["rqmc_uncertainty_pass"] = rqmc_pass
    elif (
        inference_case(cfg) == "native"
        and parameter_design == PILOT_PARAMETER_DESIGN
    ):
        # The native catalogue has no injected theta.  Its static reporting
        # reference is intentionally retained below for provenance, but is not
        # a valid normalization anchor for parameter-recovery convergence.
        # Gate only common-mode-removed variation across posterior support.
        native_shape_metrics = _native_posterior_shape_gate_metrics(
            tested,
            delete_one_matrix,
            rqmc_critical_value,
            resolution_tolerance=tolerance,
            time_grid_tolerance=time_grid_tolerance,
            rqmc_tolerance=rqmc_tolerance,
        )
        tested = native_shape_metrics["table"]
        tested["node_doubling_pass"] = (
            tested.native_node_common_mode_removed_absolute_shift <= tolerance
        )
        tested["time_grid_pass"] = (
            tested.native_time_common_mode_removed_absolute_shift
            <= time_grid_tolerance
        )
        tested["rqmc_uncertainty_pass"] = (
            tested.native_rqmc_common_mode_removed_95_halfwidth
            <= rqmc_tolerance
        )
        max_node_shift = native_shape_metrics[
            "max_node_doubling_absolute_shift"
        ]
        max_time_shift = native_shape_metrics[
            "max_time_grid_absolute_shift"
        ]
        max_rqmc_halfwidth = native_shape_metrics[
            "max_rqmc_95_halfwidth"
        ]
        max_support_shift = 0.0
        node_pass = native_shape_metrics["node_doubling_pass"]
        time_pass = native_shape_metrics["time_grid_pass"]
        rqmc_pass = native_shape_metrics["rqmc_uncertainty_pass"]
        selection_overlap_pass = bool(
            native_shape_metrics["posterior_reweighted_ess_fraction"]
            >= min_ess_fraction
        )
        worst_cases = native_shape_metrics["worst_cases"]
        gate_scope = (
            "native_posterior_weighted_common_mode_removed_recovery_shape"
        )

        max_absolute_reference_node_shift = float(
            tested.node_doubling_absolute_shift.max()
        )
        max_absolute_reference_time_shift = float(
            tested.time_grid_absolute_shift.max()
        )
        max_absolute_reference_rqmc_halfwidth = float(
            tested.rqmc_95_halfwidth.max()
        )
        absolute_precision_pass = bool(
            max_absolute_reference_node_shift <= tolerance
            and max_absolute_reference_time_shift <= time_grid_tolerance
            and max_absolute_reference_rqmc_halfwidth <= rqmc_tolerance
        )
        absolute_precision_worst_cases = {}
        for metric in (
            "node_doubling_absolute_shift",
            "time_grid_absolute_shift",
            "rqmc_95_halfwidth",
        ):
            worst = tested.loc[tested[metric].idxmax()]
            absolute_precision_worst_cases[metric] = {
                "model": str(worst.model),
                "point_index": int(worst.point_index),
                "value": float(worst[metric]),
            }
    else:
        tested["node_doubling_pass"] = (
            tested.node_doubling_absolute_shift <= tolerance
        )
        tested["time_grid_pass"] = (
            tested.time_grid_absolute_shift <= time_grid_tolerance
        )
        tested["rqmc_uncertainty_pass"] = (
            tested.rqmc_95_halfwidth <= rqmc_tolerance
        )
        max_node_shift = float(tested.node_doubling_absolute_shift.max())
        max_time_shift = float(tested.time_grid_absolute_shift.max())
        max_rqmc_halfwidth = float(tested.rqmc_95_halfwidth.max())
        max_support_shift = 0.0
        node_pass = bool(tested.node_doubling_pass.all())
        time_pass = bool(tested.time_grid_pass.all())
        rqmc_pass = bool(tested.rqmc_uncertainty_pass.all())
        gate_scope = "within_model_recovery_shape_relative_to_injected_reference"
        worst_cases = {}
        for metric in (
            "node_doubling_absolute_shift",
            "time_grid_absolute_shift",
            "rqmc_95_halfwidth",
        ):
            worst = tested.loc[tested[metric].idxmax()]
            worst_cases[metric] = {
                "model": str(worst.model),
                "point_index": int(worst.point_index),
                "value": float(worst[metric]),
            }
        absolute_precision_pass = bool(node_pass and time_pass and rqmc_pass)
    all_gate_pass = bool(
        node_pass
        and time_pass
        and rqmc_pass
        and support_quadrature_pass
        and selection_overlap_pass
    )
    if absolute_precision_pass is None:
        absolute_precision_pass = all_gate_pass
    tested_output_columns = [
        "model",
        "point_index",
        "node_doubling_pass",
        "time_grid_pass",
        "rqmc_uncertainty_pass",
    ]
    tested_output_columns.extend(
        column
        for column in tested.columns
        if column.startswith("native_") and column not in tested_output_columns
    )
    table = table.merge(
        tested[tested_output_columns],
        on=["model", "point_index"],
        how="left",
    )
    table.loc[
        table.is_reference,
        ["node_doubling_pass", "time_grid_pass", "rqmc_uncertainty_pass"],
    ] = True

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    table_path = outdir / "selection_convergence.csv"
    table.to_csv(table_path, index=False)
    evidence_table_path = None
    evidence_status_path = None
    evidence_replicates_path = None
    evidence_model_table_path = None
    evidence_detail = None
    native_shape_replicates_path = None
    if native_shape_metrics is not None:
        native_shape_replicates_path = (
            outdir / "native_selection_shape_replicates.npz"
        )
        np.savez_compressed(
            native_shape_replicates_path,
            **native_shape_metrics["replicate_payload"],
        )
    if evidence_gate_metrics is not None:
        evidence_table_path = outdir / "selection_evidence_convergence.csv"
        evidence_status_path = outdir / "selection_evidence_convergence.json"
        evidence_replicates_path = outdir / "selection_evidence_replicates.npz"
        evidence_model_table_path = (
            outdir / "selection_model_evidence_corrections.csv"
        )
        evidence_gate_metrics["pair_table"].to_csv(
            evidence_table_path, index=False
        )
        evidence_gate_metrics["ess_table"].to_csv(
            evidence_model_table_path, index=False
        )
        np.savez_compressed(
            evidence_replicates_path,
            **evidence_gate_metrics["replicate_payload"],
        )
        evidence_detail = {
            "selection_error_gate_scope": gate_scope,
            "selection_evidence_gate_version": SELECTION_EVIDENCE_GATE_VERSION,
            "evidence_support_version": EVIDENCE_SUPPORT_VERSION,
            "max_loglike_error": tolerance,
            "max_time_grid_loglike_error": time_grid_tolerance,
            "max_rqmc_loglike_error": rqmc_tolerance,
            "max_support_logevidence_error": support_tolerance,
            "min_selection_reweighted_ess_fraction": min_ess_fraction,
            "max_node_doubling_absolute_shift": max_node_shift,
            "max_time_grid_absolute_shift": max_time_shift,
            "max_rqmc_95_halfwidth": max_rqmc_halfwidth,
            "max_support_quadrature_absolute_shift": max_support_shift,
            "node_doubling_pass": node_pass,
            "time_grid_pass": time_pass,
            "rqmc_uncertainty_pass": rqmc_pass,
            "support_quadrature_pass": support_quadrature_pass,
            "selection_overlap_pass": selection_overlap_pass,
            "absolute_precision_gate_pass": all_gate_pass,
            "model_selection_decision_gate_pass": False,
            "all_selection_gates_pass": all_gate_pass,
            "worst_cases": worst_cases,
            "pairwise_log_evidence_diagnostics": json.loads(
                evidence_gate_metrics["pair_table"].to_json(orient="records")
            ),
            "model_selection_overlap": json.loads(
                evidence_gate_metrics["ess_table"].to_json(orient="records")
            ),
            "pointwise_cross_support_diagnostic": {
                "binding_gate": False,
                "max_node_doubling_absolute_shift": pointwise_gate_metrics[
                    "max_node_doubling_absolute_shift"
                ],
                "max_time_grid_absolute_shift": pointwise_gate_metrics[
                    "max_time_grid_absolute_shift"
                ],
                "max_rqmc_95_halfwidth": pointwise_gate_metrics[
                    "max_rqmc_95_halfwidth"
                ],
                "worst_cases": pointwise_gate_metrics["worst_cases"],
            },
            "replicates": evidence_replicates_path.name,
        }
        evidence_status_path.write_text(
            json.dumps(evidence_detail, indent=2), encoding="utf-8"
        )
    full_active_fraction, full_active_parent_fraction = _active_fractions(
        likelihood_pool
    )
    coarse_active_fraction, coarse_active_parent_fraction = _active_fractions(
        coarse
    )
    model_gate_summary = {}
    for model in models:
        model_rows = tested.loc[tested.model == model]
        if native_shape_metrics is not None:
            reference_shape_pass = all_gate_pass
            reported_node_max = max_node_shift
            reported_time_max = max_time_shift
            reported_rqmc_max = max_rqmc_halfwidth
        else:
            reference_shape_pass = bool(
                (model_rows.node_doubling_absolute_shift <= tolerance).all()
                and (
                    model_rows.time_grid_absolute_shift
                    <= time_grid_tolerance
                ).all()
                and (model_rows.rqmc_95_halfwidth <= rqmc_tolerance).all()
            )
            reported_node_max = float(
                model_rows.node_doubling_absolute_shift.max()
            )
            reported_time_max = float(
                model_rows.time_grid_absolute_shift.max()
            )
            reported_rqmc_max = float(model_rows.rqmc_95_halfwidth.max())
        model_pass = bool(
            all_gate_pass
            if cross_model_evidence_gate
            else reference_shape_pass
        )
        overlap = None
        if evidence_gate_metrics is not None:
            overlap_row = evidence_gate_metrics["ess_table"].loc[
                evidence_gate_metrics["ess_table"].model.astype(str) == model
            ].iloc[0]
            overlap = {
                "evidence_quadrature_points": int(
                    overlap_row.evidence_quadrature_points
                ),
                "selection_reweighted_ess": float(
                    overlap_row.selection_reweighted_ess
                ),
                "selection_reweighted_ess_fraction": float(
                    overlap_row.selection_reweighted_ess_fraction
                ),
                "selection_overlap_pass": bool(
                    overlap_row.selection_overlap_pass
                ),
            }
        elif native_shape_metrics is not None:
            overlap = {
                "evidence_quadrature_points": native_shape_metrics[
                    "binding_points"
                ],
                "selection_reweighted_ess": native_shape_metrics[
                    "posterior_reweighted_ess"
                ],
                "selection_reweighted_ess_fraction": native_shape_metrics[
                    "posterior_reweighted_ess_fraction"
                ],
                "selection_overlap_pass": selection_overlap_pass,
                "selection_overlap_mode": native_shape_metrics[
                    "selection_overlap_mode"
                ],
                "pilot_selection_used_in_likelihood": native_shape_metrics[
                    "pilot_selection_used_in_likelihood"
                ],
            }
        model_gate_summary[model] = {
            "parameter_points_tested": int(len(model_rows)),
            "evidence_quadrature_points_tested": int(
                np.count_nonzero(
                    model_rows.support_role.astype(str)
                    == EVIDENCE_QUADRATURE_ROLE
                )
            ),
            "shape_diagnostic_points_tested": int(
                np.count_nonzero(
                    model_rows.support_role.astype(str) == SHAPE_DIAGNOSTIC_ROLE
                )
            ),
            "max_node_doubling_absolute_shift": reported_node_max,
            "max_time_grid_absolute_shift": reported_time_max,
            "max_rqmc_95_halfwidth": reported_rqmc_max,
            "reference_shape_diagnostic_pass": reference_shape_pass,
            "native_posterior_shape_gate_pass": (
                bool(all_gate_pass)
                if native_shape_metrics is not None
                else None
            ),
            "tail_shape_diagnostics_binding": (
                False if native_shape_metrics is not None else None
            ),
            "max_absolute_reference_node_shift": (
                max_absolute_reference_node_shift
                if native_shape_metrics is not None
                else None
            ),
            "max_absolute_reference_time_shift": (
                max_absolute_reference_time_shift
                if native_shape_metrics is not None
                else None
            ),
            "max_absolute_reference_rqmc_95_halfwidth": (
                max_absolute_reference_rqmc_halfwidth
                if native_shape_metrics is not None
                else None
            ),
            "cross_model_evidence_gate_pass": bool(
                not cross_model_evidence_gate
                or all_gate_pass
            ),
            "all_selection_gates_pass": model_pass,
            **({"selection_overlap": overlap} if overlap is not None else {}),
        }
    passed_models = [
        model
        for model, summary in model_gate_summary.items()
        if summary["all_selection_gates_pass"]
    ]
    references = {
        model: {
            name: float(value)
            for name, value in zip(
                parameter_names(model),
                _model_reference(model),
            )
        }
        for model in models
    }
    status = {
        "selection_pool_version": SELECTION_POOL_VERSION,
        "selection_validation_version": SELECTION_VALIDATION_VERSION,
        "selection_evidence_gate_version": (
            SELECTION_EVIDENCE_GATE_VERSION
            if evidence_gate_metrics is not None
            else None
        ),
        "selection_rqmc_method": SELECTION_RQMC_METHOD,
        "carrier_phase_average": CARRIER_PHASE_AVERAGE_METHOD,
        "selection_config_fingerprint": expected_fingerprint,
        "selection_full_config_fingerprint": expected_full_fingerprint,
        "selection_coarse_config_fingerprint": expected_coarse_fingerprint,
        "nodes_per_parent": nodes_per_parent,
        "low_nodes_per_parent": scrambles * low_nodes_per_scramble,
        "scrambles": scrambles,
        "node_doubling_axis": (
            "nested_first_half_and_complement_within_each_independent_parent_shift"
        ),
        "nodes_per_parent_per_scramble": nodes_per_scramble,
        "low_nodes_per_parent_per_scramble": low_nodes_per_scramble,
        "selection_control_variate_version": SELECTION_CONTROL_VARIATE_VERSION,
        "rqmc_uncertainty_estimator": (
            "posterior_weighted_pairwise_log_evidence_delete_one_scramble_"
            "jackknife_95_halfwidth"
            if evidence_gate_metrics is not None
            else "native_posterior_weighted_common_mode_removed_delete_one_"
            "scramble_jackknife_95_halfwidth"
            if native_shape_metrics is not None
            else "delete_one_scramble_jackknife_95_halfwidth"
        ),
        "rqmc_95_critical_value": rqmc_critical_value,
        "full_control_active_fraction": full_active_fraction,
        "full_control_active_parent_fraction": full_active_parent_fraction,
        "coarse_control_active_fraction": coarse_active_fraction,
        "coarse_control_active_parent_fraction": coarse_active_parent_fraction,
        "parameter_points_tested": int(len(tested)),
        "parameter_design": parameter_design,
        "evidence_support_version": (
            EVIDENCE_SUPPORT_VERSION
            if parameter_design == PILOT_PARAMETER_DESIGN
            else None
        ),
        "selection_error_gate_scope": gate_scope,
        "cross_model_evidence_gate_required": bool(cross_model_evidence_gate),
        "cross_model_evidence_authorized": bool(
            cross_model_evidence_gate and all_gate_pass
        ),
        "pilot_support_fingerprint": (
            pilot_support_fingerprint(cfg, models)
            if parameter_design == PILOT_PARAMETER_DESIGN
            else None
        ),
        "parameter_reference_by_model": references,
        "validation_scope": (
            "configured_models_posterior_weighted_log_evidence"
            if evidence_gate_metrics is not None
            else "configured_models_evidence_posterior_support"
            if parameter_design == PILOT_PARAMETER_DESIGN
            else "configured_models_prior_predictive"
        ),
        "models_tested": models,
        "validated_models": passed_models,
        "model_gate_summary": model_gate_summary,
        "worst_cases": worst_cases,
        "n_resolved": n_resolved,
        "radial_analysis_domain": radial_analysis_domain(cfg),
        "selection_rows_before_radial_domain": pool_rows_before_domain,
        "selection_rows_in_radial_domain": int(
            pool.attrs.get("selection_n_total", len(pool))
        ),
        "detected_rows_before_radial_domain": detected_rows_before_domain,
        "detected_rows_in_radial_domain": int(len(detected)),
        "max_loglike_error": tolerance,
        "max_time_grid_loglike_error": time_grid_tolerance,
        "max_rqmc_loglike_error": rqmc_tolerance,
        "max_support_logevidence_error": support_tolerance,
        "min_selection_reweighted_ess_fraction": min_ess_fraction,
        "max_node_doubling_absolute_shift": max_node_shift,
        "time_samples_coarse": int(pool.selection_time_samples_coarse.iloc[0]),
        "time_samples_full": int(pool.selection_time_samples_full.iloc[0]),
        "pdet_time_grid_mismatch_fraction": float(
            np.mean(
                pool.pdet_time_coarse.to_numpy(dtype=bool)
                != pool.pdet.to_numpy(dtype=bool)
            )
        ),
        "max_time_grid_absolute_shift": max_time_shift,
        "max_rqmc_95_halfwidth": max_rqmc_halfwidth,
        "max_support_quadrature_absolute_shift": max_support_shift,
        "support_quadrature_pass": support_quadrature_pass,
        "selection_overlap_pass": selection_overlap_pass,
        "native_posterior_shape_gate_pass": (
            bool(all_gate_pass) if native_shape_metrics is not None else None
        ),
        "native_posterior_shape_gate_version": (
            NATIVE_POSTERIOR_SHAPE_GATE_VERSION
            if native_shape_metrics is not None
            else None
        ),
        "native_shape_gate_binding_points": (
            native_shape_metrics["binding_points"]
            if native_shape_metrics is not None
            else None
        ),
        "native_tail_diagnostic_points": (
            native_shape_metrics["tail_diagnostic_points"]
            if native_shape_metrics is not None
            else None
        ),
        "native_tail_shape_diagnostics_binding": (
            False if native_shape_metrics is not None else None
        ),
        "native_selection_common_modes": (
            native_shape_metrics["common_modes"]
            if native_shape_metrics is not None
            else None
        ),
        "native_selection_reweighted_ess": (
            native_shape_metrics["posterior_reweighted_ess"]
            if native_shape_metrics is not None
            else None
        ),
        "native_selection_reweighted_ess_fraction": (
            native_shape_metrics["posterior_reweighted_ess_fraction"]
            if native_shape_metrics is not None
            else None
        ),
        "native_selection_overlap_mode": (
            native_shape_metrics["selection_overlap_mode"]
            if native_shape_metrics is not None
            else None
        ),
        "native_pilot_selection_used_in_likelihood": (
            native_shape_metrics["pilot_selection_used_in_likelihood"]
            if native_shape_metrics is not None
            else None
        ),
        "max_absolute_reference_node_shift": (
            max_absolute_reference_node_shift
            if native_shape_metrics is not None
            else None
        ),
        "max_absolute_reference_time_shift": (
            max_absolute_reference_time_shift
            if native_shape_metrics is not None
            else None
        ),
        "max_absolute_reference_rqmc_95_halfwidth": (
            max_absolute_reference_rqmc_halfwidth
            if native_shape_metrics is not None
            else None
        ),
        "absolute_precision_worst_cases": absolute_precision_worst_cases,
        "pointwise_cross_support_diagnostic": (
            evidence_detail["pointwise_cross_support_diagnostic"]
            if evidence_detail is not None
            else None
        ),
        "max_pointwise_cross_support_node_shift": (
            pointwise_gate_metrics["max_node_doubling_absolute_shift"]
            if evidence_gate_metrics is not None
            else None
        ),
        "max_pointwise_cross_support_time_grid_shift": (
            pointwise_gate_metrics["max_time_grid_absolute_shift"]
            if evidence_gate_metrics is not None
            else None
        ),
        "max_pointwise_cross_support_rqmc_95_halfwidth": (
            pointwise_gate_metrics["max_rqmc_95_halfwidth"]
            if evidence_gate_metrics is not None
            else None
        ),
        "node_doubling_enabled": True,
        "time_grid_enabled": True,
        "node_doubling_status": (
            "passed" if node_pass else "failed"
        ),
        "time_grid_status": "passed" if time_pass else "failed",
        "resolution_convergence_complete": True,
        "node_doubling_pass": node_pass,
        "time_grid_pass": time_pass,
        "rqmc_uncertainty_pass": rqmc_pass,
        "enabled_selection_gates_pass": bool(
            all_gate_pass
        ),
        "absolute_precision_gate_pass": bool(absolute_precision_pass),
        "model_selection_decision_gate_pass": False,
        "all_selection_gates_pass": bool(
            all_gate_pass
        ),
        "publication_selection_gates_pass": bool(
            all_gate_pass
        ),
        "scientific_status": (
            "formal_cross_model_selection_log_evidence_validated"
            if all_gate_pass and evidence_gate_metrics is not None
            else "formal_native_posterior_shape_validated"
            if all_gate_pass and native_shape_metrics is not None
            else "formal_selection_resolution_validated"
            if all_gate_pass
            else "selection_resolution_validation_failed"
        ),
        "table": table_path.name,
        "evidence_convergence_table": (
            evidence_table_path.name if evidence_table_path is not None else None
        ),
        "evidence_convergence_status": (
            evidence_status_path.name if evidence_status_path is not None else None
        ),
        "model_evidence_corrections_table": (
            evidence_model_table_path.name
            if evidence_model_table_path is not None
            else None
        ),
        "evidence_replicates": (
            evidence_replicates_path.name
            if evidence_replicates_path is not None
            else None
        ),
        "native_shape_replicates": (
            native_shape_replicates_path.name
            if native_shape_replicates_path is not None
            else None
        ),
    }
    status_path = outdir / "selection_convergence.json"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    if bool(validation.get("strict", True)) and not status["all_selection_gates_pass"]:
        failed = [
            name
            for name, passed in (
                ("node_doubling", status["node_doubling_pass"]),
                ("time_grid", status["time_grid_pass"]),
                ("rqmc_uncertainty", status["rqmc_uncertainty_pass"]),
                ("support_quadrature", status["support_quadrature_pass"]),
                ("selection_overlap", status["selection_overlap_pass"]),
            )
            if not passed
        ]
        def describe_worst(name, entry):
            if "model" in entry:
                location = f"{entry['model']} point {entry['point_index']}"
            elif "left_point_index" not in entry:
                location = f"{entry['left_model']} vs {entry['right_model']}"
            else:
                location = (
                    f"{entry['left_model']} point {entry['left_point_index']} vs "
                    f"{entry['right_model']} point {entry['right_point_index']}"
                )
            return f"{name}={entry['value']:.6g} ({location})"

        worst_description = "; ".join(
            describe_worst(name, entry)
            for name, entry in worst_cases.items()
        )
        if not selection_overlap_pass:
            if evidence_gate_metrics is not None:
                overlap = evidence_gate_metrics["ess_table"].sort_values(
                    "selection_reweighted_ess_fraction"
                ).iloc[0]
                overlap_fraction = float(
                    overlap.selection_reweighted_ess_fraction
                )
                overlap_model = str(overlap.model)
            elif native_shape_metrics is not None:
                overlap_fraction = float(
                    native_shape_metrics[
                        "posterior_reweighted_ess_fraction"
                    ]
                )
                overlap_model = models[0]
            else:
                overlap_fraction = float("nan")
                overlap_model = "single-model"
            worst_description += (
                f"; selection_overlap_ess_fraction={overlap_fraction:.6g} "
                f"({overlap_model})"
            )
        raise RuntimeError(
            "Selection convergence failed for "
            f"{', '.join(failed)}; {worst_description}. "
            f"Inspect {status_path}."
        )
    return status


def main():
    parser = argparse.ArgumentParser(description="Audit node-doubling and RQMC selection error.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--detected", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_selection_convergence(
        pd.read_parquet(args.pool),
        pd.read_parquet(args.detected),
        cfg,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
