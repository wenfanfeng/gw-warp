from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .likelihood import LIKELIHOOD_PAYLOAD_VERSION, parameter_names
from .model_registry import requested_models
from .utils import load_config


PILOT_PARAMETER_DESIGN = "pilot_evidence_posterior_support"
EVIDENCE_SUPPORT_VERSION = "posterior-quadrature-plus-shape-v2"
SELECTION_EVIDENCE_GATE_VERSION = "posterior-weighted-log-evidence-v4"
EVIDENCE_QUADRATURE_ROLE = "evidence_quadrature"
SHAPE_DIAGNOSTIC_ROLE = "shape_diagnostic"
NATIVE_POSTERIOR_SHAPE_GATE_VERSION = (
    "native-selection-aware-posterior-common-mode-removed-v2"
)


def pilot_nested_dir(cfg) -> Path:
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    configured = validation.get("pilot_nested_dir")
    if configured:
        return Path(configured)
    return Path(cfg["output_dir"]) / "nested_pilot"


def pilot_support_path(cfg, model: str) -> Path:
    return pilot_nested_dir(cfg) / f"selection_support_{model}.csv"


def pilot_support_metadata_path(cfg, model: str) -> Path:
    return pilot_nested_dir(cfg) / f"selection_support_{model}.json"


def _normalized_posterior_weights(samples: pd.DataFrame) -> np.ndarray:
    if "logwt" not in samples:
        raise KeyError("Pilot nested samples must contain logwt.")
    logw = samples["logwt"].to_numpy(dtype=float)
    finite = np.isfinite(logw)
    if not np.any(finite):
        raise ValueError("Pilot nested samples contain no finite evidence weights.")
    weight = np.zeros(len(samples), dtype=float)
    shifted = logw[finite] - np.max(logw[finite])
    weight[finite] = np.exp(shifted)
    total = float(np.sum(weight))
    if not np.isfinite(total) or total <= 0.0:
        raise FloatingPointError("Pilot posterior weights cannot be normalized.")
    return weight / total


def _marginal_quantile_rows(
    samples: pd.DataFrame,
    theta_columns,
    weight,
    quantiles=(0.005, 0.995),
) -> list[int]:
    """Return deterministic rows that bracket every marginal parameter."""
    selected = []
    for column in theta_columns:
        values = samples[column].to_numpy(dtype=float)
        order = np.argsort(values, kind="mergesort")
        cdf = np.cumsum(weight[order])
        for quantile in quantiles:
            position = int(np.searchsorted(cdf, quantile, side="left"))
            selected.append(int(order[min(position, len(order) - 1)]))
    return list(dict.fromkeys(selected))


def _support_seed(cfg, model: str) -> int:
    selection = cfg.get("selection", {}) or {}
    validation = selection.get("validation", {}) or {}
    base = int(selection.get("random_seed", cfg.get("random_seed", 1234)))
    offset = int(validation.get("parameter_seed_offset", 161803))
    token = hashlib.sha256(str(model).encode("utf-8")).digest()
    return (base + offset + int.from_bytes(token[:4], "little")) % (2**32 - 1)


def _evidence_quadrature_rows(
    samples: pd.DataFrame,
    weight: np.ndarray,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return two nested systematic half-designs for posterior integration."""
    if count < 4 or count % 2:
        raise ValueError(
            "selection.validation.parameter_points must be an even integer "
            "of at least four for evidence quadrature."
        )
    half = count // 2
    # Randomize the otherwise likelihood-ordered dynesty rows deterministically.
    # The two quarter-offset half designs combine into the ordinary count-point
    # midpoint grid, while remaining separately usable for a 32-vs-64 style
    # support-convergence audit.
    order = np.random.default_rng(seed).permutation(len(samples))
    cdf = np.cumsum(weight[order])
    targets_a = (np.arange(half, dtype=float) + 0.25) / half
    targets_b = (np.arange(half, dtype=float) + 0.75) / half
    targets = np.concatenate((targets_a, targets_b))
    positions = np.searchsorted(cdf, targets, side="left")
    positions = np.clip(positions, 0, len(samples) - 1)
    return order[positions], targets, np.repeat(np.arange(2, dtype=int), half)


def _shape_diagnostic_rows(
    samples: pd.DataFrame,
    theta_columns,
    weight: np.ndarray,
    quantiles=(0.005, 0.995),
) -> list[tuple[int, str]]:
    """Return unique marginal-tail rows and the labels they diagnose."""
    labels_by_row: dict[int, list[str]] = {}
    for column in theta_columns:
        values = samples[column].to_numpy(dtype=float)
        order = np.argsort(values, kind="mergesort")
        cdf = np.cumsum(weight[order])
        for quantile in quantiles:
            position = int(np.searchsorted(cdf, quantile, side="left"))
            row = int(order[min(position, len(order) - 1)])
            labels_by_row.setdefault(row, []).append(
                f"{column}:q{100.0 * quantile:g}"
            )
    return [(row, ";".join(labels)) for row, labels in labels_by_row.items()]


def write_pilot_support_points(
    samples: pd.DataFrame,
    model: str,
    cfg,
    outdir,
    *,
    nested_run_signature: str,
    likelihood_payload_version: str,
    nested_patch_version: str,
    selection_used_in_likelihood: bool | None = None,
) -> Path:
    """Write evidence quadrature plus separately tagged marginal-tail points."""
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    count = int(validation.get("parameter_points", 32))
    if count < 4 or count % 2:
        raise ValueError(
            "selection.validation.parameter_points must be an even integer "
            "of at least four."
        )
    names = parameter_names(model)
    theta_columns = [f"theta{i}" for i in range(len(names))]
    missing = sorted(set([*theta_columns, "logwt", "logl"]).difference(samples.columns))
    if missing:
        raise KeyError(f"Pilot nested samples are missing columns {missing}.")
    weight = _normalized_posterior_weights(samples)
    selected, targets, halves = _evidence_quadrature_rows(
        samples,
        weight,
        count,
        _support_seed(cfg, model),
    )
    evidence = samples.iloc[selected][theta_columns + ["logwt", "logl"]].copy()
    evidence.reset_index(drop=True, inplace=True)
    evidence["support_role"] = EVIDENCE_QUADRATURE_ROLE
    evidence["source_row_index"] = selected.astype(int)
    evidence["evidence_index"] = np.arange(count, dtype=int)
    evidence["quadrature_half"] = halves
    evidence["quadrature_mass"] = 1.0 / count
    evidence["posterior_cdf_target"] = targets
    evidence["shape_diagnostic"] = ""
    evidence["posterior_weight"] = weight[selected]

    shape_rows = _shape_diagnostic_rows(samples, theta_columns, weight)
    shape_indices = np.asarray([row for row, _ in shape_rows], dtype=int)
    shape = samples.iloc[shape_indices][theta_columns + ["logwt", "logl"]].copy()
    shape.reset_index(drop=True, inplace=True)
    shape["support_role"] = SHAPE_DIAGNOSTIC_ROLE
    shape["source_row_index"] = shape_indices
    shape["evidence_index"] = -1
    shape["quadrature_half"] = -1
    shape["quadrature_mass"] = 0.0
    shape["posterior_cdf_target"] = np.nan
    shape["shape_diagnostic"] = [label for _, label in shape_rows]
    shape["posterior_weight"] = weight[shape_indices]

    support = pd.concat((evidence, shape), ignore_index=True)
    support.insert(0, "support_index", np.arange(len(support), dtype=int))
    for column, name in zip(theta_columns, names):
        support[name] = support[column].to_numpy(dtype=float)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"selection_support_{model}.csv"
    support.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {
        "design": PILOT_PARAMETER_DESIGN,
        "support_version": EVIDENCE_SUPPORT_VERSION,
        "model": model,
        "parameter_names": names,
        "parameter_points": count,
        "evidence_quadrature_points": count,
        "shape_diagnostic_points": int(len(shape)),
        "total_support_points": int(len(support)),
        "nested_run_signature": nested_run_signature,
        "likelihood_payload_version": likelihood_payload_version,
        "nested_patch_version": nested_patch_version,
        "pilot_selection_used_in_likelihood": (
            bool(selection_used_in_likelihood)
            if selection_used_in_likelihood is not None
            else None
        ),
        "support_table": path.name,
        "support_sha256": digest,
        "support_rule": (
            "two_nested_systematic_posterior_half_designs_plus_separate_"
            "marginal_0p5_99p5_shape_diagnostics"
        ),
        "quadrature_mass_rule": "equal_mass_within_evidence_quadrature_role",
        "selection_status": "pilot_only_not_scientific_output",
    }
    (outdir / f"selection_support_{model}.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return path


def load_pilot_support_table(cfg, model: str) -> pd.DataFrame:
    path = pilot_support_path(cfg, model)
    metadata_path = pilot_support_metadata_path(cfg, model)
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing pilot selection support for {model}: {path}. "
            "Run --stage nested_pilot before selection validation."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    summary_path = pilot_nested_dir(cfg) / f"nested_summary_{model}.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing pilot nested summary {summary_path}.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        metadata.get("design") != PILOT_PARAMETER_DESIGN
        or metadata.get("support_version") != EVIDENCE_SUPPORT_VERSION
        or metadata.get("model") != model
        or metadata.get("support_sha256") != digest
        or metadata.get("likelihood_payload_version") != LIKELIHOOD_PAYLOAD_VERSION
        or summary.get("model") != model
        or not bool(summary.get("pilot_run", False))
        or bool(summary.get("scientific_valid", True))
        or summary.get("nested_run_signature")
        != metadata.get("nested_run_signature")
        or summary.get("likelihood_payload_version")
        != metadata.get("likelihood_payload_version")
        or summary.get("nested_patch_version")
        != metadata.get("nested_patch_version")
    ):
        raise ValueError(f"Pilot selection support metadata is stale for {model}.")
    names = parameter_names(model)
    if metadata.get("parameter_names") != names:
        raise ValueError(f"Pilot support parameterization is stale for {model}.")
    table = pd.read_csv(path)
    summary_selection_used = bool(
        summary.get("selection_used_in_likelihood", False)
    )
    metadata_selection_used = metadata.get(
        "pilot_selection_used_in_likelihood"
    )
    if (
        metadata_selection_used is not None
        and bool(metadata_selection_used) != summary_selection_used
    ):
        raise ValueError(
            f"Pilot selection-target metadata is stale for {model}."
        )
    # Repeat this provenance on every support row so downstream convergence
    # code cannot accidentally apply the selection correction twice.
    table["pilot_selection_used_in_likelihood"] = summary_selection_used
    theta_columns = [f"theta{i}" for i in range(len(names))]
    required = {
        *theta_columns,
        "support_role",
        "quadrature_mass",
        "quadrature_half",
        "evidence_index",
    }
    if not required.issubset(table.columns):
        raise ValueError(
            f"Pilot selection support {path} lacks columns {sorted(required.difference(table.columns))}."
        )
    evidence = table.support_role.astype(str) == EVIDENCE_QUADRATURE_ROLE
    if int(evidence.sum()) != int(metadata.get("evidence_quadrature_points", -1)):
        raise ValueError(f"Pilot evidence support row count disagrees with {metadata_path}.")
    if len(table) != int(metadata.get("total_support_points", -1)):
        raise ValueError(f"Pilot total support row count disagrees with {metadata_path}.")
    masses = table.loc[evidence, "quadrature_mass"].to_numpy(dtype=float)
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0.0) or not np.isclose(
        masses.sum(), 1.0, rtol=0.0, atol=1.0e-12
    ):
        raise ValueError(f"Pilot evidence quadrature masses are invalid in {path}.")
    if set(table.loc[evidence, "quadrature_half"].astype(int)) != {0, 1}:
        raise ValueError(f"Pilot evidence support {path} lacks both nested half designs.")
    points = table[theta_columns].to_numpy(dtype=float)
    if not np.all(np.isfinite(points)):
        raise ValueError(f"Pilot support {path} contains non-finite parameters.")
    return table


def load_pilot_support_points(cfg, model: str) -> np.ndarray:
    table = load_pilot_support_table(cfg, model)
    names = parameter_names(model)
    theta_columns = [f"theta{i}" for i in range(len(names))]
    points = table[theta_columns].to_numpy(dtype=float)
    return points


def rebuild_pilot_support_from_existing(cfg) -> list[dict]:
    """Upgrade support metadata from completed pilot samples without rerunning nested."""
    outdir = pilot_nested_dir(cfg)
    rebuilt = []
    for model in requested_models(cfg):
        samples_path = outdir / f"nested_samples_{model}.csv"
        summary_path = outdir / f"nested_summary_{model}.json"
        if not samples_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(
                f"Missing completed pilot products for {model}: {samples_path}, {summary_path}."
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            summary.get("model") != model
            or not bool(summary.get("pilot_run", False))
            or bool(summary.get("scientific_valid", True))
        ):
            raise ValueError(f"Pilot summary is not a completed non-scientific pilot: {summary_path}.")
        path = write_pilot_support_points(
            pd.read_csv(samples_path),
            model,
            cfg,
            outdir,
            nested_run_signature=str(summary["nested_run_signature"]),
            likelihood_payload_version=str(summary["likelihood_payload_version"]),
            nested_patch_version=str(summary["nested_patch_version"]),
            selection_used_in_likelihood=bool(
                summary.get("selection_used_in_likelihood", False)
            ),
        )
        rebuilt.append({"model": model, "support": str(path)})
    return rebuilt


def pilot_support_fingerprint(cfg, models) -> str:
    payload = {}
    for model in models:
        path = pilot_support_path(cfg, model)
        metadata_path = pilot_support_metadata_path(cfg, model)
        payload[str(model)] = {
            "table_sha256": (
                hashlib.sha256(path.read_bytes()).hexdigest()
                if path.is_file()
                else "missing"
            ),
            "metadata_sha256": (
                hashlib.sha256(metadata_path.read_bytes()).hexdigest()
                if metadata_path.is_file()
                else "missing"
            ),
        }
    serial = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serial.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Build posterior-quadrature support from completed pilot nested samples."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--action",
        choices=("rebuild-existing",),
        default="rebuild-existing",
    )
    args = parser.parse_args()
    from .catalogue import resolve_catalogue_source

    cfg = resolve_catalogue_source(load_config(args.config))
    print(json.dumps(rebuild_pilot_support_from_existing(cfg), indent=2))


if __name__ == "__main__":
    main()
