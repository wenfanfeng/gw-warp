from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .likelihood import parameter_names


M3_MODEL = "matched_static_warp_flare"


def compare_M3_coordinate_posteriors(node_directories, outfile, threshold_sigma=0.2):
    """Compare independent M3 runs at increasing scrambled-Sobol node counts."""
    directories = {int(k): Path(v) for k, v in node_directories.items()}
    if len(directories) < 2 or any(nodes < 2 for nodes in directories):
        raise ValueError("Coordinate convergence requires at least two positive node counts.")
    counts = sorted(directories)
    reference_count = counts[-1]
    tables = {}
    for nodes in counts:
        path = directories[nodes] / f"posterior_summary_{M3_MODEL}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        tables[nodes] = pd.read_csv(path).set_index("parameter")
    expected = parameter_names(M3_MODEL)
    for nodes, table in tables.items():
        missing = sorted(set(expected).difference(table.index))
        if missing:
            raise ValueError(f"Coordinate run with {nodes} nodes is missing M3 parameters {missing}.")

    rows = []
    reference = tables[reference_count]
    for parameter in expected:
        sigma_ref = 0.5 * float(reference.loc[parameter, "q84"] - reference.loc[parameter, "q16"])
        for nodes in counts[:-1]:
            shift = float(tables[nodes].loc[parameter, "median"] - reference.loc[parameter, "median"])
            normalized = abs(shift) / max(abs(sigma_ref), np.finfo(float).tiny)
            rows.append(
                {
                    "parameter": parameter,
                    "nodes": nodes,
                    "reference_nodes": reference_count,
                    "median": float(tables[nodes].loc[parameter, "median"]),
                    "reference_median": float(reference.loc[parameter, "median"]),
                    "reference_sigma68": sigma_ref,
                    "shift": shift,
                    "absolute_shift_sigma": normalized,
                    "threshold_sigma": float(threshold_sigma),
                    "pass": bool(normalized < float(threshold_sigma)),
                }
            )
    result = pd.DataFrame(rows)
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(outfile, index=False)
    summary = {
        "method": "scrambled_sobol",
        "node_counts": counts,
        "reference_nodes": reference_count,
        "threshold_sigma": float(threshold_sigma),
        "max_absolute_shift_sigma": float(result.absolute_shift_sigma.max()) if len(result) else np.nan,
        "all_parameters_pass": bool(len(result) and result["pass"].all()),
        "table": outfile.name,
    }
    outfile.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not summary["all_parameters_pass"]:
        raise RuntimeError(
            f"Scrambled-Sobol coordinate convergence failed: max M3 shift="
            f"{summary['max_absolute_shift_sigma']:.3g} sigma >= {float(threshold_sigma):.3g} sigma."
        )
    return result


def _parse_run(spec):
    try:
        count, path = spec.split("=", 1)
        return int(count), path
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("--run must have the form NODE_COUNT=PATH") from exc


def main():
    parser = argparse.ArgumentParser(
        description="Audit M3 posterior shifts across scrambled-Sobol coordinate node counts."
    )
    parser.add_argument("--run", action="append", required=True, type=_parse_run)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold-sigma", type=float, default=0.2)
    args = parser.parse_args()
    compare_M3_coordinate_posteriors(
        dict(args.run),
        args.output,
        threshold_sigma=args.threshold_sigma,
    )


if __name__ == "__main__":
    main()
