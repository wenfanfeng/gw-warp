"""Redraw the current manuscript from the matched saved-data release."""

from functools import partial
import json

import pandas as pd

from .asimov_closure import _plot_joint_posteriors, _plot_marginals, _plot_parameter_closure
from .plots import plot_controlled_recovery_curves, plot_localization_metric_supplement
from .publication_figures import STYLE, _bool, plot_selection_audits, plot_tracer_overview
from .publication_layout import CURRENT_FIGURE_ORDER, CURRENT_LAYOUT_VERSION
from .publication_native_figures import (
    plot_native_marginals, plot_native_precision, plot_native_structure, plot_vertical_profiles,
)


def _drawing_jobs():
    native = "native_profile_comparison/"
    controlled_curves = partial(plot_controlled_recovery_curves, legend_fontsize=STYLE["axes.labelsize"],
                                legend_ncol=1, inset_legend=True)
    return (
        (("tracers/map_counts.csv", "tracers/radial_counts.csv", "tracers/azimuth_coverage.csv", "tracers/summary.json"),
         partial(plot_tracer_overview, include_schematic=True),
         "Warp and flare schematic, controlled DWD spatial distribution and azimuthal support."),
        (("noisy/noisy_M3_warp_flare_recovery.csv",), partial(controlled_curves, amplitude_ylim_max=2.5),
         "Recovery of the prescribed warp and flare, with residuals from the injection."),
        ((native + "fig3_native10_posterior.csv", native + "fig3_native8_posterior.csv",
          native + "parent_binned.csv", native + "fig3_native_bin_residuals.csv"),
         lambda ten, eight, parent, residuals, path: plot_native_structure({"10D": ten, "8D": eight}, parent, residuals, path),
         "Native 10D and 8D reconstruction and residuals at matched parent positions."),
        (("quality/paired_source_information.csv.gz", "quality/plot_config.json"),
         lambda paired, config, path: plot_localization_metric_supplement(paired, path, cfg=config),
         "Paired LISA and network uncertainties and measurement-quality selection."),
        (("asimov/asimov_M3_parameter_closure.csv",), partial(_plot_parameter_closure, title=None),
         "Asimov parameter recovery and standardized offsets."),
        (("asimov/asimov_M3_warp_flare_recovery.csv",), controlled_curves,
         "Asimov recovery of the specified radial warp and flare curves."),
        (("noisy/weighted_posterior.csv.gz", "noisy/noisy_M3_parameter_diagnostics.csv"),
         partial(_plot_marginals, title=None), "Controlled noisy M3 posterior marginals."),
        (("noisy/weighted_posterior.csv.gz", "noisy/noisy_M3_parameter_diagnostics.csv"),
         partial(_plot_joint_posteriors, title=None), "Controlled noisy M3 joint posterior constraints."),
        ((native + "ed_fig6_model_marginals.csv",), plot_native_marginals,
         "Native 8D and 10D marginals and selection-corrected joint modes for the same selected sources."),
        (("selection/asimov_selection_convergence.csv", "native_10d/postcheck/audit_points.csv",
          "selection/selection_evidence_decision_audit.csv", "selection/audit_tolerances.json"),
         _selection_audits, "Selection integration checks for Asimov and native 10D, and controlled evidence allowances."),
        ((native + "supp_fig2_native_amplitude_precision.csv",), plot_native_precision,
         "Model-conditional half-widths from the 16th and 84th percentiles for 10D, 8D and 6D."),
        ((native + "supp_fig3_native_vertical_cdf.csv",), plot_vertical_profiles,
         "Pre-selection parent cumulative height distributions and 8D/10D predictions in five primary bins."),
    )


def _selection_audits(asimov, native_points, evidence, tolerances, path):
    points = native_points.loc[_bool(native_points.binding)]
    native = pd.DataFrame({
        "native_node_common_mode_removed_absolute_shift": points[["node_low", "node_high"]].abs().max(axis=1),
        "native_time_common_mode_removed_absolute_shift": points.time.abs(),
        "native_rqmc_common_mode_removed_95_halfwidth": points.rqmc95,
    })
    plot_selection_audits(asimov, native, evidence, path, tolerances=tolerances, asimov_title="Asimov H3")


def redraw_current(source, output, manifest, *, available_only=False):
    """Render the twelve current figures without archived-PDF fallbacks."""
    if not available_only and not manifest["complete_manuscript_inputs"]:
        raise FileNotFoundError("Use the matched current Source Data archive or specify --available-only.")
    archived = {item["path"] for item in manifest["files"]}
    unexpected = [path.relative_to(output).as_posix()
                  for section in ("Main", "ExtendedData", "Supplement")
                  for path in (output / section).glob("*.pdf")
                  if path.relative_to(output).as_posix() not in CURRENT_FIGURE_ORDER]
    if unexpected:
        raise ValueError(f"Use an output directory without old manuscript figures: {unexpected}")

    output.mkdir(parents=True, exist_ok=True)
    generated, missing, entries = [], [], []
    for target, (inputs, draw, caption) in zip(CURRENT_FIGURE_ORDER, _drawing_jobs(), strict=True):
        absent = [name for name in inputs if name not in archived or not (source / name).is_file()]
        if absent:
            missing.append({"figure": target, "missing_inputs": absent})
            continue
        path = output / target
        path.parent.mkdir(exist_ok=True)
        tables = [json.loads((source / name).read_text(encoding="utf-8")) if name.endswith(".json") else
                  pd.read_csv(source / name, float_precision="round_trip") for name in inputs]
        draw(*tables, path)
        generated.append(target)
        entries.append({"figure": target, "source_inputs": ";".join(inputs), "caption": caption})
    if missing and not available_only:
        raise FileNotFoundError(f"Current manuscript inputs are missing: {missing}")
    pd.DataFrame(entries).to_csv(output / "figure_manifest.csv", index=False)
    (output / "figure_captions.md").write_text(
        "\n\n".join(f"### {entry['figure']}\n\n{entry['caption']}" for entry in entries) + "\n", encoding="utf-8",
    )
    report = {"version": CURRENT_LAYOUT_VERSION, "layout_version": CURRENT_LAYOUT_VERSION,
              "display_order": list(CURRENT_FIGURE_ORDER), "generated_figures": generated,
              "missing_figures": missing, "all_manuscript_figures_present": not missing,
              "archived_figures_without_style_regeneration": [],
              "source_data_complete": manifest["complete_manuscript_inputs"],
              "scientific_gate_changed": False, "inference_executed": False}
    (output / "figure_build_status.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
