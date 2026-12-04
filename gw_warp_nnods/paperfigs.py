from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .analysis_domain import restrict_radial_analysis
from .likelihood import LIKELIHOOD_PAYLOAD_VERSION, STRICT_2X2_MODELS, parameter_names
from .native_morphology import NATIVE_ANALYSIS_VERSION
from .plots import plot_evidence_summary, plot_localization_metric_supplement
from .publication_figures import (
    PUBLICATION_FIGURE_VERSION,
    redraw_publication,
    radial_support_diagnostics,
    source_data_manifest,
    tracer_source_tables,
)

__PAPERFIGS_PATCH_VERSION__ = PUBLICATION_FIGURE_VERSION

H0_H3_MODEL_COMPARISON_FILENAME = "H0_H3_model_comparison.pdf"
H0_H3_MODEL_COMPARISON_CAPTION = (
    "Log Bayes factors relative to M3 for the controlled H0--H3 hypotheses"
)


def _copy_if_exists(src, dst):
    src, dst = Path(src), Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def _root_from_outdir(outdir: Path) -> Path:
    return outdir.parent if outdir.name == "paper_figures" else outdir


def _require_current_nested_products(nested_dir: Path, posterior_model: str):
    summary_path = nested_dir / f"nested_summary_{posterior_model}.json"
    evidence_path = nested_dir / "evidence_table.csv"
    if not summary_path.exists() or not evidence_path.exists():
        raise FileNotFoundError(
            "Current posterior/evidence products are missing. Run --stage nested before --stage paperfigs."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("likelihood_payload_version") != LIKELIHOOD_PAYLOAD_VERSION:
        raise ValueError(
            f"Nested summary {summary_path} uses an obsolete likelihood payload. Rerun --stage nested."
        )
    if not str(summary.get("coordinate_marginalization_method", "")).startswith(
        "scrambled_Sobol_normal"
    ):
        raise ValueError(
            f"Nested summary {summary_path} does not use the convergent scrambled-Sobol "
            "full lnD-theta-phi marginalization. Legacy Gauss-Hermite results are not "
            "eligible for paper figures."
        )
    if not str(summary.get("parent_prior_method", "")).startswith("empirical_hist_p0"):
        raise ValueError(f"Nested summary {summary_path} did not include the empirical parent-population prior.")
    evidence = pd.read_csv(evidence_path)
    missing_factorial = sorted(set(STRICT_2X2_MODELS).difference(evidence.model.astype(str)))
    if missing_factorial:
        raise ValueError(
            "Figure 2 requires the strictly matched H0--H3 factorial models; "
            f"missing={missing_factorial}. Rerun nested_prepare and all model jobs."
        )
    closure_path = nested_dir / "strict_2x2_closure_audit.json"
    if not closure_path.exists() or not bool(json.loads(closure_path.read_text(encoding="utf-8")).get("all_closed", False)):
        raise ValueError("The H0--H3 component/prior closure audit is missing or failed.")
    if "likelihood_payload_version" not in evidence or not np.all(
        evidence.likelihood_payload_version.astype(str) == LIKELIHOOD_PAYLOAD_VERSION
    ):
        raise ValueError(
            f"Evidence table {evidence_path} mixes or predates the full-coordinate likelihood. "
            "Rerun all requested nested models and combine their evidence."
        )
    if "coordinate_marginalization_method" not in evidence or not np.all(
        evidence.coordinate_marginalization_method.astype(str).str.startswith(
            "scrambled_Sobol_normal"
        )
    ):
        raise ValueError(
            "Evidence products were not computed with scrambled-Sobol full "
            "lnD-theta-phi coordinate marginalization."
        )


def _require_native_recovery(root: Path, cfg) -> Path:
    paper = cfg.get("paper", {}) or {}
    native_dir = Path(
        paper.get(
            "native_analysis_dir",
            root / "native" / "lisa_f3" / "native_analysis",
        )
    )
    status_path = native_dir / "native_recovery_status.json"
    figure_path = native_dir / "native_effective_morphology_comparison.pdf"
    if not status_path.is_file() or not figure_path.is_file():
        raise FileNotFoundError(
            f"Missing final contextualized native products in {native_dir}. Run the "
            "native diagnostics and submit_native_analysis_only.sh before assembling "
            "paper figures."
        )
    status = json.loads(status_path.read_text(encoding="utf-8"))
    required = (
        status.get("version") == NATIVE_ANALYSIS_VERSION
        and status.get("model_dimension") == 8
        and bool(status.get("native_input_integrity_pass", False))
        and bool(status.get("nested_scientific_valid", False))
        and bool(status.get("context_diagnostics_complete", False))
        and not bool(status.get("age_used_in_likelihood", True))
        and not bool(status.get("gw_age_measurement", True))
        and not bool(status.get("formal_likelihood_changed_by_context_diagnostics", True))
        and not bool(status.get("evidence_comparison_performed", True))
        and status.get("vertical_parameter_semantics")
        == "selection-conditioned age-marginalized single-sech2 effective scale"
    )
    if not required:
        raise ValueError(
            f"Native effective-morphology publication contract failed; inspect "
            f"{status_path} and rerun submit_native_analysis_only.sh after all "
            "context diagnostics complete."
        )
    return native_dir


def _source_products(root, cfg, native_dir):
    """Resolve original analysis tables; never reconstruct curves from a PDF."""
    paper = cfg.get("paper", {}) or {}
    asimov = Path(paper.get("asimov_analysis_dir", root/"asimov_hierarchical_closure"))
    noisy = Path(paper.get("noisy_analysis_dir", root/"noisy_M3_analysis"))
    native_root = native_dir.parent
    products = {}
    for directory, prefix, names in (
        (asimov, "asimov", ("asimov_M3_parameter_closure.csv", "asimov_M3_parameter_closure.pdf", "asimov_M3_warp_flare_recovery.csv", "asimov_closure_status.json")),
        (noisy, "noisy", ("noisy_M3_parameter_diagnostics.csv", "noisy_M3_warp_flare_recovery.csv", "noisy_M3_posterior_marginals.pdf", "noisy_M3_joint_posteriors.pdf", "noisy_M3_analysis_status.json")),
        (native_dir, "native", ("native_effective_morphology_curves.csv", "native_parent_descriptive_binned.csv", "native_parent_descriptive_fit.csv", "native_effective_parameter_marginals.pdf", "native_recovery_status.json", "native_input_integrity.json")),
        (native_root/"native_flare_diagnostic", "vertical", ("native_flare_population_layers.csv", "native_flare_residual_tail_curves.csv", "native_flare_residual_tail_summary.csv")),
        (native_root/"native_vertical_mixture_diagnostic", "vertical", ("native_vertical_mixture_fits.csv", "native_vertical_mixture_cross_validation.csv", "native_vertical_mixture_status.json")),
        (native_root/"native_age_provenance_diagnostic", "age", ("native_age_provenance_summary.csv", "native_age_provenance_age_stratified_cross_validation.csv", "native_age_provenance_status.json")),
    ):
        for name in names:
            products[f"{prefix}/{name}"] = directory/name
    asimov_selection = asimov/"asimov_selection_convergence.csv"
    if not asimov_selection.is_file():
        asimov_selection = asimov/"selection/selection_convergence.csv"
    products.update({
        "asimov/weighted_posterior.csv.gz": asimov/"nested/nested_samples_matched_static_warp_flare.csv",
        "noisy/weighted_posterior.csv.gz": root/"nested/nested_samples_matched_static_warp_flare.csv",
        "native/weighted_posterior.csv.gz": native_root/"nested/nested_samples_native_twisted_warp_flare.csv",
        "selection/asimov_selection_convergence.csv": asimov_selection,
        "selection/asimov_selection_convergence.json": asimov/"selection/selection_convergence.json",
        "selection/native_selection_convergence.csv": native_root/"selection/selection_convergence.csv",
        "selection/native_selection_convergence.json": native_root/"selection/selection_convergence.json",
        "selection/selection_convergence.json": root/"selection/selection_convergence.json",
        "selection/selection_evidence_decision_audit.csv": root/"selection/selection_evidence_decision_audit.csv",
        "selection/selection_evidence_decision_audit.json": root/"selection/selection_evidence_decision_audit.json",
    })
    return products


def _export_weighted_coordinates(origin, destination, model_name):
    """Keep every original morphology coordinate and logwt, without resampling."""
    samples = pd.read_csv(origin)
    names = parameter_names(model_name)
    compact = pd.DataFrame({name: samples[name if name in samples else f"theta{i}"] for i, name in enumerate(names)})
    compact["logwt"] = samples["logwt"]
    if not (np.isfinite(compact.logwt) & np.isfinite(compact[names]).all(axis=1)).any():
        raise ValueError(f"No finite weighted posterior coordinates in {origin}.")
    compact.to_csv(destination, index=False, compression="gzip")


def make_paper_figures(det, parent_flat, parent_warp, cfg, outdir):
    """Assemble completed results and preserve previous figures atomically."""
    from .asimov_closure import require_asimov_closure_pass
    from .noisy_m3_analysis import require_noisy_m3_ready

    outdir = Path(outdir)
    root = _root_from_outdir(outdir)
    model = (cfg.get("paper", {}) or {}).get("posterior_recovery_model", "matched_static_warp_flare")
    _require_current_nested_products(root/"nested", model)
    native_dir = _require_native_recovery(root, cfg)
    require_asimov_closure_pass(cfg)
    require_noisy_m3_ready(cfg)
    products = _source_products(root, cfg, native_dir)
    missing = [str(path) for path in products.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing original analysis products. Restore them or regenerate analysis-only "
            "products from completed samples; no inference was started:\n" + "\n".join(missing)
        )
    det = restrict_radial_analysis(det, cfg, population="detected")
    parent_warp = restrict_radial_analysis(parent_warp, cfg, population="selection")
    outdir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".gw-paper-figures-", dir=outdir.parent))
    try:
        source = staging/"SourceData"
        for relative, origin in products.items():
            destination = source/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if relative.endswith("weighted_posterior.csv.gz"):
                model_name = "native_twisted_warp_flare" if relative.startswith("native/") else "matched_static_warp_flare"
                _export_weighted_coordinates(origin, destination, model_name)
            else:
                shutil.copy2(origin, destination)
        tolerances = {}
        for label, name in (("Asimov M3", "asimov_selection_convergence.json"), ("Native posterior shape", "native_selection_convergence.json")):
            receipt = json.loads((source/"selection"/name).read_text())
            tolerances[label] = [float(receipt["max_loglike_error"]),
                                 float(receipt.get("max_time_grid_loglike_error", receipt["max_loglike_error"])),
                                 float(receipt["max_rqmc_loglike_error"])]
        (source/"selection/audit_tolerances.json").write_text(json.dumps(tolerances, indent=2), encoding="utf-8")
        tracer_dir = source/"tracers"
        tracer_dir.mkdir()
        maps, radial, coverage, summary = tracer_source_tables(parent_warp, det, cfg)
        for table, name in ((maps, "map_counts.csv"), (radial, "radial_counts.csv"), (coverage, "azimuth_coverage.csv")):
            table.to_csv(tracer_dir/name, index=False)
        (tracer_dir/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        support_tables = [radial_support_diagnostics(det, cfg, case="controlled_noisy_M3")]
        native_detected = native_dir.parent/"detected_with_errors.parquet"
        if native_detected.is_file():
            native_cfg = copy.deepcopy(cfg)
            native_cfg.setdefault("publication", {})["case"] = "native"
            native_det = restrict_radial_analysis(pd.read_parquet(native_detected), native_cfg, population="detected")
            support_tables.append(radial_support_diagnostics(native_det, native_cfg, case="native8"))
        pd.concat(support_tables, ignore_index=True).to_csv(
            tracer_dir/"radial_support_diagnostics.csv", index=False,
        )
        quality = source/"quality"
        quality.mkdir()
        plot_localization_metric_supplement(det, quality/"localization_metrics.pdf", cfg=cfg)
        quality_columns = [name for name in (
            "source_id", "bin_num", "R_kpc", "detected_LISA", "detected_network",
            "sigma_pos3d_Network", "sigma_pos3d_LISA",
            "delta_omega_deg2_Network", "delta_omega_deg2_LISA", "sigma_R_Network",
            "sigma_R_LISA", "sigma_phigal_Network", "sigma_phigal_LISA",
            "fractional_distance_error_LISA", "fractional_distance_error_Network",
            "f_gw_dot", "sigma_fdot_LISA", "sigma_fdot_Network",
            "fisher_n_clipped_LISA", "fisher_n_clipped_Network",
            "fisher_step_convergence_pass_LISA", "fisher_step_convergence_pass_Network",
        ) if name in det]
        det[quality_columns].to_csv(quality/"paired_source_information.csv.gz", index=False, compression="gzip")
        plot_config = {"paper": {"recovery": {"network_gain_R_edges_kpc":
                       (cfg.get("paper", {}) or {}).get("recovery", {}).get("network_gain_R_edges_kpc", [0, 4, 6, 8, 10, 12, 15, 16])}}}
        plot_config["selection"] = {"information_quality": copy.deepcopy(
            (cfg.get("selection", {}) or {}).get("information_quality", {}) or {}
        )}
        (quality/"plot_config.json").write_text(json.dumps(plot_config, indent=2), encoding="utf-8")
        from .quality import information_quality_mask
        quality_mask = information_quality_mask(det, cfg, require_columns=True)
        quality_rows = []
        for role, subset in (("detected_catalogue", det), ("formal_quality_sample", det.loc[quality_mask])):
            for name, values in (("unclipped_fisher", subset.fisher_n_clipped_Network.to_numpy(float) == 0),
                                 ("step_convergence_pass", subset.fisher_step_convergence_pass_Network.to_numpy(bool))):
                quality_rows.append({"sample_role": role, "criterion": name, "n_sources": len(subset),
                                     "n_pass": int(values.sum()), "fraction_pass": float(values.mean()) if len(values) else np.nan})
        pd.DataFrame(quality_rows).to_csv(quality/"fisher_quality_counts.csv", index=False)
        evidence = source/"evidence"
        evidence.mkdir()
        plot_evidence_summary(
            root/"nested/evidence_table.csv", evidence/H0_H3_MODEL_COMPARISON_FILENAME,
            selection_audit_csv=root/"selection/selection_evidence_decision_audit.csv",
        )
        source_data_manifest(source, complete=True)
        report = redraw_publication(source, staging)
        for path in (staging/"Tables").glob("*.csv"):
            shutil.copy2(path, source/path.name)
        for name in ("figure_manifest.csv", "figure_captions.md", "figure_build_status.json"):
            shutil.copy2(staging/name, source/name)
        source_data_manifest(source, complete=True)
        archive = None
        if outdir.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            archive = outdir.with_name(f"{outdir.name}_archive_{stamp}")
            outdir.rename(archive)
        staging.rename(outdir)
        report["previous_figures_archive"] = str(archive) if archive else None
        (outdir/"figure_build_status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        shutil.make_archive(str(outdir/"gw_warp_source_data"), "zip", root_dir=outdir, base_dir="SourceData")
        print(f"Saved {outdir}: three Main figures, eight Extended Data figures, four Supplementary figures and Source Data.")
        if archive:
            print(f"Previous figures preserved at {archive}")
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)
