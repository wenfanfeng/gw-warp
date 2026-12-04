import unittest
from pathlib import Path

from gw_warp_nnods.likelihood import (
    BOUNDS,
    MODEL_LABELS,
    NATIVE_REFERENCE_RADIUS_KPC,
    model_prior_contract,
)
from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.model_registry import NATIVE_RECOVERY_MODEL, requested_models
from gw_warp_nnods.paperfigs import (
    H0_H3_MODEL_COMPARISON_CAPTION,
    H0_H3_MODEL_COMPARISON_FILENAME,
)
from gw_warp_nnods.utils import load_config


ROOT = Path(__file__).resolve().parents[1]
CONTROLLED_MODELS = [
    "flat",
    "matched_flare_only",
    "matched_warp_only",
    "matched_static_warp_flare",
]
ALL_MODELS = CONTROLLED_MODELS + [NATIVE_RECOVERY_MODEL]


class PublicationConfigTests(unittest.TestCase):
    def test_model_comparison_publication_name_is_explicit(self):
        self.assertEqual(
            H0_H3_MODEL_COMPARISON_FILENAME,
            "H0_H3_model_comparison.pdf",
        )
        self.assertEqual(
            H0_H3_MODEL_COMPARISON_CAPTION,
            "Log Bayes factors relative to M3 for the controlled H0--H3 hypotheses",
        )
        paperfigs_source = (ROOT / "gw_warp_nnods" / "paperfigs.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("H0_H3_evidence_forest.pdf", paperfigs_source)

    def test_nested_implementation_is_minimal(self):
        self.assertEqual(list(BOUNDS), ALL_MODELS)
        self.assertEqual(list(MODEL_LABELS), ALL_MODELS)
        with self.assertRaises(ValueError):
            requested_models(
                {
                    "nested_sampling": {
                        "models": CONTROLLED_MODELS,
                        "run_prior_sensitivity": True,
                    }
                }
            )

    def test_cluster_config_has_production_numerical_contract(self):
        self.assertEqual(
            sorted(path.name for path in (ROOT / "configs").glob("publication_*.yaml")),
            ["publication_cluster.yaml"],
        )
        expected_global_nested = {
            "publication_cluster.yaml": (800, 0.2),
        }
        for name in ("publication_cluster.yaml",):
            cfg = load_config(ROOT / "configs" / name)
            marginalization = cfg["inference"]["coordinate_marginalization"]
            selection = cfg["selection"]
            with self.subTest(config=name):
                self.assertEqual(cfg["observing"]["time_grid"], "midpoint")
                self.assertEqual(
                    cfg["observing"]["carrier_phase_average"],
                    "analytic_quadrature",
                )
                self.assertEqual(cfg["observing"]["n_time_samples"], 4096)
                self.assertEqual(cfg["fisher"]["n_time_samples"], 4096)
                self.assertNotIn(
                    "central_host_max_radius_kpc",
                    cfg["catalogue"]["disk_selection"],
                )
                self.assertEqual(
                    cfg["fisher"]["covariance_semantics"],
                    "measurement_likelihood",
                )
                self.assertEqual(cfg["fisher"]["prior_precision_scale"], 0.0)
                self.assertEqual(marginalization["method"], "scrambled_sobol")
                self.assertEqual(
                    marginalization["scrambled_sobol"]["scrambles"]
                    * marginalization["scrambled_sobol"]["nodes_per_scramble"],
                    1024,
                )
                self.assertEqual(
                    marginalization["parent_prior"]["outside_domain"],
                    "zero",
                )
                self.assertEqual(selection["integration"]["nodes_per_parent"], 3072)
                self.assertEqual(selection["integration"]["scrambles"], 24)
                self.assertEqual(
                    selection["proposal"],
                    "case_specific_prior_predictive_defensive_mixture",
                )
                self.assertEqual(
                    selection["integration"]["method"],
                    "parent_stratified_digitally_shifted_sobol",
                )
                self.assertEqual(selection["proposal_mixture"]["components"], 64)
                self.assertEqual(
                    selection["proposal_mixture"]["defensive_components"],
                    8,
                )
                self.assertEqual(selection["validation"]["coarse_time_samples"], 2048)
                self.assertEqual(
                    selection["validation"]["max_loglike_error"], 0.2
                )
                self.assertEqual(
                    selection["validation"]["max_rqmc_loglike_error"], 0.23
                )
                self.assertEqual(
                    selection["validation"]["max_support_logevidence_error"],
                    0.1,
                )
                self.assertEqual(
                    selection["validation"][
                        "min_selection_reweighted_ess_fraction"
                    ],
                    0.25,
                )
                self.assertEqual(selection["validation"]["parameter_points"], 64)
                self.assertEqual(
                    selection["validation"]["pilot_sampler"],
                    {"nlive": 800, "dlogz": 0.2, "maxcall": None},
                )
                storage = selection["pool_storage"]
                self.assertTrue(storage["enabled"])
                self.assertEqual(storage["parent_shards"], 64)
                self.assertEqual(storage["max_concurrent_shards"], 32)
                self.assertEqual(storage["parents_per_part"], 256)
                self.assertTrue(storage["summary_only"])
                resolution = selection["validation"]["resolution_audits"]
                self.assertTrue(resolution["node_doubling"]["enabled"])
                self.assertTrue(resolution["time_grid"]["enabled"])
                self.assertFalse(selection["validation"]["pilot_use_selection"])
                self.assertTrue(
                    selection["information_quality"]["require_unclipped_fisher"]
                )
                self.assertTrue(
                    selection["information_quality"][
                        "require_step_convergence"
                    ]
                )
                self.assertEqual(
                    selection["information_quality"][
                        "fractional_distance_error_max"
                    ],
                    0.3,
                )
                self.assertEqual(
                    selection["validation"]["parameter_design"],
                    "pilot_evidence_posterior_support",
                )
                self.assertEqual(
                    cfg["analysis"]["radial_domain"],
                    {
                        "enabled": True,
                        "R_min_kpc": 0.0,
                        "R_max_kpc": 16.0,
                        "detected_radius_column": "R_true_kpc",
                        "selection_radius_column": "R_kpc",
                    },
                )
                self.assertEqual(
                    marginalization["parent_prior"]["R_bins_kpc"][-1],
                    16,
                )
                self.assertEqual(
                    cfg["paper"]["recovery"]["R_edges_kpc"][-1],
                    16.0,
                )
                self.assertEqual(
                    (
                        cfg["nested_sampling"]["nlive"],
                        cfg["nested_sampling"]["dlogz"],
                    ),
                    expected_global_nested[name],
                )
                self.assertEqual(
                    cfg["nested_sampling"]["models"],
                    CONTROLLED_MODELS,
                )
                self.assertFalse(
                    cfg["nested_sampling"]["run_prior_sensitivity"],
                )
                self.assertEqual(
                    model_prior_contract(cfg),
                    {
                        "outer_warp_reference_radius_kpc": 20.0,
                        "outer_warp_amplitude_min_kpc": 0.0,
                        "outer_warp_amplitude_max_kpc": 8.0,
                    },
                )
                self.assertEqual(
                    cfg["paper"]["posterior_recovery_model"],
                    "matched_static_warp_flare",
                )
                native_cfg = resolve_catalogue_source(cfg, "lisa_f3_native")
                self.assertEqual(requested_models(native_cfg), [NATIVE_RECOVERY_MODEL])
                self.assertEqual(len(BOUNDS[NATIVE_RECOVERY_MODEL]), 8)
                self.assertEqual(NATIVE_REFERENCE_RADIUS_KPC, 8.178)
                self.assertFalse(native_cfg["native_recovery"]["use_stellar_age"])
                native_validation = native_cfg["selection"]["validation"]
                self.assertTrue(native_validation["pilot_use_selection"])
                self.assertEqual(
                    native_validation["pilot_sampler"],
                    {
                        "nlive": 400,
                        "dlogz": 0.5,
                        "maxcall": None,
                        "maxbatch": 0,
                    },
                )
                self.assertEqual(
                    native_validation["pilot_nested_dir"],
                    "/path/to/pku-workspace/gw_warp_outputs/native/"
                    "lisa_f3/nested_pilot_selection_aware",
                )
                self.assertEqual(
                    native_validation["max_time_grid_loglike_error"],
                    0.25,
                )
                self.assertEqual(cfg["paper"]["main_display_items"], 3)
                self.assertNotIn("intrinsic_structure_analysis", cfg)
                self.assertNotIn("catalogue_comparison", cfg)
                self.assertFalse(
                    marginalization["external_posterior_samples"]["enabled"],
                )
                self.assertTrue(
                    marginalization["external_posterior_samples"]["require_sha256"],
                )
        self.assertFalse((ROOT / "cluster" / "submit_intrinsic_structure.sh").exists())
        self.assertFalse((ROOT / "gw_warp_nnods" / "intrinsic_uncertainty.py").exists())
        self.assertFalse((ROOT / "gw_warp_nnods" / "intrinsic_structure.py").exists())
        upstream = (ROOT / "cluster" / "slurm_publication_upstream.sbatch").read_text(
            encoding="utf-8"
        )
        self.assertIn("#SBATCH --partition=C064M1024G", upstream)
        self.assertTrue((ROOT / "cluster" / "submit_native_recovery.sh").exists())
        self.assertTrue(
            (ROOT / "cluster" / "submit_native_flare_diagnostic.sh").exists()
        )
        flare_diagnostic = native_cfg["native_recovery"]["flare_diagnostic"]
        self.assertEqual(flare_diagnostic["profile_grid_points"], 41)
        self.assertEqual(flare_diagnostic["workers"], 8)
        self.assertGreaterEqual(flare_diagnostic["coordinate_mode_max_sweeps"], 16)
        self.assertLessEqual(
            flare_diagnostic["coordinate_mode_log_tolerance"], 1.0e-3
        )
        self.assertEqual(flare_diagnostic["radial_split_kpc"], 7.4)
        self.assertGreaterEqual(
            flare_diagnostic["joint_8d_optimisation"]["maxiter"], 200
        )
        binwise = flare_diagnostic["binwise_sech2"]
        self.assertTrue(binwise["enabled"])
        self.assertEqual(binwise["height_bounds_kpc"], [0.01, 50.0])
        self.assertGreaterEqual(binwise["coefficient_abs_max_kpc"], 50.0)
        self.assertGreaterEqual(binwise["maxiter"], 500)
        residual_tail = flare_diagnostic["residual_tail"]
        self.assertTrue(residual_tail["enabled"])
        self.assertEqual(
            residual_tail["curve_max_standardized_absolute_residual"], 4.0
        )
        self.assertGreaterEqual(residual_tail["curve_points"], 121)
        self.assertEqual(residual_tail["tail_thresholds"], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(
            residual_tail["absolute_residual_quantiles"], [0.9, 0.95, 0.99]
        )
        self.assertTrue(
            (ROOT / "cluster" / "submit_native_flare_tail_diagnostic.sh").exists()
        )
        vertical_mixture = native_cfg["native_recovery"][
            "vertical_mixture_diagnostic"
        ]
        self.assertTrue(vertical_mixture["enabled"])
        self.assertEqual(vertical_mixture["cross_validation_folds"], 5)
        self.assertEqual(vertical_mixture["workers"], 8)
        self.assertGreaterEqual(
            vertical_mixture["exploratory_thresholds"]["min_scale_ratio"],
            1.5,
        )
        self.assertTrue(
            (
                ROOT
                / "cluster"
                / "submit_native_vertical_mixture_diagnostic.sh"
            ).exists()
        )
        age_provenance = native_cfg["native_recovery"][
            "age_provenance_diagnostic"
        ]
        self.assertTrue(age_provenance["enabled"])
        self.assertEqual(
            age_provenance["age_quantiles"],
            [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        )
        self.assertEqual(age_provenance["cross_validation_folds"], 5)
        self.assertEqual(age_provenance["workers"], 8)
        self.assertTrue(
            (
                ROOT
                / "cluster"
                / "submit_native_age_provenance_diagnostic.sh"
            ).exists()
        )
        analysis_context = native_cfg["native_recovery"]["analysis_context"]
        self.assertTrue(analysis_context["require_diagnostics_for_publication"])
        self.assertEqual(analysis_context["phase_amplitude_min_kpc"], 0.15)
        native_analysis_only = (
            ROOT / "cluster" / "submit_native_analysis_only.sh"
        )
        self.assertTrue(native_analysis_only.exists())
        native_analysis_only_text = native_analysis_only.read_text(encoding="utf-8")
        self.assertIn("cluster/slurm_native_analysis.sbatch", native_analysis_only_text)
        self.assertNotIn("selection_shard.sbatch", native_analysis_only_text)
        self.assertNotIn("slurm_nested_array.sbatch", native_analysis_only_text)
        native_overlap_resume = (
            ROOT / "cluster" / "resume_native_after_selection_overlap.sh"
        )
        self.assertTrue(native_overlap_resume.exists())
        native_overlap_text = native_overlap_resume.read_text(encoding="utf-8")
        self.assertIn("slurm_native_selection_pilot.sbatch", native_overlap_text)
        self.assertIn(
            "cluster/slurm_publication_selection_validate.sbatch",
            native_overlap_text,
        )
        self.assertNotIn("selection_shard.sbatch", native_overlap_text)
        self.assertNotIn("selection_finalize.sbatch", native_overlap_text)
        native_resume = (
            ROOT / "cluster" / "resume_native_after_selection_validate.sh"
        )
        self.assertTrue(native_resume.exists())
        native_resume_text = native_resume.read_text(encoding="utf-8")
        self.assertIn(
            "cluster/slurm_publication_selection_validate.sbatch",
            native_resume_text,
        )
        self.assertIn("cluster/slurm_native_analysis.sbatch", native_resume_text)
        self.assertNotIn("selection_shard.sbatch", native_resume_text)
        self.assertNotIn("selection_finalize.sbatch", native_resume_text)
        self.assertTrue((ROOT / "cluster" / "submit_final_paper_figures.sh").exists())
        analysis_only = (
            ROOT / "cluster" / "submit_asimov_analysis_only.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("cluster/slurm_asimov_analyze.sbatch", analysis_only)
        self.assertNotIn("selection_shard", analysis_only)
        self.assertNotIn("slurm_nested", analysis_only)
        analyze_job = (
            ROOT / "cluster" / "slurm_asimov_analyze.sbatch"
        ).read_text(encoding="utf-8")
        self.assertIn("--action analyze", analyze_job)
        self.assertIn("--action require-pass", analyze_job)

if __name__ == "__main__":
    unittest.main()
