import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gw_warp_nnods.asimov_closure import (
    ASIMOV_CLOSURE_VERSION,
    ASIMOV_MODEL,
    _closure_table,
    asimov_contract_fingerprint,
    asimov_root,
)
from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.likelihood import matched_m3_reference_theta, parameter_names
from gw_warp_nnods.noisy_m3_analysis import (
    NOISY_M3_ANALYSIS_VERSION,
    analyze_noisy_m3,
    authorize_noisy_m3_selection_from_full_audit,
    prepare_noisy_m3_member_config,
    require_noisy_m3_ready,
)
from gw_warp_nnods.nested import _require_selection_validation
from gw_warp_nnods.plots import CONTROLLED_RECOVERY_PLOT_VERSION, RECOVERY_RESIDUAL_DEFINITION
from gw_warp_nnods.selection import (
    SELECTION_POOL_VERSION,
    selection_full_config_fingerprint,
)
from gw_warp_nnods.utils import load_config


ROOT = Path(__file__).resolve().parents[1]


class NoisyM3AnalysisTests(unittest.TestCase):
    def test_single_noisy_realization_is_diagnostic_not_closure_gate(self):
        cfg = resolve_catalogue_source(
            load_config(ROOT / "configs" / "publication_cluster.yaml")
        )
        with tempfile.TemporaryDirectory() as temporary:
            cfg["output_dir"] = str(Path(temporary) / "outputs")
            root = Path(cfg["output_dir"])
            nested = root / "nested"
            nested.mkdir(parents=True)

            truth = matched_m3_reference_theta()
            rng = np.random.default_rng(8128)
            draws = rng.normal(
                truth + np.asarray([0.01, -0.03, 0.1, 0.02, -0.1, 0.01]),
                [0.08, 0.07, 0.25, 0.09, 0.25, 0.05],
                size=(3000, 6),
            )
            samples = pd.DataFrame(draws, columns=parameter_names(ASIMOV_MODEL))
            for index in range(6):
                samples[f"theta{index}"] = draws[:, index]
            samples["logwt"] = 0.0
            samples["logl"] = -0.5
            samples.to_csv(
                nested / f"nested_samples_{ASIMOV_MODEL}.csv", index=False
            )
            (nested / f"nested_summary_{ASIMOV_MODEL}.json").write_text(
                json.dumps(
                    {
                        "model": ASIMOV_MODEL,
                        "selection_used_in_likelihood": True,
                        "scientific_valid": True,
                        "coordinate_covariance_semantics": "measurement_likelihood",
                        "coordinate_integration_nodes": 1024,
                        "nlive": 800,
                        "dlogz": 0.2,
                        "pilot_run": False,
                    }
                ),
                encoding="utf-8",
            )

            pd.DataFrame(
                {
                    "measurement_realisation": [
                        "gaussian_Network_lnD_theta_phi_full_covariance_nonlinear_to_R_phi_Z"
                    ]
                    * 4,
                    "measurement_seed": [20260701] * 4,
                    "measurement_log_distance_draw_clipped": [False] * 4,
                    "measurement_radial_draw_clipped": [False] * 4,
                }
            ).to_parquet(root / "detected_with_errors.parquet", index=False)
            selection = root / "selection"
            selection.mkdir()
            (selection / "selection_convergence.json").write_text(
                json.dumps(
                    {
                        "publication_selection_gates_pass": True,
                        "models_tested": [ASIMOV_MODEL],
                        "validated_models": [ASIMOV_MODEL],
                        "selection_error_gate_scope": (
                            "within_model_recovery_shape_relative_to_injected_reference"
                        ),
                        "cross_model_evidence_authorized": False,
                        "max_node_doubling_absolute_shift": 0.08,
                        "max_time_grid_absolute_shift": 0.06,
                        "max_rqmc_95_halfwidth": 0.22,
                    }
                ),
                encoding="utf-8",
            )

            asimov_dir = asimov_root(cfg)
            asimov_dir.mkdir()
            asimov_table = _closure_table(samples)
            asimov_table.to_csv(
                asimov_dir / "asimov_M3_parameter_closure.csv", index=False
            )
            (asimov_dir / "asimov_closure_status.json").write_text(
                json.dumps(
                    {
                        "version": ASIMOV_CLOSURE_VERSION,
                        "production_contract_fingerprint": asimov_contract_fingerprint(
                            cfg
                        ),
                        "all_closure_gates_pass": True,
                    }
                ),
                encoding="utf-8",
            )

            status = analyze_noisy_m3(cfg)
            self.assertEqual(status["version"], NOISY_M3_ANALYSIS_VERSION)
            self.assertEqual(status["recovery_plot_version"], CONTROLLED_RECOVERY_PLOT_VERSION)
            self.assertEqual(status["recovery_residual_definition"], RECOVERY_RESIDUAL_DEFINITION)
            recovery = pd.read_csv(root / "noisy_M3_analysis" / "noisy_M3_warp_flare_recovery.csv")
            for name in ("A", "h"):
                np.testing.assert_allclose(
                    recovery[f"{name}_residual_median_kpc"],
                    recovery[f"{name}_median_kpc"] - recovery[f"{name}_injected_kpc"],
                    atol=1.0e-14,
                )
            self.assertTrue(status["all_contracts_pass"])
            self.assertTrue(status["analysis_ready_for_scientific_review"])
            self.assertTrue(
                status["single_realization_truth_coverage_is_diagnostic_only"]
            )
            self.assertFalse(status["estimator_bias_or_coverage_claim_allowed"])
            self.assertTrue(
                status["contracts"]["stochastic_measurement_centres"]
            )
            self.assertEqual(
                require_noisy_m3_ready(cfg)["scientific_status"],
                "formal_noisy_M3_ready_for_review",
            )
            products = status["products"].values()
            for product in products:
                self.assertTrue((root / "noisy_M3_analysis" / product).is_file())

    def test_completed_cross_model_audit_can_authorize_only_m3_posterior(self):
        cfg = resolve_catalogue_source(
            load_config(ROOT / "configs" / "publication_cluster.yaml")
        )
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            cfg["output_dir"] = str(temporary / "outputs")
            cfg["selection"]["validation"]["parameter_design"] = (
                "per_model_antithetic_prior_sobol"
            )
            config_path = temporary / "publication.yaml"
            config_path.write_text(
                yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
            )
            member_path = prepare_noisy_m3_member_config(config_path, cfg)
            member_cfg = load_config(member_path)
            self.assertEqual(
                member_cfg["nested_sampling"]["models"], [ASIMOV_MODEL]
            )

            selection = Path(cfg["output_dir"]) / "selection"
            selection.mkdir(parents=True)
            table = pd.DataFrame(
                [
                    {
                        "model": ASIMOV_MODEL,
                        "point_index": 0,
                        "is_reference": True,
                        "node_doubling_absolute_shift": 0.0,
                        "time_grid_absolute_shift": 0.0,
                        "rqmc_95_halfwidth": 0.0,
                    },
                    {
                        "model": ASIMOV_MODEL,
                        "point_index": 1,
                        "is_reference": False,
                        "node_doubling_absolute_shift": 0.0574,
                        "time_grid_absolute_shift": 0.0390,
                        "rqmc_95_halfwidth": 0.1492,
                    },
                    {
                        "model": "flat",
                        "point_index": 1,
                        "is_reference": False,
                        "node_doubling_absolute_shift": 2.34,
                        "time_grid_absolute_shift": 0.16,
                        "rqmc_95_halfwidth": 4.0,
                    },
                ]
            )
            table.to_csv(selection / "selection_convergence.csv", index=False)
            source_status = {
                "selection_pool_version": SELECTION_POOL_VERSION,
                "selection_config_fingerprint": "full-cross-model-audit",
                "selection_full_config_fingerprint": (
                    selection_full_config_fingerprint(member_cfg)
                ),
                "selection_error_gate_scope": (
                    "all_pairwise_cross_model_evidence_support_differences"
                ),
                "parameter_design": "per_model_antithetic_prior_sobol",
                "models_tested": ["flat", ASIMOV_MODEL],
                "validated_models": [],
                "model_gate_summary": {
                    ASIMOV_MODEL: {
                        "parameter_points_tested": 1,
                        "max_node_doubling_absolute_shift": 0.0574,
                        "max_time_grid_absolute_shift": 0.0390,
                        "max_rqmc_95_halfwidth": 0.1492,
                        "reference_shape_diagnostic_pass": True,
                        "cross_model_evidence_gate_pass": False,
                        "all_selection_gates_pass": False,
                    }
                },
                "all_selection_gates_pass": False,
                "publication_selection_gates_pass": False,
                "max_node_doubling_absolute_shift": 2.34,
                "max_time_grid_absolute_shift": 0.16,
                "max_rqmc_95_halfwidth": 4.0,
                "table": "selection_convergence.csv",
            }
            (selection / "selection_convergence.json").write_text(
                json.dumps(source_status), encoding="utf-8"
            )

            status = authorize_noisy_m3_selection_from_full_audit(
                cfg, member_cfg
            )
            self.assertTrue(status["all_selection_gates_pass"])
            self.assertEqual(status["validated_models"], [ASIMOV_MODEL])
            self.assertFalse(status["cross_model_evidence_authorized"])
            self.assertAlmostEqual(status["max_rqmc_95_halfwidth"], 0.1492)
            self.assertTrue(
                (selection / "selection_convergence_m3_posterior.json").is_file()
            )
            self.assertTrue(
                next(selection.glob("selection_convergence_cross_model_*.json"))
            )
            filtered = pd.read_csv(selection / "selection_convergence.csv")
            self.assertEqual(set(filtered.model), {ASIMOV_MODEL})
            self.assertEqual(
                _require_selection_validation(member_cfg)["validated_models"],
                [ASIMOV_MODEL],
            )


if __name__ == "__main__":
    unittest.main()
