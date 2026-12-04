import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from gw_warp_nnods.selection_evidence_decision import (
    LEGACY_NODE_METADATA_GATE_VERSION,
    make_selection_evidence_decision_audit,
    repair_and_authorize_selection_evidence_decision,
)
from gw_warp_nnods.selection_support import SELECTION_EVIDENCE_GATE_VERSION


class SelectionEvidenceDecisionTests(unittest.TestCase):
    def test_legacy_result_audits_rqmc_ranking_without_using_bad_node_metric(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection = root / "selection"
            pilot = root / "nested_pilot"
            selection.mkdir()
            pilot.mkdir()
            cfg = {
                "output_dir": str(root),
                "publication": {"case": "controlled"},
                "nested_sampling": {
                    "models": ["flat", "matched_flare_only"]
                },
            }
            (selection / "selection_evidence_convergence.json").write_text(
                json.dumps(
                    {
                        "selection_error_gate_scope": (
                            "posterior_weighted_pairwise_log_evidence_differences"
                        ),
                        "selection_evidence_gate_version": (
                            LEGACY_NODE_METADATA_GATE_VERSION
                        ),
                        "all_selection_gates_pass": False,
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {
                        "left_model": "flat",
                        "right_model": "matched_flare_only",
                        "max_node_doubling_absolute_logB_shift": 99.0,
                        "time_grid_absolute_logB_shift": 0.05,
                        "rqmc_95_halfwidth_logB": 2.0,
                        "max_support_quadrature_absolute_logB_shift": 0.05,
                    }
                ]
            ).to_csv(selection / "selection_evidence_convergence.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "model": "flat",
                        "selection_log_evidence_correction_full": -1.0,
                        "selection_reweighted_ess_fraction": 0.9,
                    },
                    {
                        "model": "matched_flare_only",
                        "selection_log_evidence_correction_full": 0.0,
                        "selection_reweighted_ess_fraction": 0.8,
                    },
                ]
            ).to_csv(
                selection / "selection_model_evidence_corrections.csv",
                index=False,
            )
            for model, logz in (("flat", 10.0), ("matched_flare_only", 0.0)):
                (pilot / f"nested_summary_{model}.json").write_text(
                    json.dumps(
                        {
                            "model": model,
                            "pilot_run": True,
                            "scientific_valid": False,
                            "selection_used_in_likelihood": False,
                            "logz": logz,
                            "logzerr": 0.1,
                        }
                    ),
                    encoding="utf-8",
                )

            status = make_selection_evidence_decision_audit(cfg)
            self.assertTrue(status["legacy_node_metadata_bug_present"])
            self.assertFalse(status["resolution_metrics_valid"])
            self.assertTrue(status["all_pair_rankings_stable_rqmc_plus_pilot"])
            self.assertFalse(status["formal_cross_model_evidence_authorized"])
            table = pd.read_csv(
                selection / "selection_evidence_decision_audit.csv"
            )
            self.assertAlmostEqual(
                table.loc[0, "selection_reweighted_pilot_logB"], 9.0
            )
            self.assertTrue(bool(table.loc[0, "ranking_stable_rqmc_plus_pilot"]))
            self.assertTrue(
                bool(
                    table.loc[
                        0, "decision_threshold_stable_rqmc_plus_pilot"
                    ]
                )
            )
            self.assertTrue(
                pd.isna(table.loc[0, "full_conservative_95_allowance_logB"])
            )

    def test_analytic_node_repair_preserves_precision_failure_and_authorizes_decision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection = root / "selection"
            pilot = root / "nested_pilot"
            selection.mkdir()
            pilot.mkdir()
            models = ["flat", "matched_flare_only"]
            cfg = {
                "output_dir": str(root),
                "publication": {"case": "controlled"},
                "nested_sampling": {"models": models},
            }
            common = {
                "selection_error_gate_scope": (
                    "posterior_weighted_pairwise_log_evidence_differences"
                ),
                "selection_evidence_gate_version": (
                    LEGACY_NODE_METADATA_GATE_VERSION
                ),
                "n_resolved": 10,
                "selection_rows_in_radial_domain": 100,
                "max_loglike_error": 0.2,
                "max_rqmc_loglike_error": 0.23,
                "selection_overlap_pass": True,
                "all_selection_gates_pass": False,
                "worst_cases": {},
            }
            (selection / "selection_convergence.json").write_text(
                json.dumps(common), encoding="utf-8"
            )
            (selection / "selection_evidence_convergence.json").write_text(
                json.dumps(common), encoding="utf-8"
            )

            stable_fraction = 0.2

            def legacy_value(correct_value):
                correct_alpha = np.exp(-correct_value / 10.0)
                wrong_alpha = 0.5 * (correct_alpha + stable_fraction)
                return -10.0 * np.log(wrong_alpha)

            rows = []
            for model, full_value, low_value, high_value in (
                ("flat", 10.0, 10.05, 9.95),
                ("matched_flare_only", 0.0, 0.02, -0.02),
            ):
                for point_index, role, mass in (
                    (0, "reference", 0.0),
                    (1, "evidence_quadrature", 0.5),
                    (2, "evidence_quadrature", 0.5),
                ):
                    rows.append(
                        {
                            "model": model,
                            "point_index": point_index,
                            "is_reference": point_index == 0,
                            "support_role": role,
                            "quadrature_mass": mass,
                            "n_resolved": 10,
                            "selection_loglike_full": full_value,
                            "selection_loglike_low": legacy_value(low_value),
                            "selection_loglike_high": legacy_value(high_value),
                            "selection_contrast_full": 0.0,
                        }
                    )
            pd.DataFrame(rows).to_csv(
                selection / "selection_convergence.csv", index=False
            )
            pd.DataFrame(
                [
                    {
                        "left_model": "flat",
                        "right_model": "matched_flare_only",
                        "node_first_half_logB_shift": 99.0,
                        "node_complement_half_logB_shift": -99.0,
                        "max_node_doubling_absolute_logB_shift": 99.0,
                        "time_grid_absolute_logB_shift": 0.05,
                        "rqmc_95_halfwidth_logB": 2.0,
                        "max_support_quadrature_absolute_logB_shift": 0.05,
                        "node_doubling_pass": False,
                        "time_grid_pass": True,
                        "rqmc_uncertainty_pass": False,
                        "support_quadrature_pass": True,
                        "all_pair_gates_pass": False,
                    }
                ]
            ).to_csv(selection / "selection_evidence_convergence.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "model": "flat",
                        "selection_log_evidence_correction_full": 10.0,
                        "selection_log_evidence_correction_node_first_half": 0.0,
                        "selection_log_evidence_correction_node_complement_half": 0.0,
                        "selection_reweighted_ess_fraction": 0.9,
                    },
                    {
                        "model": "matched_flare_only",
                        "selection_log_evidence_correction_full": 0.0,
                        "selection_log_evidence_correction_node_first_half": 0.0,
                        "selection_log_evidence_correction_node_complement_half": 0.0,
                        "selection_reweighted_ess_fraction": 0.9,
                    },
                ]
            ).to_csv(
                selection / "selection_model_evidence_corrections.csv",
                index=False,
            )
            for model, logz in (("flat", 20.0), ("matched_flare_only", 0.0)):
                (pilot / f"nested_summary_{model}.json").write_text(
                    json.dumps(
                        {
                            "model": model,
                            "pilot_run": True,
                            "scientific_valid": False,
                            "selection_used_in_likelihood": False,
                            "logz": logz,
                            "logzerr": 0.1,
                        }
                    ),
                    encoding="utf-8",
                )

            class Dataset:
                pass

            with patch(
                "gw_warp_nnods.selection_evidence_decision."
                "SelectionDataset.from_config",
                return_value=Dataset(),
            ), patch(
                "gw_warp_nnods.selection_evidence_decision."
                "_compact_normalization_metadata",
                return_value={
                    "selection_n_total": 100,
                    "selection_base_stable_sum": {"pdet": 20.0},
                },
            ):
                result = repair_and_authorize_selection_evidence_decision(cfg)

            self.assertFalse(result["absolute_precision_gate_pass"])
            self.assertTrue(result["model_selection_decision_gate_pass"])
            status = json.loads(
                (selection / "selection_convergence.json").read_text()
            )
            self.assertEqual(
                status["selection_evidence_gate_version"],
                SELECTION_EVIDENCE_GATE_VERSION,
            )
            self.assertFalse(status["absolute_precision_gate_pass"])
            self.assertFalse(status["all_selection_gates_pass"])
            self.assertTrue(status["model_selection_decision_gate_pass"])
            self.assertTrue(status["publication_selection_gates_pass"])
            self.assertTrue(status["cross_model_evidence_authorized"])
            self.assertEqual(status["validated_models"], models)
            pair = pd.read_csv(selection / "selection_evidence_convergence.csv")
            self.assertLess(
                float(pair.loc[0, "max_node_doubling_absolute_logB_shift"]),
                0.2,
            )
            self.assertTrue(
                bool(pair.loc[0, "model_selection_decision_pair_pass"])
            )
            self.assertTrue(
                (
                    selection
                    / "selection_convergence_pre_node_half_repair_v3.json"
                ).is_file()
            )


if __name__ == "__main__":
    unittest.main()
