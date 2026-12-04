import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from gw_warp_nnods.analysis_domain import (
    radial_domain_mask,
    restrict_radial_analysis,
)
from gw_warp_nnods.likelihood import LIKELIHOOD_PAYLOAD_VERSION
from gw_warp_nnods.nested import (
    _require_selection_validation,
    _use_selection_for_run,
)
from gw_warp_nnods.plots import (
    _factorial_evidence_contrasts,
    _format_evidence_uncertainty,
    _prepare_evidence,
)
from gw_warp_nnods.selection_convergence import _parameter_points
from gw_warp_nnods.selection_support import (
    EVIDENCE_QUADRATURE_ROLE,
    PILOT_PARAMETER_DESIGN,
    load_pilot_support_points,
    load_pilot_support_table,
    pilot_support_fingerprint,
    write_pilot_support_points,
)


class RadialAnalysisDomainTests(unittest.TestCase):
    def test_detected_and_selection_rows_use_half_open_r16_domain(self):
        cfg = {
            "analysis": {
                "radial_domain": {
                    "enabled": True,
                    "R_min_kpc": 0.0,
                    "R_max_kpc": 16.0,
                    "detected_radius_column": "R_true_kpc",
                    "selection_radius_column": "R_kpc",
                }
            }
        }
        detected = pd.DataFrame({"R_true_kpc": [0.0, 15.999, 16.0, 18.0]})
        selection = pd.DataFrame({"R_kpc": [0.0, 15.999, 16.0, 18.0]})
        np.testing.assert_array_equal(
            radial_domain_mask(detected, cfg, population="detected"),
            [True, True, False, False],
        )
        self.assertEqual(
            len(restrict_radial_analysis(selection, cfg, population="selection")),
            2,
        )


class FactorialEvidenceContrastTests(unittest.TestCase):
    def test_evidence_uncertainty_uses_one_decimal_place(self):
        self.assertEqual(_format_evidence_uncertainty(5.09835), "5.1")
        self.assertEqual(_format_evidence_uncertainty(0.803751), "0.8")

    def test_full_factorial_contrasts_have_expected_orientation(self):
        evidence = pd.DataFrame(
            {
                "model": [
                    "flat",
                    "matched_flare_only",
                    "matched_warp_only",
                    "matched_static_warp_flare",
                ],
                "logz": [0.0, 10.0, 20.0, 35.0],
                "logzerr": [1.0, 2.0, 3.0, 4.0],
            }
        )
        contrasts = _factorial_evidence_contrasts(evidence)
        self.assertEqual(
            contrasts.key.tolist(),
            [
                "flare_given_flat",
                "warp_given_flat",
                "warp_given_flare",
                "flare_given_warp",
            ],
        )
        np.testing.assert_allclose(contrasts.lnB, [10.0, 20.0, 25.0, 15.0])
        np.testing.assert_allclose(
            contrasts.lnB_error,
            [
                np.hypot(2.0, 1.0),
                np.hypot(3.0, 1.0),
                np.hypot(4.0, 2.0),
                np.hypot(4.0, 3.0),
            ],
        )

    def test_evidence_plot_uses_repaired_full_conservative_delta95(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = root / "nested"
            selection = root / "selection"
            nested.mkdir()
            selection.mkdir()
            evidence_path = nested / "evidence_table.csv"
            audit_path = selection / "selection_evidence_decision_audit.csv"
            pd.DataFrame(
                {
                    "model": ["flat", "matched_static_warp_flare"],
                    "model_label": ["H0", "H3"],
                    "logz": [10.0, 20.0],
                    "logzerr": [0.1, 0.2],
                }
            ).to_csv(evidence_path, index=False)
            components = {
                "rqmc_95_halfwidth_logB": 3.0,
                "pilot_nested_95_halfwidth_logB": 0.4,
                "node_doubling_absolute_logB_shift": 0.3,
                "time_grid_absolute_logB_shift": 0.2,
                "support_quadrature_absolute_logB_shift": 0.1,
            }
            pd.DataFrame(
                [
                    {
                        "left_model": "flat",
                        "right_model": "matched_static_warp_flare",
                        "resolution_metrics_valid": True,
                        **components,
                        "full_conservative_95_allowance_logB": 4.0,
                    }
                ]
            ).to_csv(audit_path, index=False)

            table = _prepare_evidence(evidence_path)
            flat = table.loc[table.model == "flat"].iloc[0]
            reference = table.loc[
                table.model == "matched_static_warp_flare"
            ].iloc[0]
            self.assertAlmostEqual(flat.delta_logZ_err, 4.0)
            self.assertAlmostEqual(
                flat.dynesty_pair_sigma_logB,
                np.hypot(0.1, 0.2),
            )
            for column, expected in components.items():
                self.assertAlmostEqual(flat[column], expected)
            self.assertEqual(
                flat.evidence_error_method,
                "rqmc95_plus_pilot95_plus_absolute_node_time_support",
            )
            self.assertAlmostEqual(reference.delta_logZ_err, 0.0)
            self.assertEqual(reference.evidence_error_method, "reference_identity")


class PilotSelectionSupportTests(unittest.TestCase):
    def _config(self, temporary):
        return {
            "output_dir": temporary,
            "selection": {
                "enabled": True,
                "validation": {
                    "parameter_design": PILOT_PARAMETER_DESIGN,
                    "parameter_points": 4,
                },
            },
            "nested_sampling": {"models": ["flat"]},
        }

    def test_pilot_support_round_trip_and_parameter_design(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = self._config(temporary)
            outdir = Path(temporary) / "nested_pilot"
            samples = pd.DataFrame(
                {
                    "theta0": np.linspace(-0.2, 0.2, 12),
                    "theta1": np.asarray(
                        [-1.1, -1.0, -0.9, -1.4, -1.2, -1.05,
                         -0.95, -0.85, -0.8, -1.15, -1.25, -1.3]
                    ),
                    "logwt": np.zeros(12),
                    "logl": np.linspace(-100.0, -10.0, 12),
                }
            )
            before = pilot_support_fingerprint(cfg, ["flat"])
            write_pilot_support_points(
                samples,
                "flat",
                cfg,
                outdir,
                nested_run_signature="pilot-signature",
                likelihood_payload_version=LIKELIHOOD_PAYLOAD_VERSION,
                nested_patch_version="test-pilot-version",
                selection_used_in_likelihood=True,
            )
            (outdir / "nested_summary_flat.json").write_text(
                json.dumps(
                    {
                        "model": "flat",
                        "pilot_run": True,
                        "scientific_valid": False,
                        "nested_run_signature": "pilot-signature",
                        "likelihood_payload_version": LIKELIHOOD_PAYLOAD_VERSION,
                        "nested_patch_version": "test-pilot-version",
                        "selection_used_in_likelihood": True,
                    }
                ),
                encoding="utf-8",
            )
            points = load_pilot_support_points(cfg, "flat")
            support = load_pilot_support_table(cfg, "flat")
            designed = _parameter_points(cfg, "flat")
            after = pilot_support_fingerprint(cfg, ["flat"])

        evidence = support.support_role == EVIDENCE_QUADRATURE_ROLE
        self.assertEqual(int(evidence.sum()), 4)
        self.assertGreater(len(points), 4)
        self.assertEqual(designed.shape, (len(points) + 1, 2))
        self.assertAlmostEqual(
            support.loc[evidence, "quadrature_mass"].sum(), 1.0
        )
        self.assertEqual(set(support.loc[evidence, "quadrature_half"]), {0, 1})
        self.assertTrue(support.pilot_selection_used_in_likelihood.all())
        self.assertEqual((points[:, 0].min(), points[:, 0].max()), (-0.2, 0.2))
        self.assertEqual((points[:, 1].min(), points[:, 1].max()), (-1.4, -0.8))
        self.assertNotEqual(before, after)

    def test_only_isolated_pilot_may_bypass_selection_gate(self):
        cfg = self._config("/tmp/pilot")
        status = _require_selection_validation(cfg, allow_pilot_bypass=True)
        self.assertTrue(status["pilot_bypass"])
        cfg["selection"]["validation"]["parameter_design"] = "paired_local_sobol_box"
        with self.assertRaisesRegex(ValueError, "only for the isolated"):
            _require_selection_validation(cfg, allow_pilot_bypass=True)

    def test_pilot_support_is_independent_of_unvalidated_selection(self):
        cfg = self._config("/tmp/pilot")
        cfg["selection"]["validation"]["pilot_use_selection"] = False
        self.assertFalse(_use_selection_for_run(cfg, pilot=True))
        self.assertTrue(_use_selection_for_run(cfg, pilot=False))


if __name__ == "__main__":
    unittest.main()
