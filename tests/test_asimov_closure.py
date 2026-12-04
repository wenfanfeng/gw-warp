import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gw_warp_nnods.asimov_closure import (
    ASIMOV_CENTRE_TOLERANCE_KPC,
    ASIMOV_CLOSURE_VERSION,
    ASIMOV_MODEL,
    _asimov_contract_payload,
    _closure_gate_fields,
    _contract_payload_fingerprint,
    _observed_centres_within_numerical_tolerance,
    _observed_truth_cartesian_separation,
    _require_matching_asimov_member,
    _standardized_closure_coordinates,
    analyze_asimov_closure,
    asimov_contract_fingerprint,
    prepare_asimov_config,
    require_asimov_closure_pass,
)
from gw_warp_nnods.coordinates import (
    DEFAULT_SUN_POSITION_KPC,
    cyl_to_cart,
    galactic_to_ecliptic,
    galactocentric_to_heliocentric,
    heliocentric_ecliptic_to_galactocentric,
)
from gw_warp_nnods.likelihood import matched_m3_reference_theta, parameter_names
from gw_warp_nnods.plots import CONTROLLED_RECOVERY_PLOT_VERSION, RECOVERY_RESIDUAL_DEFINITION
from gw_warp_nnods.utils import load_config


ROOT = Path(__file__).resolve().parents[1]


class AsimovClosureTests(unittest.TestCase):
    def test_deterministic_coordinate_roundtrip_passes_physical_tolerance(self):
        R_true = np.asarray([0.05, 7.5, 19.5])
        phi_true = np.asarray([0.2, 2.4, 5.8])
        Z_true = np.asarray([-0.3, 0.1, 4.0])
        X_true, Y_true, _ = cyl_to_cart(R_true, phi_true, Z_true)
        distance, longitude, latitude = galactocentric_to_heliocentric(
            X_true,
            Y_true,
            Z_true,
            DEFAULT_SUN_POSITION_KPC,
        )
        theta, phi_ecliptic = galactic_to_ecliptic(longitude, latitude)
        R_observed, phi_observed, Z_observed, _, _ = (
            heliocentric_ecliptic_to_galactocentric(
                distance,
                theta,
                phi_ecliptic,
                DEFAULT_SUN_POSITION_KPC,
            )
        )
        detected = pd.DataFrame(
            {
                "R_true_kpc": R_true,
                "phi_true_rad": phi_true,
                "Z_true_kpc": Z_true,
                "R_observed_kpc": R_observed,
                "phi_observed_rad": phi_observed,
                "Z_observed_kpc": Z_observed,
            }
        )
        separation = _observed_truth_cartesian_separation(detected)
        self.assertGreater(float(np.max(separation)), 1.0e-12)
        self.assertLessEqual(
            float(np.max(separation)), ASIMOV_CENTRE_TOLERANCE_KPC
        )
        passed, maximum = _observed_centres_within_numerical_tolerance(detected)
        self.assertTrue(passed)
        self.assertEqual(maximum, float(np.max(separation)))

    def test_physical_centre_displacement_fails_asimov_tolerance(self):
        detected = pd.DataFrame(
            {
                "R_true_kpc": [8.0],
                "phi_true_rad": [0.3],
                "Z_true_kpc": [0.1],
                "R_observed_kpc": [8.0 + 10.0 * ASIMOV_CENTRE_TOLERANCE_KPC],
                "phi_observed_rad": [0.3],
                "Z_observed_kpc": [0.1],
            }
        )
        separation = _observed_truth_cartesian_separation(detected)
        self.assertGreater(float(separation[0]), ASIMOV_CENTRE_TOLERANCE_KPC)
        passed, maximum = _observed_centres_within_numerical_tolerance(detected)
        self.assertFalse(passed)
        self.assertEqual(maximum, float(separation[0]))

    def test_formal_gate_requires_two_sigma_not_only_three_sigma(self):
        status = _closure_gate_fields(True, False, True)
        self.assertTrue(status["hard_3sigma_gate_pass"])
        self.assertFalse(status["formal_2sigma_gate_pass"])
        self.assertFalse(status["all_closure_gates_pass"])
        self.assertTrue(status["two_to_three_sigma_displacement"])
        self.assertEqual(
            status["closure_assessment"],
            "formal_fail_2to3sigma_displacement",
        )

    def test_prepare_uses_production_contract_and_shared_selection_pool(self):
        cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
        with tempfile.TemporaryDirectory() as temporary:
            cfg["output_dir"] = str(Path(temporary) / "outputs")
            path = prepare_asimov_config(
                ROOT / "configs" / "publication_cluster.yaml", cfg
            )
            member = load_config(path)
            self.assertFalse(
                member["inference"]["simulate_measurement_noise"]
            )
            self.assertEqual(member["nested_sampling"]["nlive"], 800)
            self.assertEqual(member["nested_sampling"]["dlogz"], 0.2)
            self.assertEqual(member["nested_sampling"]["models"], [ASIMOV_MODEL])
            self.assertEqual(
                member["asimov_closure"]["production_contract_fingerprint"],
                asimov_contract_fingerprint(cfg),
            )
            self.assertEqual(
                Path(member["selection"]["injection_pool_path"]).resolve(),
                (
                    Path(cfg["output_dir"])
                    / "selection"
                    / "injection_pool.parquet"
                ).resolve(),
            )

    def test_contract_fingerprint_ignores_later_noisy_pilot_files(self):
        cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
        with tempfile.TemporaryDirectory() as temporary:
            cfg["output_dir"] = str(Path(temporary) / "outputs")
            before = asimov_contract_fingerprint(cfg)
            pilot_dir = Path(cfg["output_dir"]) / "nested_pilot"
            pilot_dir.mkdir(parents=True)
            (pilot_dir / "selection_support_flat.csv").write_text(
                "theta0,logwt\n0.0,0.0\n", encoding="utf-8"
            )
            (pilot_dir / "selection_support_flat.json").write_text(
                '{"new_noisy_pilot": true}', encoding="utf-8"
            )
            self.assertEqual(before, asimov_contract_fingerprint(cfg))

    def test_contract_defaults_are_equivalent_but_real_changes_are_binding(self):
        cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
        original = copy.deepcopy(cfg)
        omitted = copy.deepcopy(cfg)
        for key in (
            "max_support_logevidence_error",
            "min_selection_reweighted_ess_fraction",
        ):
            omitted["selection"]["validation"].pop(key)
        self.assertEqual(
            asimov_contract_fingerprint(cfg), asimov_contract_fingerprint(omitted)
        )
        # The two hashes reported by the old-cluster plotting failure are
        # reproduced exactly, with no edits to scientific settings or receipts.
        self.assertEqual(
            asimov_contract_fingerprint(cfg),
            "3c91afa994243300cb6e722b7523526c390e9ba54dae796f568e066abe5b6736",
        )
        self.assertEqual(
            _contract_payload_fingerprint(
                _asimov_contract_payload(cfg, canonical_defaults=False)
            ),
            "35f30ac1e37ee6bea5e339d75a2365851bf8a5d270cf46f970835162eec2c77c",
        )
        for key, value in (
            ("max_support_logevidence_error", 0.08),
            ("min_selection_reweighted_ess_fraction", 0.5),
            ("max_loglike_error", 0.1),
            ("max_rqmc_loglike_error", 0.15),
        ):
            changed = copy.deepcopy(cfg)
            changed["selection"]["validation"][key] = value
            self.assertNotEqual(
                asimov_contract_fingerprint(cfg), asimov_contract_fingerprint(changed)
            )
        self.assertEqual(cfg, original)

    def test_receipt_accepts_only_equivalent_fingerprint_representations(self):
        cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
        with tempfile.TemporaryDirectory() as temporary:
            cfg["output_dir"] = temporary
            run_root = Path(temporary) / "asimov_hierarchical_closure"
            run_root.mkdir()
            path = run_root / "asimov_closure_status.json"
            for fingerprint in (
                asimov_contract_fingerprint(cfg),
                _contract_payload_fingerprint(
                    _asimov_contract_payload(cfg, canonical_defaults=False)
                ),
            ):
                receipt = {
                    "version": ASIMOV_CLOSURE_VERSION,
                    "production_contract_fingerprint": fingerprint,
                    "all_closure_gates_pass": True,
                }
                path.write_text(json.dumps(receipt), encoding="utf-8")
                before = path.read_bytes()
                self.assertEqual(require_asimov_closure_pass(cfg), receipt)
                self.assertEqual(path.read_bytes(), before)
                changed = copy.deepcopy(cfg)
                changed["nested_sampling"]["nlive"] = 1000
                with self.assertRaises(RuntimeError):
                    require_asimov_closure_pass(changed)
            receipt["all_closure_gates_pass"] = False
            path.write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                require_asimov_closure_pass(cfg)
            receipt["all_closure_gates_pass"] = True
            receipt["production_contract_fingerprint"] = "unverified-hash"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                require_asimov_closure_pass(cfg)

    def test_analysis_cannot_restamp_genuinely_changed_production_settings(self):
        cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
        with tempfile.TemporaryDirectory() as temporary:
            cfg["output_dir"] = temporary
            path = prepare_asimov_config(
                ROOT / "configs" / "publication_cluster.yaml", cfg
            )
            member = load_config(path)
            _require_matching_asimov_member(cfg, member)
            # A title/layout change does not require scientific recomputation.
            cfg["paper"]["title"] = "A new figure title"
            _require_matching_asimov_member(cfg, member)
            status_path = path.parent / "asimov_closure_status.json"
            status_path.write_text('{"previous_receipt": true}', encoding="utf-8")
            before = status_path.read_bytes()
            cfg["nested_sampling"]["nlive"] = 1000
            with self.assertRaisesRegex(RuntimeError, "saved Asimov config.*nested"):
                analyze_asimov_closure(cfg)
            self.assertEqual(status_path.read_bytes(), before)
            self.assertFalse((path.parent / "asimov_M3_parameter_closure.csv").exists())

    def test_analysis_writes_three_sigma_closure_gate(self):
        cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
        with tempfile.TemporaryDirectory() as temporary:
            cfg["output_dir"] = str(Path(temporary) / "outputs")
            member_path = prepare_asimov_config(
                ROOT / "configs" / "publication_cluster.yaml", cfg
            )
            member = load_config(member_path)
            # A historical member omitted the now-explicit default thresholds.
            member["selection"]["validation"].pop("max_support_logevidence_error")
            member["selection"]["validation"].pop("min_selection_reweighted_ess_fraction")
            member_path.write_text(yaml.safe_dump(member), encoding="utf-8")
            nested = Path(member["output_dir"]) / "nested"
            nested.mkdir(parents=True)
            truth = matched_m3_reference_theta()
            rng = np.random.default_rng(123)
            draws = rng.normal(truth, [0.1, 0.08, 0.2, 0.08, 0.2, 0.05], size=(5000, 6))
            samples = pd.DataFrame(
                draws, columns=parameter_names(ASIMOV_MODEL)
            )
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
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                {
                    "R_true_kpc": [8.0, 10.0],
                    "phi_true_rad": [0.1, -0.2],
                    "Z_true_kpc": [0.0, 0.3],
                    "R_observed_kpc": [8.0, 10.0],
                    "phi_observed_rad": [0.1, -0.2],
                    "Z_observed_kpc": [0.0, 0.3],
                    "measurement_realisation": [
                        "deterministic_Network_lnD_theta_phi_nonlinear_to_R_phi_Z"
                    ]
                    * 2,
                }
            ).to_parquet(
                Path(member["output_dir"]) / "detected_with_errors.parquet",
                index=False,
            )
            selection = Path(member["output_dir"]) / "selection"
            selection.mkdir()
            pd.DataFrame(
                {
                    "model": [ASIMOV_MODEL] * 3,
                    "point_index": [0, 1, 2],
                    "is_reference": [True, False, False],
                    "node_doubling_absolute_shift": [0.0, 0.02, 0.03],
                    "time_grid_absolute_shift": [0.0, 0.01, 0.04],
                    "rqmc_95_halfwidth": [0.0, 0.05, 0.06],
                }
            ).to_csv(selection / "selection_convergence.csv", index=False)
            (selection / "selection_convergence.json").write_text(
                json.dumps(
                    {
                        "publication_selection_gates_pass": True,
                        "validated_models": [ASIMOV_MODEL],
                    }
                ),
                encoding="utf-8",
            )
            status = analyze_asimov_closure(cfg)
            self.assertTrue(status["all_closure_gates_pass"])
            self.assertEqual(status["recovery_plot_version"], CONTROLLED_RECOVERY_PLOT_VERSION)
            self.assertEqual(status["recovery_residual_definition"], RECOVERY_RESIDUAL_DEFINITION)
            recovery = pd.read_csv(Path(member["output_dir"]) / "asimov_M3_warp_flare_recovery.csv")
            for name in ("A", "h"):
                np.testing.assert_allclose(
                    recovery[f"{name}_residual_median_kpc"],
                    recovery[f"{name}_median_kpc"] - recovery[f"{name}_injected_kpc"],
                    atol=1.0e-14,
                )
            self.assertTrue(status["hard_3sigma_gate_pass"])
            self.assertTrue(status["formal_2sigma_gate_pass"])
            self.assertTrue(status["two_sigma_review_pass"])
            self.assertFalse(status["manual_scientific_review_required"])
            self.assertTrue(status["all_parameters_truth_in_3sigma"])
            self.assertTrue(
                status["contracts"][
                    "observed_centres_equal_truth_within_numerical_tolerance"
                ]
            )
            self.assertEqual(
                status["observed_truth_cartesian_tolerance_kpc"],
                ASIMOV_CENTRE_TOLERANCE_KPC,
            )
            self.assertEqual(
                status["max_observed_truth_cartesian_separation_kpc"], 0.0
            )
            closure = pd.read_csv(
                Path(member["output_dir"]) / "asimov_M3_parameter_closure.csv"
            )
            self.assertEqual(
                closure.parameter.tolist(), parameter_names(ASIMOV_MODEL)
            )
            centres, lower, upper = _standardized_closure_coordinates(closure)
            np.testing.assert_allclose(
                centres,
                closure.bias_sigma68.to_numpy(dtype=float),
            )
            np.testing.assert_allclose(upper - lower, 2.0)
            expected_products = {
                "asimov_M3_parameter_closure.csv",
                "asimov_M3_parameter_closure.pdf",
                "asimov_M3_posterior_marginals.pdf",
                "asimov_M3_joint_posteriors.pdf",
                "asimov_M3_warp_flare_recovery.csv",
                "asimov_M3_warp_flare_recovery.pdf",
                "asimov_selection_convergence.csv",
                "asimov_selection_convergence.json",
                "asimov_selection_convergence.pdf",
                "asimov_selection_support_points.csv",
                "asimov_closure_status.json",
            }
            self.assertTrue(
                expected_products.issubset(
                    {
                        path.name
                        for path in Path(member["output_dir"]).iterdir()
                    }
                )
            )
            self.assertEqual(
                status["products"]["joint_posteriors_figure"],
                "asimov_M3_joint_posteriors.pdf",
            )
            self.assertTrue(require_asimov_closure_pass(cfg))
            cfg["nested_sampling"]["dlogz"] = 0.1
            with self.assertRaises(RuntimeError):
                require_asimov_closure_pass(cfg)


if __name__ == "__main__":
    unittest.main()
