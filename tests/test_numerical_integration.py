import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from gw_warp_nnods.likelihood import (
    LikelihoodPayload,
    OUTER_WARP_AMPLITUDE_MAX_KPC,
    OUTER_WARP_REFERENCE_RADIUS_KPC,
    _coordinate_standard_normal_nodes,
    _parent_prior_log_weights,
    build_likelihood_payload,
    coefficient_to_outer_amplitude,
    crossfit_parent_detection_control,
    likelihood_config_fingerprint,
    log_alpha,
    log_population_density_Z,
    loglike_resolved,
    parameter_names,
    prior_transform,
    selection_active_parent_rows,
    z_h_model,
)
from gw_warp_nnods.selection import (
    SELECTION_POOL_VERSION,
    SELECTION_RQMC_METHOD,
    _log_prior_predictive_proposal,
    _log_sech2_proposal,
    _clean_selection_evaluation_input,
    _proposal_components,
    _rqmc_parent_census,
    _rqmc_parent_census_range,
    _selection_analysis_parents,
    selection_coarse_config_fingerprint,
    selection_config_fingerprint,
    selection_full_config_fingerprint,
)
from gw_warp_nnods.selection_convergence import (
    DEFAULT_MAX_LOGLIKE_ERROR,
    DEFAULT_MAX_RQMC_LOGLIKE_ERROR,
    PRIOR_PARAMETER_DESIGN,
    _archive_previous_validation,
    _controlled_likelihood_view,
    _cross_model_gate_metrics,
    _evidence_integrated_cross_model_gate_metrics,
    _native_posterior_shape_gate_metrics,
    _parameter_points,
    _selection_node_half,
    run_selection_convergence,
    selection_loglike_tolerances,
    selection_time_grid_tolerance,
)
from gw_warp_nnods.fisher import _row_at_cosi
from gw_warp_nnods.tdi_gwspace import (
    GWSpaceTDIBackend,
    YEAR_S,
    carrier_phase_shifted_row,
    quadrature_mean_product,
)


def _publication_selection_config(seed=3):
    return {
        "random_seed": seed,
        "publication": {"case": "controlled"},
        "selection": {
            "proposal": "case_specific_prior_predictive_defensive_mixture",
            "proposal_mixture": {
                "components": 64,
                "defensive_components": 8,
                "anchor_seed_offset": 424242,
            },
            "information_quality": {"enabled": False},
        },
        "nested_sampling": {
            "models": [
                "flat",
                "matched_flare_only",
                "matched_warp_only",
                "matched_static_warp_flare",
            ],
            "model_priors": {
                "outer_warp_reference_radius_kpc": 20.0,
                "outer_warp_amplitude_min_kpc": 0.0,
                "outer_warp_amplitude_max_kpc": 8.0,
            }
        },
        "observing": {},
        "fisher": {},
    }


class CoordinateIntegrationTests(unittest.TestCase):
    def test_native_shape_gate_removes_only_posterior_common_mode(self):
        roles = ["evidence_quadrature"] * 4 + ["shape_diagnostic"]
        table = pd.DataFrame(
            {
                "model": ["native_twisted_warp_flare"] * 5,
                "point_index": np.arange(1, 6),
                "support_role": roles,
                "quadrature_mass": [0.25, 0.25, 0.25, 0.25, 0.0],
                "pilot_selection_used_in_likelihood": [False] * 5,
                "selection_loglike_full": np.zeros(5),
                "selection_loglike_low": [
                    10.01,
                    9.99,
                    10.02,
                    9.98,
                    15.0,
                ],
                "selection_loglike_high": [
                    -6.98,
                    -7.02,
                    -6.99,
                    -7.01,
                    -12.0,
                ],
                "selection_loglike_time_coarse": [
                    9.05,
                    8.95,
                    9.10,
                    8.90,
                    14.0,
                ],
            }
        )
        scramble_common = np.asarray([-3.0, -1.0, 1.0, 3.0])
        fixed_shape = np.asarray([0.02, -0.02, 0.01, -0.01, 4.0])
        replicates = fixed_shape[:, None] + scramble_common[None, :]
        result = _native_posterior_shape_gate_metrics(
            table,
            replicates,
            2.0,
            resolution_tolerance=0.2,
            rqmc_tolerance=0.23,
        )
        self.assertTrue(result["node_doubling_pass"])
        self.assertTrue(result["time_grid_pass"])
        self.assertTrue(result["rqmc_uncertainty_pass"])
        self.assertEqual(result["binding_points"], 4)
        self.assertEqual(result["tail_diagnostic_points"], 1)
        self.assertLessEqual(result["max_time_grid_absolute_shift"], 0.1)
        self.assertAlmostEqual(result["max_rqmc_95_halfwidth"], 0.0)
        audited = result["table"]
        self.assertTrue(audited.loc[:3, "native_shape_gate_binding"].all())
        self.assertFalse(
            bool(audited.loc[4, "native_shape_gate_binding"])
        )
        self.assertGreater(
            audited.loc[
                4,
                "native_time_common_mode_removed_absolute_shift",
            ],
            0.2,
        )

    def test_native_selection_aware_support_is_not_reweighted_twice(self):
        table = pd.DataFrame(
            {
                "model": ["native_twisted_warp_flare"] * 4,
                "point_index": np.arange(1, 5),
                "support_role": ["evidence_quadrature"] * 4,
                "quadrature_mass": [0.25] * 4,
                "pilot_selection_used_in_likelihood": [True] * 4,
                "selection_loglike_full": [-12.0, -3.0, 5.0, 14.0],
                "selection_loglike_low": [-11.99, -2.99, 5.01, 14.01],
                "selection_loglike_high": [-12.01, -3.01, 4.99, 13.99],
                "selection_loglike_time_coarse": [
                    -11.98,
                    -2.98,
                    5.02,
                    14.02,
                ],
            }
        )
        replicate_offsets = np.asarray([-0.02, -0.01, 0.01, 0.02])
        replicates = (
            table.selection_loglike_full.to_numpy()[:, None]
            + replicate_offsets[None, :]
        )
        result = _native_posterior_shape_gate_metrics(
            table,
            replicates,
            2.0,
            resolution_tolerance=0.2,
            rqmc_tolerance=0.23,
        )
        self.assertTrue(result["pilot_selection_used_in_likelihood"])
        self.assertEqual(
            result["selection_overlap_mode"],
            "selection_aware_pilot_no_reweighting",
        )
        self.assertAlmostEqual(result["posterior_reweighted_ess"], 4.0)
        self.assertAlmostEqual(
            result["posterior_reweighted_ess_fraction"], 1.0
        )
        np.testing.assert_allclose(
            result["table"].native_selection_posterior_weight,
            np.full(4, 0.25),
        )

    def test_scrambled_sobol_is_reproducible_and_normalized(self):
        cfg = {"random_seed": 7}
        marginalization = {
            "method": "scrambled_sobol",
            "scrambled_sobol": {
                "scrambles": 4,
                "nodes_per_scramble": 8,
                "seed_offset": 11,
            },
        }
        first = _coordinate_standard_normal_nodes(marginalization, cfg)
        second = _coordinate_standard_normal_nodes(marginalization, cfg)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(first[0].shape, (32, 3))
        self.assertTrue(np.isfinite(first[0]).all())
        self.assertAlmostEqual(float(np.exp(first[1]).sum()), 1.0)
        self.assertTrue(first[2].startswith("scrambled_Sobol_normal"))

    def test_nodes_per_scramble_must_be_power_of_two(self):
        with self.assertRaises(ValueError):
            _coordinate_standard_normal_nodes(
                {
                    "method": "scrambled_sobol",
                    "scrambled_sobol": {"scrambles": 4, "nodes_per_scramble": 12},
                },
                {},
            )

    def test_likelihood_fingerprint_changes_with_node_count(self):
        low = {
            "inference": {
                "coordinate_marginalization": {
                    "method": "scrambled_sobol",
                    "scrambled_sobol": {"scrambles": 8, "nodes_per_scramble": 128},
                }
            }
        }
        high = {
            "inference": {
                "coordinate_marginalization": {
                    "method": "scrambled_sobol",
                    "scrambled_sobol": {"scrambles": 8, "nodes_per_scramble": 256},
                }
            }
        }
        self.assertNotEqual(
            likelihood_config_fingerprint(low),
            likelihood_config_fingerprint(high),
        )

    def test_zero_parent_support_is_a_hard_failure(self):
        det = pd.DataFrame(
            {
                "age_Gyr": [5.0],
                "f_gw": [0.002],
                "mass_1": [0.6],
                "mass_2": [0.3],
            }
        )
        parent = pd.DataFrame(
            {
                "age_Gyr": [5.0, 6.0],
                "f_gw": [0.002, 0.0021],
                "mass_1": [0.6, 0.65],
                "mass_2": [0.3, 0.32],
                "R_kpc": [8.0, 9.0],
                "phi_rad": [0.1, 0.2],
            }
        )
        cfg = {
            "inference": {
                "coordinate_marginalization": {
                    "parent_prior": {
                        "R_bins_kpc": [0.0, 20.0],
                        "phi_bins": 4,
                        "age_bins_Gyr": [0.0, 15.0],
                        "frequency_quantile_bins": 1,
                        "chirp_mass_quantile_bins": 1,
                        "outside_domain": "zero",
                    }
                }
            }
        }
        with self.assertRaisesRegex(ValueError, "zero support"):
            _parent_prior_log_weights(
                det,
                parent,
                np.asarray([[21.0, 22.0]]),
                np.asarray([[0.1, 0.2]]),
                np.log(np.asarray([[10.0, 11.0]])),
                np.asarray([[1.0, 1.1]]),
                np.log(np.asarray([0.5, 0.5])),
                cfg,
            )

    def test_event_only_payload_uses_intrinsic_parent_catalogue(self):
        det = pd.DataFrame(
            {
                "R_observed_kpc": [8.0],
                "phi_observed_rad": [0.2],
                "Z_observed_kpc": [0.0],
                "sigma_Z_kpc": [0.1],
                "age_Gyr": [5.0],
                "f_gw": [0.002],
                "mass_1": [0.6],
                "mass_2": [0.3],
                "ln_distance_observed": [np.log(8.0)],
                "theta_observed_rad": [np.pi / 2.0],
                "phi_ecl_observed_rad": [0.0],
                "cov_lnD_lnD_Network": [0.0],
                "cov_lnD_theta_Network": [0.0],
                "cov_lnD_phi_Network": [0.0],
                "cov_theta_theta_Network": [0.0],
                "cov_theta_phi_Network": [0.0],
                "cov_phi_phi_Network": [0.0],
            }
        )
        parent = pd.DataFrame(
            {
                "R_original_kpc": [7.5, 8.0, 8.5, 9.0],
                "phi_rad": [0.0, 0.2, 0.4, 0.6],
                "age_Gyr": [4.0, 5.0, 6.0, 7.0],
                "f_gw": [0.0018, 0.0020, 0.0022, 0.0024],
                "mass_1": [0.6] * 4,
                "mass_2": [0.3] * 4,
            }
        )
        cfg = {
            "random_seed": 1,
            "inference": {
                "coordinate_marginalization": {
                    "enabled": True,
                    "method": "scrambled_sobol",
                    "scrambled_sobol": {
                        "scrambles": 2,
                        "nodes_per_scramble": 2,
                    },
                    "parent_prior": {
                        "enabled": True,
                        "strict": True,
                        "R_bins_kpc": [0.0, 16.0],
                        "phi_bins": 4,
                        "age_bins_Gyr": [0.0, 15.0],
                        "frequency_quantile_bins": 1,
                        "chirp_mass_quantile_bins": 1,
                        "outside_domain": "zero",
                    },
                }
            },
            "selection": {"information_quality": {"enabled": False}},
            "spatial_model": {"sun_position_kpc": [0.0, 0.0, 0.0]},
            "nested_sampling": {"likelihood_cache": {"enabled": False}},
        }

        payload = build_likelihood_payload(
            det,
            None,
            cfg,
            parent_population=parent,
        )

        self.assertFalse(payload.has_selection)
        self.assertEqual(payload.coordinate_R_samples.shape, (1, 4))
        self.assertTrue(
            payload.parent_prior_method.startswith("empirical_hist_p0")
        )

    def test_source_chunking_preserves_likelihood(self):
        samples_r = np.asarray([[8.0, 8.2], [9.0, 9.2], [10.0, 10.2]])
        samples_phi = np.zeros_like(samples_r)
        samples_z = np.asarray([[0.1, 0.2], [-0.1, 0.0], [0.3, 0.4]])
        common = dict(
            R=np.asarray([8.1, 9.1, 10.1]),
            phi=np.zeros(3),
            Z=np.asarray([0.15, -0.05, 0.35]),
            sigma_Z=np.full(3, 0.1),
            coordinate_R_samples=samples_r,
            coordinate_phi_samples=samples_phi,
            coordinate_Z_samples=samples_z,
            coordinate_log_weights=np.log(np.full((3, 2), 0.5)),
        )
        one = LikelihoodPayload(**common, coordinate_source_chunk_size=1)
        all_at_once = LikelihoodPayload(**common, coordinate_source_chunk_size=20)
        theta = np.asarray([0.0, np.log(0.3)])
        self.assertAlmostEqual(
            loglike_resolved(theta, "flat", one, use_selection=False),
            loglike_resolved(theta, "flat", all_at_once, use_selection=False),
            places=12,
        )


class SelectionDesignTests(unittest.TestCase):
    def test_compact_node_half_rescales_normalization_and_stable_sum(self):
        rows = []
        theta = np.asarray([0.0, np.log(0.3)])
        for scramble in range(4):
            for parent in range(3):
                for node in range(4):
                    pdet = (
                        0.0
                        if parent == 0
                        else 1.0
                        if parent == 1
                        else float(node % 2)
                    )
                    rows.append(
                        {
                            "R_kpc": 8.0,
                            "phi_rad": 0.1,
                            "Z_kpc": 0.0,
                            "pdet": pdet,
                            "selection_parent_index": parent,
                            "selection_rqmc_scramble": scramble,
                            "selection_rqmc_node_within_scramble": node,
                        }
                    )
        full = pd.DataFrame(rows)
        full["logq_Z"] = log_population_density_Z(
            theta,
            "flat",
            full.R_kpc.to_numpy(),
            full.phi_rad.to_numpy(),
            full.Z_kpc.to_numpy(),
        )
        compact = full.loc[full.selection_parent_index == 2].reset_index(
            drop=True
        )
        compact.attrs = {
            "selection_dataset": True,
            "selection_n_total": 48,
            "selection_n_total_by_scramble": {index: 12 for index in range(4)},
            "selection_base_stable_sum": {"pdet": 16.0},
            "selection_base_stable_sum_by_scramble": {
                "pdet": {index: 4.0 for index in range(4)}
            },
            "selection_dataset_manifest": {"parent_count": 3},
        }
        low_mask = (
            compact.selection_rqmc_node_within_scramble.to_numpy(dtype=int) < 2
        )
        half = _selection_node_half(compact, low_mask)
        self.assertEqual(half.attrs["selection_n_total"], 24)
        self.assertEqual(
            half.attrs["selection_n_total_by_scramble"],
            {index: 6 for index in range(4)},
        )
        self.assertEqual(half.attrs["selection_base_stable_sum"]["pdet"], 8.0)
        self.assertEqual(
            half.attrs["selection_base_stable_sum_by_scramble"]["pdet"],
            {index: 2.0 for index in range(4)},
        )

        controlled = _controlled_likelihood_view(half, "pdet")
        raw_half = full.loc[
            full.selection_rqmc_node_within_scramble.to_numpy(dtype=int) < 2
        ].reset_index(drop=True)
        self.assertAlmostEqual(
            log_alpha(theta, "flat", controlled),
            log_alpha(theta, "flat", raw_half),
            places=14,
        )

    def test_previous_selection_failure_is_archived_by_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "selection_convergence.json").write_text(
                '{"selection_full_config_fingerprint": "abcdef1234567890"}',
                encoding="utf-8",
            )
            (root / "selection_convergence.csv").write_text(
                "value\n0.183952\n",
                encoding="utf-8",
            )
            _archive_previous_validation(root)
            self.assertTrue(
                (
                    root
                    / "selection_convergence_previous_abcdef1234567890.json"
                ).is_file()
            )
            self.assertTrue(
                (
                    root
                    / "selection_convergence_previous_abcdef1234567890.csv"
                ).is_file()
            )

    def test_rqmc_tolerance_is_independent_of_resolution_tolerance(self):
        self.assertEqual(DEFAULT_MAX_LOGLIKE_ERROR, 0.1)
        self.assertEqual(DEFAULT_MAX_RQMC_LOGLIKE_ERROR, 0.15)
        self.assertEqual(selection_loglike_tolerances({}), (0.1, 0.15))
        self.assertEqual(
            selection_loglike_tolerances(
                {"selection": {"validation": {"max_loglike_error": 0.08}}}
            ),
            (0.08, 0.08),
        )
        self.assertEqual(
            selection_loglike_tolerances(
                {
                    "selection": {
                        "validation": {
                            "max_loglike_error": 0.1,
                            "max_rqmc_loglike_error": 0.15,
                        }
                    }
                }
            ),
            (0.1, 0.15),
        )
        self.assertEqual(selection_time_grid_tolerance({}), 0.1)
        self.assertEqual(
            selection_time_grid_tolerance(
                {
                    "selection": {
                        "validation": {
                            "max_loglike_error": 0.2,
                            "max_time_grid_loglike_error": 0.25,
                        }
                    }
                }
            ),
            0.25,
        )

    def test_cross_model_gate_uses_pairwise_selection_errors(self):
        table = pd.DataFrame(
            {
                "model": ["flat", "matched_flare_only", "matched_warp_only"],
                "point_index": [1, 1, 1],
                "selection_loglike_full": [10.0, 20.0, 30.0],
                "selection_loglike_low": [10.0, 20.03, 30.09],
                "selection_loglike_high": [10.0, 19.98, 29.96],
                "selection_loglike_time_coarse": [10.0, 20.05, 29.94],
            }
        )
        delete_one = np.asarray(
            [
                [10.0, 10.0, 10.0, 10.0],
                [20.01, 19.99, 20.01, 19.99],
                [29.98, 30.02, 29.98, 30.02],
            ]
        )
        metrics = _cross_model_gate_metrics(table, delete_one, 2.0)
        self.assertAlmostEqual(
            metrics["max_node_doubling_absolute_shift"],
            0.09,
        )
        self.assertAlmostEqual(
            metrics["max_time_grid_absolute_shift"],
            0.11,
        )
        self.assertAlmostEqual(
            metrics["max_rqmc_95_halfwidth"],
            2.0 * np.sqrt(0.0027),
        )

    def test_coarse_grid_input_drops_full_grid_decisions(self):
        stale = pd.DataFrame(
            {
                "selection_injection_id": [0],
                "distance_kpc": [8.0],
                "chirp_mass_msun": [0.3],
                "rho_network": [99.0],
                "detected_network": [True],
                "sigma_fdot_Network": [1.0e-18],
                "fractional_distance_error_Network": [0.1],
                "fisher_schema_version": ["old"],
                "pdet": [1.0],
                "pdet_time_coarse": [1.0],
                "R_observed_kpc": [8.1],
                "rho_network__dup1": [1.0],
            }
        )
        clean = _clean_selection_evaluation_input(stale)
        self.assertEqual(
            set(clean),
            {"selection_injection_id", "distance_kpc", "chirp_mass_msun"},
        )

    def test_parent_census_has_equal_nested_rqmc_counts(self):
        cfg = {
            "random_seed": 9,
            "selection": {
                "integration": {
                    "method": "parent_stratified_digitally_shifted_sobol",
                    "nodes_per_parent": 16,
                    "scrambles": 4,
                }
            },
        }
        first = _rqmc_parent_census(7, cfg)
        second = _rqmc_parent_census(7, cfg)
        for left, right in zip(first[:4], second[:4]):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(first[4:], (16, 4))
        np.testing.assert_array_equal(np.bincount(first[0]), np.full(7, 16))
        self.assertTrue(((first[1] > 0.0) & (first[1] < 1.0)).all())
        parent = first[0]
        scramble = first[2]
        # Independent parent shifts must not give different parents identical
        # nuisance nets inside the same global replicate.
        first_parent = first[1][(parent == 0) & (scramble == 0)]
        second_parent = first[1][(parent == 1) & (scramble == 0)]
        self.assertFalse(np.array_equal(first_parent, second_parent))

    def test_parent_census_is_identical_across_shard_counts(self):
        cfg = {
            "random_seed": 9,
            "selection": {
                "integration": {
                    "method": "parent_stratified_digitally_shifted_sobol",
                    "nodes_per_parent": 16,
                    "scrambles": 4,
                }
            },
        }
        full = _rqmc_parent_census_range(11, cfg, 0, 11)
        for shard_count in (1, 4, 7):
            pieces = [
                _rqmc_parent_census_range(
                    11,
                    cfg,
                    11 * shard // shard_count,
                    11 * (shard + 1) // shard_count,
                )
                for shard in range(shard_count)
            ]
            for field in range(4):
                np.testing.assert_array_equal(
                    np.concatenate([part[field] for part in pieces]),
                    full[field],
                )
        parent, _, scramble, node, nodes, scrambles = full
        nodes_per_scramble = nodes // scrambles
        injection_id = (
            (parent * scrambles + scramble) * nodes_per_scramble + node
        )
        np.testing.assert_array_equal(
            injection_id,
            np.arange(11 * nodes, dtype=np.int64),
        )

    def test_selection_fingerprint_includes_rqmc_seed(self):
        first = _publication_selection_config(1)
        second = _publication_selection_config(2)
        self.assertNotEqual(
            selection_config_fingerprint(first),
            selection_config_fingerprint(second),
        )

    def test_explicit_selection_seed_is_independent_of_catalogue_seed(self):
        first = _publication_selection_config(1)
        second = _publication_selection_config(2)
        first["selection"]["random_seed"] = 77
        second["selection"]["random_seed"] = 77
        self.assertEqual(
            selection_full_config_fingerprint(first),
            selection_full_config_fingerprint(second),
        )
        np.testing.assert_array_equal(
            _rqmc_parent_census(5, first)[1],
            _rqmc_parent_census(5, second)[1],
        )

    def test_radial_domain_changes_full_pool_and_filters_complete_parents(self):
        r16 = _publication_selection_config(5)
        r20 = _publication_selection_config(5)
        r16["analysis"] = {
            "radial_domain": {
                "enabled": True,
                "R_min_kpc": 0.0,
                "R_max_kpc": 16.0,
            }
        }
        r20["analysis"] = {
            "radial_domain": {
                "enabled": True,
                "R_min_kpc": 0.0,
                "R_max_kpc": 20.0,
            }
        }
        self.assertNotEqual(
            selection_full_config_fingerprint(r16),
            selection_full_config_fingerprint(r20),
        )
        parents = pd.DataFrame(
            {
                "R_kpc": [0.0, 15.999, 16.0, 19.0],
                "phi_rad": [0.0, 0.1, 0.2, 0.3],
            }
        )
        selected = _selection_analysis_parents(parents, r16)
        np.testing.assert_array_equal(selected.R_kpc.to_numpy(), [0.0, 15.999])

    def test_validation_only_changes_reuse_expensive_fisher_cache(self):
        baseline = _publication_selection_config(5)
        baseline["selection"]["validation"] = {
            "coarse_time_samples": 2048,
            "parameter_points": 32,
            "max_loglike_error": 0.08,
        }
        tolerance = _publication_selection_config(5)
        tolerance["selection"]["validation"] = {
            "coarse_time_samples": 2048,
            "parameter_points": 64,
            "max_loglike_error": 0.04,
        }
        coarse_grid = _publication_selection_config(5)
        coarse_grid["selection"]["validation"] = {
            "coarse_time_samples": 1024,
            "parameter_points": 32,
            "max_loglike_error": 0.08,
        }
        self.assertEqual(
            selection_full_config_fingerprint(baseline),
            selection_full_config_fingerprint(tolerance),
        )
        self.assertEqual(
            selection_coarse_config_fingerprint(baseline),
            selection_coarse_config_fingerprint(tolerance),
        )
        self.assertNotEqual(
            selection_config_fingerprint(baseline),
            selection_config_fingerprint(tolerance),
        )
        self.assertEqual(
            selection_full_config_fingerprint(baseline),
            selection_full_config_fingerprint(coarse_grid),
        )
        self.assertNotEqual(
            selection_coarse_config_fingerprint(baseline),
            selection_coarse_config_fingerprint(coarse_grid),
        )

    def test_bounded_outer_amplitude_prior_has_physical_endpoint(self):
        theta = prior_transform(
            np.asarray([0.5, 0.5, 1.0, 0.8, 0.4, 0.7]),
            "matched_static_warp_flare",
        )
        self.assertEqual(theta[2], OUTER_WARP_AMPLITUDE_MAX_KPC)
        mu, _ = z_h_model(
            theta,
            "matched_static_warp_flare",
            np.asarray([OUTER_WARP_REFERENCE_RADIUS_KPC]),
            np.asarray([theta[5] + 0.5 * np.pi]),
        )
        self.assertAlmostEqual(float(mu[0] - theta[0]), theta[2], places=12)
        self.assertAlmostEqual(
            float(coefficient_to_outer_amplitude(0.090, 1.40, 7.358)),
            3.138951531572607,
            places=12,
        )

    def test_prior_predictive_proposal_is_reproducible_and_finite(self):
        cfg = _publication_selection_config(11)
        first_theta, first_models = _proposal_components(cfg)
        second_theta, second_models = _proposal_components(cfg)
        np.testing.assert_array_equal(first_theta, second_theta)
        np.testing.assert_array_equal(first_models, second_models)
        R = np.asarray([5.0, 10.0, 15.0, 20.0])
        phi = np.asarray([-2.0, -0.5, 0.7, 2.1])
        Z = np.asarray([-3.0, -0.1, 2.0, 7.0])
        logq = _log_prior_predictive_proposal(
            Z,
            R,
            phi,
            first_theta,
            first_models,
        )
        chunked_logq = _log_prior_predictive_proposal(
            Z,
            R,
            phi,
            first_theta,
            first_models,
            chunk_size=2,
        )
        np.testing.assert_array_equal(logq, chunked_logq)
        self.assertTrue(np.isfinite(logq).all())
        self.assertEqual(len(first_theta), 64)
        self.assertIn("flat", set(first_models))
        self.assertIn("matched_warp_only", set(first_models))
        self.assertIn("matched_static_warp_flare", set(first_models))
        broad = [
            first_theta[index, 1]
            for index, model in enumerate(first_models)
            if model == "flat" and np.isclose(first_theta[index, 1], np.log(20.0))
        ]
        self.assertTrue(broad)

    def test_grouped_proposal_density_matches_explicit_component_sum(self):
        publication = _publication_selection_config(31)
        R = np.asarray([7.5, 10.0, 15.5])
        phi = np.asarray([-1.2, 0.3, 2.4])
        Z = np.asarray([-0.4, 0.1, 1.7])
        theta, models = _proposal_components(publication)
        explicit = []
        for index, model in enumerate(models):
            dimension = len(parameter_names(str(model)))
            mu, h = z_h_model(
                theta[index, :dimension],
                str(model),
                R,
                phi,
            )
            explicit.append(_log_sech2_proposal(Z, h, mu))
        expected = (
            np.logaddexp.reduce(np.vstack(explicit), axis=0)
            - np.log(len(models))
        )
        actual = _log_prior_predictive_proposal(
            Z,
            R,
            phi,
            theta,
            models,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.0,
            atol=2.0e-15,
        )

    def test_selection_gate_audits_nodes_scrambles_and_time_grid(self):
        cfg = _publication_selection_config(3)
        cfg["nested_sampling"]["models"] = ["matched_static_warp_flare"]
        cfg["selection"]["validation"] = {
            "strict": True,
            "parameter_design": PRIOR_PARAMETER_DESIGN,
            "parameter_points": 2,
            "max_loglike_error": 1.0e9,
        }
        fingerprint = selection_config_fingerprint(cfg)
        full_fingerprint = selection_full_config_fingerprint(cfg)
        coarse_fingerprint = selection_coarse_config_fingerprint(cfg)
        parent = np.tile(np.repeat(np.arange(3), 2), 4)
        scramble = np.repeat(np.arange(4), 6)
        node = np.tile(np.tile(np.arange(2), 3), 4)
        size = len(parent)
        pool = pd.DataFrame(
            {
                "R_kpc": 8.0 + parent,
                "phi_rad": 0.2 * parent,
                "Z_kpc": np.where(node == 0, -0.5, 0.5),
                "logq_Z": np.zeros(size),
                "pdet": np.ones(size),
                "pdet_time_coarse": np.ones(size),
                "selection_parent_index": parent,
                "selection_rqmc_scramble": scramble,
                "selection_rqmc_node_within_scramble": node,
                "selection_nodes_per_parent": np.full(size, 8),
                "selection_scramble_count": np.full(size, 4),
                "selection_time_samples_coarse": np.full(size, 2048),
                "selection_time_samples_full": np.full(size, 4096),
                "selection_proposal_version": np.full(size, SELECTION_POOL_VERSION),
                "selection_rqmc_method": np.full(size, SELECTION_RQMC_METHOD),
                "selection_carrier_phase_average": np.full(
                    size,
                    "analytic_quadrature",
                ),
                "selection_full_config_fingerprint": np.full(
                    size,
                    full_fingerprint,
                ),
                "selection_coarse_config_fingerprint": np.full(
                    size,
                    coarse_fingerprint,
                ),
                "selection_config_fingerprint": np.full(size, fingerprint),
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            status = run_selection_convergence(
                pool,
                pd.DataFrame(index=np.arange(5)),
                cfg,
                Path(temporary),
            )
            self.assertTrue(status["all_selection_gates_pass"])
            self.assertTrue(status["time_grid_pass"])
            self.assertEqual(status["time_samples_coarse"], 2048)
            self.assertEqual(status["time_samples_full"], 4096)
            self.assertEqual(
                status["validated_models"],
                ["matched_static_warp_flare"],
            )
            self.assertEqual(
                status["selection_error_gate_scope"],
                "within_model_recovery_shape_relative_to_injected_reference",
            )
            self.assertEqual(status["low_nodes_per_parent_per_scramble"], 1)
            self.assertEqual(
                status["rqmc_uncertainty_estimator"],
                "delete_one_scramble_jackknife_95_halfwidth",
            )
            self.assertIn(
                "selection_contrast_high",
                pd.read_csv(Path(temporary) / "selection_convergence.csv").columns,
            )

    def test_formal_selection_gate_records_every_requested_model(self):
        cfg = _publication_selection_config(23)
        models = [
            "flat",
            "matched_flare_only",
            "matched_warp_only",
            "matched_static_warp_flare",
        ]
        cfg["nested_sampling"]["models"] = models
        cfg["selection"]["validation"] = {
            "strict": True,
            "parameter_design": PRIOR_PARAMETER_DESIGN,
            "parameter_points": 2,
            "max_loglike_error": 1.0e9,
        }
        fingerprint = selection_config_fingerprint(cfg)
        full_fingerprint = selection_full_config_fingerprint(cfg)
        coarse_fingerprint = selection_coarse_config_fingerprint(cfg)
        parent = np.tile(np.repeat(np.arange(2), 2), 4)
        scramble = np.repeat(np.arange(4), 4)
        node = np.tile(np.tile(np.arange(2), 2), 4)
        size = len(parent)
        pool = pd.DataFrame(
            {
                "R_kpc": 8.0 + parent,
                "phi_rad": 0.2 * parent,
                "Z_kpc": np.where(node == 0, -0.5, 0.5),
                "logq_Z": np.zeros(size),
                "pdet": np.ones(size),
                "pdet_time_coarse": np.ones(size),
                "selection_parent_index": parent,
                "selection_rqmc_scramble": scramble,
                "selection_rqmc_node_within_scramble": node,
                "selection_nodes_per_parent": np.full(size, 8),
                "selection_scramble_count": np.full(size, 4),
                "selection_time_samples_coarse": np.full(size, 2048),
                "selection_time_samples_full": np.full(size, 4096),
                "selection_proposal_version": np.full(
                    size, SELECTION_POOL_VERSION
                ),
                "selection_rqmc_method": np.full(
                    size, SELECTION_RQMC_METHOD
                ),
                "selection_carrier_phase_average": np.full(
                    size, "analytic_quadrature"
                ),
                "selection_full_config_fingerprint": np.full(
                    size, full_fingerprint
                ),
                "selection_coarse_config_fingerprint": np.full(
                    size, coarse_fingerprint
                ),
                "selection_config_fingerprint": np.full(size, fingerprint),
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            status = run_selection_convergence(
                pool,
                pd.DataFrame(index=np.arange(5)),
                cfg,
                Path(temporary),
            )
            self.assertEqual(status["validated_models"], models)
            self.assertEqual(status["models_tested"], models)
            self.assertEqual(status["parameter_points_tested"], 2 * len(models))
            self.assertEqual(
                status["selection_error_gate_scope"],
                "all_pairwise_cross_model_evidence_support_differences",
            )
            table = pd.read_csv(Path(temporary) / "selection_convergence.csv")
            self.assertEqual(set(table.model), set(models))
            self.assertEqual(len(table), 3 * len(models))

    def test_cross_model_gate_integrates_selection_before_comparing_models(self):
        rows = []
        full = np.asarray([0.0, 4.0, 0.0, 4.0])
        halves = np.asarray([0, 0, 1, 1])
        for model in ("flat", "matched_static_warp_flare"):
            for index, value in enumerate(full):
                rows.append(
                    {
                        "model": model,
                        "support_role": "evidence_quadrature",
                        "quadrature_mass": 0.25,
                        "quadrature_half": halves[index],
                        "selection_loglike_full": value,
                        "selection_loglike_low": value + 0.10,
                        "selection_loglike_high": value - 0.10,
                        "selection_loglike_time_coarse": value + 0.05,
                    }
                )
        table = pd.DataFrame(rows)
        scramble_offsets = np.asarray([-0.03, -0.01, 0.01, 0.03])
        replicates = np.vstack(
            [
                full[index % len(full)] + scramble_offsets
                for index in range(len(table))
            ]
        )
        metrics = _evidence_integrated_cross_model_gate_metrics(
            table,
            replicates,
            2.0,
            resolution_tolerance=0.2,
            rqmc_tolerance=0.23,
            support_tolerance=0.1,
            min_ess_fraction=0.25,
        )
        self.assertTrue(metrics["node_doubling_pass"])
        self.assertTrue(metrics["time_grid_pass"])
        self.assertTrue(metrics["rqmc_uncertainty_pass"])
        self.assertTrue(metrics["support_quadrature_pass"])
        self.assertTrue(metrics["selection_overlap_pass"])
        self.assertAlmostEqual(
            metrics["max_node_doubling_absolute_shift"], 0.0, places=14
        )
        self.assertAlmostEqual(metrics["max_rqmc_95_halfwidth"], 0.0, places=14)
        self.assertEqual(len(metrics["pair_table"]), 1)

    def test_crossfit_parent_control_is_exact_for_stable_hard_decisions(self):
        parent = np.tile(np.repeat(np.arange(3), 2), 4)
        scramble = np.repeat(np.arange(4), 6)
        pdet_by_parent = np.asarray([0.0, 1.0, 0.0])
        pdet = pdet_by_parent[parent]
        log_weight = np.linspace(-0.7, 0.9, len(parent))
        control = crossfit_parent_detection_control(
            parent,
            scramble,
            pdet,
            log_weight,
        )
        np.testing.assert_array_equal(control, pdet)

    def test_crossfit_parent_control_is_stable_below_exp_range(self):
        parent = np.zeros(8, dtype=int)
        scramble = np.repeat(np.arange(4), 2)
        pdet = np.asarray([1, 1, 0, 0, 1, 1, 0, 0], dtype=float)
        log_weight = np.asarray(
            [0.0, -1.0, -1000.0, -1001.0, -1100.0, -1101.0, -1200.0, -1201.0]
        )
        control = crossfit_parent_detection_control(
            parent,
            scramble,
            pdet,
            log_weight,
        )
        self.assertTrue(np.all(np.isfinite(control)))
        self.assertTrue(np.all((control >= 0.0) & (control <= 1.0)))
        for held_out in range(4):
            training = scramble != held_out
            shifted = log_weight[training] - np.max(log_weight[training])
            weight = np.exp(shifted)
            expected = np.sum(weight * pdet[training]) / np.sum(weight)
            np.testing.assert_allclose(
                control[scramble == held_out],
                expected,
                rtol=1.0e-14,
                atol=0.0,
            )

    def test_selection_activity_marks_only_mixed_parents(self):
        parent = np.asarray([10, 10, 10, 20, 20, 20, 40, 40, 40])
        pdet = np.asarray([0, 0, 0, 0, 1, 0, 1, 1, 1], dtype=float)
        np.testing.assert_array_equal(
            selection_active_parent_rows(parent, pdet),
            np.asarray(
                [False, False, False, True, True, True, False, False, False]
            ),
        )

    def test_adaptive_log_alpha_is_exact_for_unit_importance_weights(self):
        parent = np.tile(np.repeat(np.asarray([10, 30]), 2), 4)
        scramble = np.repeat(np.asarray([2, 4, 6, 8]), 4)
        pdet = np.asarray(
            [0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1],
            dtype=float,
        )
        pool = pd.DataFrame(
            {
                "R_kpc": np.full(len(parent), 8.0),
                "phi_rad": np.zeros(len(parent)),
                "Z_kpc": np.zeros(len(parent)),
                "logq_Z": np.full(len(parent), -np.log(2.0)),
                "selection_parent_index": parent,
                "selection_rqmc_scramble": scramble,
                "pdet": pdet,
            }
        )
        theta = np.asarray([0.0, np.log(1.0)])
        self.assertAlmostEqual(
            log_alpha(theta, "flat", pool),
            np.log(np.mean(pdet)),
            places=14,
        )

    def test_formal_validation_uses_antithetic_prior_points_for_all_models(self):
        cfg = _publication_selection_config(17)
        cfg["selection"]["validation"] = {
            "parameter_design": PRIOR_PARAMETER_DESIGN,
            "parameter_points": 8,
        }
        cfg["nested_sampling"]["models"] = [
            "flat",
            "matched_flare_only",
            "matched_warp_only",
            "matched_static_warp_flare",
        ]
        for model in cfg["nested_sampling"]["models"]:
            with self.subTest(model=model):
                points = _parameter_points(cfg, model)
                self.assertEqual(points.shape[0], 9)
                self.assertEqual(points.shape[1], len(points[0]))
                self.assertTrue(np.isfinite(points).all())


class TimeGridTests(unittest.TestCase):
    def test_exact_inclination_endpoint_rows(self):
        source = {"cos_iota": 0.2, "iota_rad": np.arccos(0.2)}
        face_on = _row_at_cosi(source, 1.0)
        edge_on = _row_at_cosi(source, 0.0)
        self.assertEqual(source["cos_iota"], 0.2)
        self.assertAlmostEqual(face_on["iota_rad"], 0.0)
        self.assertAlmostEqual(edge_on["iota_rad"], 0.5 * np.pi)

    def test_analytic_carrier_quadrature_removes_fast_phase(self):
        slow_time = np.linspace(0.0, 1.0, 4097)
        cosine_envelope = 2.0 + 0.2 * slow_time
        sine_envelope = -0.7 + 0.1 * slow_time
        carrier = 83.0 * slow_time + 0.37
        phase0 = (
            cosine_envelope * np.cos(carrier)
            + sine_envelope * np.sin(carrier)
        )
        phase90 = (
            -cosine_envelope * np.sin(carrier)
            + sine_envelope * np.cos(carrier)
        )
        expected = 0.5 * np.mean(
            cosine_envelope**2 + sine_envelope**2
        )
        self.assertAlmostEqual(
            quadrature_mean_product(phase0, phase90, phase0, phase90),
            expected,
            places=13,
        )

    def test_carrier_phase_shift_does_not_mutate_source(self):
        source = {"phi0_rad": 0.3, "phi0": 0.3}
        shifted = carrier_phase_shifted_row(source)
        self.assertEqual(source["phi0_rad"], 0.3)
        self.assertAlmostEqual(shifted["phi0_rad"], 0.3 + 0.5 * np.pi)
        self.assertAlmostEqual(shifted["phi0"], 0.3 + 0.5 * np.pi)

    def test_midpoint_grid_is_explicit(self):
        midpoint = GWSpaceTDIBackend(
            n_time_samples=4,
            t_obs_years=1.0,
            use_gwspace=False,
            time_grid="midpoint",
        )
        left = GWSpaceTDIBackend(
            n_time_samples=4,
            t_obs_years=1.0,
            use_gwspace=False,
            time_grid="left",
        )
        np.testing.assert_allclose(midpoint.times, (np.arange(4) + 0.5) * YEAR_S / 4.0)
        np.testing.assert_allclose(left.times, np.arange(4) * YEAR_S / 4.0)


if __name__ == "__main__":
    unittest.main()
