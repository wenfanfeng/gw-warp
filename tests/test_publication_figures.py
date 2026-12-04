"""Scientific semantics and read-only guarantees of the table-only figures."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from gw_warp_nnods.publication_figures import (
    precision_table, representative_precision, tracer_source_tables,
    source_data_manifest, verify_source_data, redraw_publication,
    plot_tracer_overview, plot_selection_audits,
    radial_support_diagnostics,
)
from gw_warp_nnods.publication_layout import FIGURE_ORDER


class PublicationFigureTests(unittest.TestCase):
    def controlled(self):
        table = pd.DataFrame({"R_kpc": [10.0, 12.02, 15.0], "common_support_Rmax_kpc": 14.9})
        for prefix in ("A", "h"):
            for q, value in zip(("q2p5", "q16", "median", "q84", "q97p5"), (-0.1, 0.0, 0.1, 0.4, 0.8)):
                table[f"{prefix}_{q}_kpc"] = [value, value+1, value+2]
            table[f"{prefix}_injected_kpc"] = 0.2
        return table

    def test_width_is_not_bias_and_relative_precision_is_masked_near_zero(self):
        result = precision_table(self.controlled(), "noisy_M3")
        rows = result.loc[result.quantity == "warp_amplitude"]
        self.assertAlmostEqual(rows.halfwidth68.iloc[0], 0.2)
        self.assertAlmostEqual(rows.median_minus_injected.iloc[0], -0.1)
        self.assertTrue(np.isnan(rows.relative_halfwidth68.iloc[0]))
        self.assertTrue(np.isnan(rows.relative_halfwidth68.iloc[2]))
        self.assertFalse(rows.supported_for_display.iloc[2])
        representative = representative_precision(result, radii=(12.0,))
        self.assertTrue((representative.R_kpc == 12.02).all())
        self.assertTrue((representative.requested_R_kpc == 12.0).all())

    def test_warp_sigma68_uses_parameter_recovery_quantiles(self):
        table = self.controlled()
        lever = (table.R_kpc - 8.0) / 12.0
        for name, amplitude in zip(("q2p5", "q16", "median", "q84", "q97p5"), (1., 1.3, 3., 4.7, 5.)):
            table[f"A_{name}_kpc"] = amplitude * lever
        posterior = pd.DataFrame({"A20": [1., 2., 3., 4., 5.], "z0": 0., "ln_h_ref": 0.,
                                  "beta": 1., "Rw": 8., "phiw": 0., "logwt": 0.})
        result = precision_table(table, "noisy_M3", samples=posterior)
        warp = result.loc[result.quantity == "warp_amplitude"]
        np.testing.assert_allclose(warp.sigma68, 1.706725 * lever)
        np.testing.assert_allclose(warp.relative_sigma68.iloc[:2], 1.706725 / 3.)
        self.assertTrue(np.isnan(warp.relative_sigma68.iloc[2]))

    def test_no_native_truth_offset_or_fractional_phase_error_is_invented(self):
        controlled = self.controlled()
        native = pd.DataFrame({"R_kpc": controlled.R_kpc, "phase_display_supported": ["False", "True", "True"]})
        for new, old in (("amplitude", "A"), ("height", "h"), ("phase", "A")):
            for q in ("q2p5", "q16", "median", "q84", "q97p5"):
                native[f"posterior_{new}_{q}"] = controlled[f"{old}_{q}_kpc"]
        result = precision_table(native, "native8")
        self.assertTrue(result.injected_truth.isna().all())
        self.assertTrue(result.median_minus_injected.isna().all())
        phase = result.loc[result.quantity == "warp_phase"]
        self.assertFalse(phase.supported_for_display.iloc[0])
        self.assertTrue(phase.relative_halfwidth68.isna().all())

    def test_radial_support_is_a_count_audit_not_an_estimated_cut(self):
        detected = pd.DataFrame({
            "R_true_kpc": [13.5]*8 + [15.1]*16,
            "phi_true_rad": [0.1]*8 + [0.1]*8 + [1.1]*8,
            "R_observed_kpc": [30.0]*24,
        })
        cfg = {"selection": {"information_quality": {"enabled": False}},
               "paper": {"recovery": {"R_edges_kpc": [13.4, 14.9, 16.0]}}}
        table = radial_support_diagnostics(detected, cfg)
        self.assertEqual(table.quality_count.tolist(), [8, 16])
        self.assertEqual(table.supported_phi_cells.tolist(), [1, 2])
        self.assertEqual(table.inside_primary_claim_interval.tolist(), [True, False])
        np.testing.assert_allclose(table.supported_phi_fraction, [1/12, 2/12])
        self.assertTrue(table.boundary_origin.str.contains("not_estimated_horizon").all())
        self.assertTrue(table.diagnostic_scope.str.contains("descriptive_sector_coverage_only").all())
        np.testing.assert_allclose(table.radial_bin_width_kpc, [1.5, 1.1])

    def test_half_coverage_uses_populated_sectors_and_keeps_all_radial_bins(self):
        # Six populated sectors in the inner shell and five in the outer shell.
        # Seven sources in another sector do not meet the per-sector minimum.
        phi = np.repeat((np.arange(6)+0.5)*2*np.pi/12, 8)
        outer_phi = np.repeat((np.arange(5)+0.5)*2*np.pi/12, 8)
        detected = pd.DataFrame({
            "R_true_kpc": [13.5]*55 + [15.1]*40,
            "phi_true_rad": np.r_[phi, np.repeat(3.8, 7), outer_phi],
        })
        cfg = {"selection": {"information_quality": {"enabled": False}},
               "paper": {"recovery": {"R_edges_kpc": [13.4, 14.9, 16.0]}}}
        table = radial_support_diagnostics(detected, cfg)
        self.assertEqual(table.quality_count.tolist(), [55, 40])
        self.assertEqual(table.supported_phi_cells.tolist(), [6, 5])
        np.testing.assert_allclose(table.supported_phi_fraction, [0.5, 5/12])
        self.assertEqual(table.inside_primary_claim_interval.tolist(), [True, False])

    def test_malformed_quantiles_fail(self):
        table = self.controlled()
        table.loc[0, "A_q16_kpc"] = 5
        with self.assertRaisesRegex(ValueError, "Invalid precision"):
            precision_table(table, "noisy_M3")

    def test_source_hash_and_partial_snapshot_are_enforced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/"source"
            root.mkdir()
            table = root/"table.csv"
            table.write_text("x\n1\n")
            source_data_manifest(root, complete=False, missing=("original Asimov CSV",))
            self.assertFalse(verify_source_data(root)["complete_manuscript_inputs"])
            with self.assertRaisesRegex(FileNotFoundError, "incomplete"):
                redraw_publication(root, Path(temporary)/"figures")
            table.write_text("x\n2\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_source_data(root)

    def test_compact_posterior_preserves_coordinates_and_log_weights(self):
        from gw_warp_nnods.paperfigs import _export_weighted_coordinates
        from gw_warp_nnods.likelihood import parameter_names
        model = "matched_static_warp_flare"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = pd.DataFrame({f"theta{i}": np.arange(5)*0.1+i for i in range(6)})
            original["logwt"] = [-1000., -10., -4., -3., -2.]
            original["logl"] = 1234.
            original.to_csv(root/"nested.csv", index=False)
            _export_weighted_coordinates(root/"nested.csv", root/"compact.csv.gz", model)
            exported = pd.read_csv(root/"compact.csv.gz")
            self.assertEqual(len(exported), len(original))
            self.assertEqual(list(exported), parameter_names(model)+["logwt"])
            np.testing.assert_allclose(exported.logwt, original.logwt)
            np.testing.assert_allclose(exported[parameter_names(model)], original[[f"theta{i}" for i in range(6)]])

    def test_redraw_cannot_write_into_source_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_data_manifest(root, complete=False)
            with self.assertRaisesRegex(ValueError, "immutable"):
                redraw_publication(root, root/"figures", available_only=True)

    def test_portable_posteriors_are_redrawn_from_original_weighted_coordinates(self):
        from gw_warp_nnods.asimov_closure import _closure_table
        from gw_warp_nnods.likelihood import parameter_names
        rng = np.random.default_rng(47)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/"source"
            (root/"noisy").mkdir(parents=True)
            means = [0., -1.02, 3.1, 1.4, 7.3, -.03]
            scales = [.001, .01, .2, .1, .2, .03]
            samples = pd.DataFrame(rng.normal(means, scales, (800, 6)), columns=parameter_names("matched_static_warp_flare"))
            samples["logwt"] = rng.normal(size=len(samples))
            samples.to_csv(root/"noisy/weighted_posterior.csv.gz", index=False, compression="gzip")
            _closure_table(samples).to_csv(root/"noisy/noisy_M3_parameter_diagnostics.csv", index=False)
            source_data_manifest(root, complete=False)
            destination = Path(temporary)/"figures"
            report = redraw_publication(root, destination, available_only=True)
            self.assertIn("ExtendedData/ED_Figure5_noisy_M3_joint_posteriors.pdf", report["generated_figures"])
            self.assertTrue((destination/"ExtendedData/ED_Figure4_noisy_M3_marginals.pdf").read_bytes().startswith(b"%PDF"))
            summary = pd.read_csv(destination/"Tables/weighted_parameter_summaries.csv")
            self.assertEqual(set(summary.parameter), set(parameter_names("matched_static_warp_flare")))
            self.assertFalse(report["inference_executed"])
            self.assertEqual(report["generated_figures"], [name for name in FIGURE_ORDER if name in report["generated_figures"]])
            manifest = pd.read_csv(destination/"figure_manifest.csv")
            self.assertEqual(manifest.figure.tolist(), report["generated_figures"])

    def test_legacy_figure_directory_is_not_silently_mixed_with_new_numbering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/"source"
            source.mkdir()
            source_data_manifest(source, complete=False)
            old = root/"out/Supplement/Supp_Figure6_retired.pdf"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"old figure")
            with self.assertRaisesRegex(ValueError, "legacy"):
                redraw_publication(source, root/"out", available_only=True)
            self.assertEqual(old.read_bytes(), b"old figure")

    def test_fig1_uses_true_domain_but_observed_map_and_exact_counts(self):
        parent = pd.DataFrame({"R_kpc": [2., 2., 10., 16.], "phi_rad": [0., 0., 1., 0.]})
        detected = pd.DataFrame({"R_true_kpc": [2., 10., 16.], "phi_true_rad": [0., 1., 0.],
                                 "R_observed_kpc": [17., 9., 2.], "phi_observed_rad": [0., 1., 0.]})
        cfg = {"selection": {"information_quality": {"enabled": False}}}
        maps, radial, coverage, summary = tracer_source_tables(parent, detected, cfg)
        self.assertEqual(summary["parent_sources_in_latent_domain"], 3)
        self.assertEqual(summary["quality_sources_in_latent_domain"], 2)
        self.assertEqual(summary["observed_map_sources_inside_display"], 1)
        self.assertEqual(radial.quality_count.sum(), 2)
        self.assertFalse(np.any(np.isclose(radial.R_low_kpc, 14.9)))
        self.assertIn("not alpha", summary["retention_semantics"])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"tracers.pdf"
            plot_tracer_overview(maps, radial, coverage, summary, path)
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))

    def test_paperfigs_does_not_enter_upstream_repair(self):
        from gw_warp_nnods.main import run
        with tempfile.TemporaryDirectory() as temporary:
            cfg = {"output_dir": temporary, "publication": {"case": "controlled"}}
            with patch("gw_warp_nnods.main.load_config", return_value=cfg), patch("gw_warp_nnods.main.resolve_catalogue_source", side_effect=lambda c, s: c), patch("gw_warp_nnods.main.load_catalogue_from_config") as upstream:
                with self.assertRaisesRegex(FileNotFoundError, "completed embedded"):
                    run("unused.yaml", "paperfigs")
                upstream.assert_not_called()

    def test_native_selection_plot_uses_binding_common_mode_removed_rows(self):
        asimov = pd.DataFrame({"node_doubling_absolute_shift": [.1], "time_grid_absolute_shift": [.05], "rqmc_95_halfwidth": [.12]})
        native = pd.DataFrame({"native_shape_gate_binding": [True, False],
                               "native_node_common_mode_removed_absolute_shift": [.06, 999.],
                               "native_time_common_mode_removed_absolute_shift": [.22, 999.],
                               "native_rqmc_common_mode_removed_95_halfwidth": [.09, 999.]})
        evidence = pd.DataFrame({"full_conservative_95_allowance_logB": [3.8, 6.3]})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"selection.pdf"
            plot_selection_audits(asimov, native, evidence, path)
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
