"""Controlled recovery curves: physical residuals without a new inference run."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gw_warp_nnods import plots


QUANTILE_LABELS = ("q2p5", "q16", "median", "q84", "q97p5")


def curve_table():
    radii = np.linspace(7.0, 16.0, 31)
    table = pd.DataFrame({
        "R_kpc": radii,
        "A_injected_kpc": np.maximum(radii - 7.4, 0.0) ** 1.4 * 0.06,
        "h_injected_kpc": 0.3 + 0.004 * (radii - 8.0) ** 2,
        "common_support_Rmax_kpc": 14.9,
    })
    for name, shift, width in (("A", -0.02, 0.04), ("h", 0.003, 0.006)):
        for label, offset in zip(QUANTILE_LABELS, (-2.0, -1.0, 0.0, 1.0, 2.0)):
            table[f"{name}_{label}_kpc"] = table[f"{name}_injected_kpc"] + shift + offset * width
    return table


class ControlledRecoveryResidualTests(unittest.TestCase):
    def test_signed_physical_residuals_preserve_quantiles_and_interval_widths(self):
        original = curve_table()
        data = plots._append_recovery_residuals(original)
        self.assertNotIn("A_residual_median_kpc", original)
        for name in ("A", "h"):
            for label in QUANTILE_LABELS:
                np.testing.assert_array_equal(data[f"{name}_{label}_kpc"], original[f"{name}_{label}_kpc"])
                np.testing.assert_array_equal(
                    data[f"{name}_residual_{label}_kpc"],
                    original[f"{name}_{label}_kpc"] - original[f"{name}_injected_kpc"],
                )
            np.testing.assert_allclose(
                data[f"{name}_residual_q97p5_kpc"] - data[f"{name}_residual_q2p5_kpc"],
                original[f"{name}_q97p5_kpc"] - original[f"{name}_q2p5_kpc"],
            )
            np.testing.assert_array_equal(
                data[f"{name}_abs_median_residual_kpc"],
                np.abs(data[f"{name}_residual_median_kpc"]),
            )
        self.assertLess(data.A_residual_median_kpc.iloc[0], 0.0)
        self.assertEqual(original.A_injected_kpc.iloc[0], 0.0)
        self.assertTrue(np.isfinite(data.A_residual_median_kpc).all())
        self.assertEqual(data.recovery_residual_definition.iloc[0], plots.RECOVERY_RESIDUAL_DEFINITION)
        self.assertEqual(data.recovery_plot_version.iloc[0], plots.CONTROLLED_RECOVERY_PLOT_VERSION)

    def test_translation_is_deterministic_and_idempotent(self):
        first = plots._append_recovery_residuals(curve_table())
        second = plots._append_recovery_residuals(first)
        pd.testing.assert_frame_equal(first, second)

    def test_partial_nonfinite_or_unordered_quantiles_are_rejected(self):
        partial = curve_table().drop(columns="A_q16_kpc")
        with self.assertRaisesRegex(ValueError, "Incomplete A"):
            plots._append_recovery_residuals(partial)
        for value in (np.nan, -100.0):
            invalid = curve_table()
            invalid.loc[0, "A_q84_kpc"] = value
            with self.assertRaisesRegex(ValueError, "finite and ordered"):
                plots._append_recovery_residuals(invalid)

    def test_native_curves_or_catalogue_cannot_be_presented_as_injection_closure(self):
        with self.assertRaisesRegex(ValueError, "injected truth columns"):
            plots.plot_controlled_recovery_curves(pd.DataFrame({"R_kpc": [8.0, 9.0]}), "unused.pdf")
        native = {"publication": {"case": "native"}}
        for function, args in (
            (plots.plot_resolved_tomography_summary, (None, native, "unused.pdf")),
            (plots.plot_detection_recovery_overview, (None, None, native, "unused.pdf")),
        ):
            with self.assertRaisesRegex(ValueError, "only defined for controlled"):
                function(*args)

    def test_radii_and_truths_must_be_finite_and_ordered(self):
        for table in (curve_table().iloc[::-1], curve_table().iloc[:1]):
            with self.assertRaisesRegex(ValueError, "increasing radii"):
                plots.plot_controlled_recovery_curves(table, "unused.pdf")
        invalid = curve_table()
        invalid.loc[0, "h_injected_kpc"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite truths"):
            plots.plot_controlled_recovery_curves(invalid, "unused.pdf")

    def test_layout_shared_radius_residual_bands_and_zero_reference(self):
        figures = []
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            plots, "save_figure_pdf", side_effect=lambda fig, *a, **k: figures.append(fig)
        ):
            output = Path(temporary) / "recovery.pdf"
            data = plots.plot_controlled_recovery_curves(curve_table(), output)
            saved = pd.read_csv(output.with_suffix(".csv"))
        self.assertEqual(len(figures), 1)
        axes = figures[0].axes
        self.assertEqual(len(axes), 4)
        for col, name in enumerate(("A", "h")):
            top, bottom = axes[col], axes[2 + col]
            self.assertTrue(top.get_shared_x_axes().joined(top, bottom))
            self.assertGreater(top.get_position().y0, bottom.get_position().y1)
            self.assertEqual(bottom.lines[0].get_color(), plots.INJECTED_TRUTH_COLOUR)
            self.assertEqual(bottom.lines[0].get_linestyle(), "--")
            np.testing.assert_array_equal(bottom.lines[0].get_ydata(), [0.0, 0.0])
            np.testing.assert_array_equal(bottom.lines[1].get_ydata(), data[f"{name}_residual_median_kpc"])
            self.assertEqual(len(bottom.collections), 2)
            self.assertTrue(any(patch.get_hatch() == "//" for patch in bottom.patches))
            self.assertTrue(any(patch.get_hatch() == "//" for patch in top.patches))
            np.testing.assert_allclose(saved[f"{name}_residual_median_kpc"], data[f"{name}_residual_median_kpc"])

    def test_no_false_extrapolation_region_when_support_is_beyond_plot(self):
        figures = []
        table = curve_table()
        table["common_support_Rmax_kpc"] = 20.0
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            plots, "save_figure_pdf", side_effect=lambda fig, *a, **k: figures.append(fig)
        ):
            plots.plot_controlled_recovery_curves(table, Path(temporary) / "recovery.pdf")
        self.assertTrue(all(not ax.patches for ax in figures[0].axes))

    def test_residual_tick_sizes_match_profile_and_active_plot_style(self):
        for xsize, ysize in ((10, 10), (8, 8), (11, 9)):
            figures = []
            with self.subTest(tick_sizes=(xsize, ysize)), tempfile.TemporaryDirectory() as temporary, plt.rc_context(
                {"xtick.labelsize": xsize, "ytick.labelsize": ysize}
            ), patch.object(
                plots, "save_figure_pdf", side_effect=lambda fig, *a, **k: figures.append(fig)
            ):
                plots.plot_controlled_recovery_curves(curve_table(), Path(temporary) / "recovery.pdf")
                fig = figures[0]
                fig.canvas.draw()
                for column in range(2):
                    top, bottom = fig.axes[column], fig.axes[2 + column]
                    for axis_name, expected_size in (("xaxis", xsize), ("yaxis", ysize)):
                        top_axis = getattr(top, axis_name)
                        bottom_axis = getattr(bottom, axis_name)
                        self.assertEqual(top_axis.get_major_ticks()[0].label1.get_fontsize(), expected_size)
                        self.assertTrue(all(t.label1.get_fontsize() == expected_size for t in bottom_axis.get_major_ticks()))
                        self.assertEqual(bottom_axis.get_offset_text().get_fontsize(), expected_size)
                    self.assertEqual(bottom.get_subplotspec().get_gridspec().hspace, 0.04)
                    self.assertGreater(top.get_position().y0, bottom.get_position().y1)
                self.assertEqual(fig.get_layout_engine().get()["h_pad"], 0.02)

    def test_missing_posterior_is_marked_unavailable_not_zero_residual(self):
        table = curve_table().drop(columns=[f"{n}_{q}_kpc" for n in ("A", "h") for q in QUANTILE_LABELS])
        figures = []
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            plots, "save_figure_pdf", side_effect=lambda fig, *a, **k: figures.append(fig)
        ):
            data = plots.plot_controlled_recovery_curves(table, Path(temporary) / "recovery.pdf")
        self.assertNotIn("A_residual_median_kpc", data)
        for ax in figures[0].axes[2:]:
            self.assertEqual(len(ax.lines), 1)  # zero-reference line only
            self.assertTrue(any("unavailable" in text.get_text() for text in ax.texts))

    def test_main_figure_has_both_residual_strips_and_exports_them(self):
        def curves(nested_dir, model, radii):
            values = np.tile(np.arange(5)[:, None], (1, len(radii))) * 0.02
            return {"A": values, "h": values + 0.4, "meta": {}}

        figures = []
        cfg = {"spatial_model": {"R_max_kpc": 16.0}}
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            plots, "_posterior_curves", side_effect=curves
        ), patch.object(
            plots, "information_quality_mask", return_value=np.zeros(0, dtype=bool)
        ), patch.object(
            plots, "save_figure_pdf", side_effect=lambda fig, *a, **k: figures.append(fig)
        ):
            data = plots.plot_detection_recovery_overview(
                pd.DataFrame(), pd.DataFrame(), cfg,
                Path(temporary) / "main.pdf", nested_dir=temporary,
            )
        self.assertEqual(len(figures[0].axes), 6)
        for name, label in (("A", r"$\Delta A$ [kpc]"), ("h", r"$\Delta h_z$ [kpc]")):
            residual_ax = next(ax for ax in figures[0].axes if ax.get_ylabel() == label)
            np.testing.assert_array_equal(residual_ax.lines[1].get_ydata(), data[f"{name}_residual_median_kpc"])


if __name__ == "__main__":
    unittest.main()
