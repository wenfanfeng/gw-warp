"""Publication typography, plain panel letters and non-overlapping legends."""
import ast
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd

from gw_warp_nnods.figure_style import PAPER_FIGURE_STYLE, legend_above, paper_plot
from gw_warp_nnods import plots, publication_figures


class FigureStyleTests(unittest.TestCase):
    def test_panel_helpers_share_plain_bold_letters(self):
        fig, ax = plt.subplots()
        for helper, letter in ((plots._panel_label, "a"), (publication_figures._panel, "b")):
            text = helper(ax, letter)
            self.assertEqual(text.get_text(), letter)
            self.assertEqual(text.get_fontsize(), 10)
            self.assertEqual(text.get_fontweight(), "bold")
        plt.close(fig)

    def test_style_context_is_shared_and_does_not_leak(self):
        before = plt.rcParams.copy()

        @paper_plot
        def draw():
            self.assertEqual(plt.rcParams["xtick.labelsize"], 10)
            self.assertEqual(plt.rcParams["axes.labelsize"], 10)
            self.assertEqual(plt.rcParams["axes.labelweight"], "normal")
            self.assertEqual(plt.rcParams["font.weight"], "normal")

        draw()
        self.assertIs(publication_figures.STYLE, PAPER_FIGURE_STYLE)
        self.assertEqual(plt.rcParams["xtick.labelsize"], before["xtick.labelsize"])

    def test_no_parenthesized_panel_prefixes_in_retained_figure_strings(self):
        root = Path(__file__).resolve().parents[1] / "gw_warp_nnods"
        for filename in ("plots.py", "native_morphology.py", "native_model_comparison.py", "publication_figures.py"):
            tree = ast.parse((root / filename).read_text(encoding="utf-8"))
            labels = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.match(r"^\([a-h]\)(?:\s|$)", node.value)]
            self.assertEqual(labels, [], filename)

    def test_ed1_ordered_local_legends_do_not_hide_cdfs_or_bars(self):
        radius = np.linspace(0.1, 15.9, 100)
        det = pd.DataFrame({"R_kpc": radius, "detected_LISA": True})
        for stem in ("sigma_pos3d", "delta_omega_deg2", "sigma_R", "sigma_phigal"):
            det[f"{stem}_LISA"] = 0.4
            det[f"{stem}_Network"] = 0.2
        det["fractional_distance_error_LISA"] = np.geomspace(0.001, 100, len(det))
        det["fractional_distance_error_Network"] = det.fractional_distance_error_LISA * 0.5
        figures = []
        with tempfile.TemporaryDirectory() as directory, patch.object(
            plots, "save_figure_pdf", side_effect=lambda fig, *a, **k: figures.append(fig)
        ):
            result = plots.plot_localization_metric_supplement(det, Path(directory)/"quality.pdf")
            fig = figures[0]
            FigureCanvasAgg(fig)
            fig.canvas.draw()
            self.assertEqual(len(fig.legends), 0)
            renderer = fig.canvas.get_renderer()
            for letter, ax in zip("abcd", fig.axes[:4]):
                self.assertIsNone(ax.get_legend())
                self.assertIn(letter, [text.get_text() for text in ax.texts])
                self.assertEqual(ax.yaxis.get_major_ticks()[0].label1.get_fontsize(), 10)
            e, f = fig.axes[4:]
            self.assertEqual([t.get_text() for t in e.get_legend().get_texts()],
                             ["LISA", "Network", r"weak: $\geq1$", "cut: <0.3"])
            self.assertEqual([t.get_text() for t in f.get_legend().get_texts()], ["LISA", "Network"])
            # A transparent legend's empty rectangular space can cross a
            # curve; the visible text and handles must remain clear.
            legend = e.get_legend()
            occupied = [artist.get_window_extent(renderer) for artist in
                        [*legend.get_texts(), *legend.legend_handles]]
            for line in e.lines:
                if line.get_label() in {"LISA", "Network"}:
                    curve = line.get_transform().transform_path(line.get_path())
                    self.assertFalse(any(curve.intersects_bbox(box, filled=False) for box in occupied))
            f_box = f.get_legend().get_window_extent(renderer)
            self.assertTrue(all(not f_box.overlaps(bar.get_window_extent(renderer)) for bar in f.patches))
            np.testing.assert_allclose(result.metric_median.dropna(), 0.5)

    def test_shared_legend_has_a_fixed_six_point_gap(self):
        from matplotlib.lines import Line2D
        fig, ax = plt.subplots()
        ax.set(xlabel="x", ylabel="y")
        fig.tight_layout()
        legend = legend_above(fig, handles=[Line2D([], [], label="posterior")])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        gap = legend.get_window_extent(renderer).y0 - ax.get_tightbbox(renderer).y1
        self.assertAlmostEqual(gap * 72 / fig.dpi, 6.0, places=5)
        plt.close(fig)

    def test_ed_closure_and_noisy_posteriors_can_omit_overall_titles(self):
        from gw_warp_nnods.asimov_closure import (
            _closure_table, _plot_parameter_closure, _plot_marginals,
            _plot_joint_posteriors,
        )
        from gw_warp_nnods.likelihood import parameter_names
        rng = np.random.default_rng(17)
        samples = pd.DataFrame(
            rng.normal([0, -1, 3, 1.4, 7.4, -.03], [.001, .01, .2, .1, .3, .03], (500, 6)),
            columns=parameter_names("matched_static_warp_flare"),
        )
        samples["logwt"] = 0.0
        table = _closure_table(samples)
        for draw, args in (
            (_plot_parameter_closure, (table,)),
            (_plot_marginals, (samples, table)),
            (_plot_joint_posteriors, (samples, table)),
        ):
            figures = []
            with tempfile.TemporaryDirectory() as directory, patch.object(
                Figure, "savefig", autospec=True,
                side_effect=lambda fig, *a, **k: figures.append(fig),
            ):
                draw(*args, Path(directory)/"ed.pdf", title=None)
            fig = figures[0]
            FigureCanvasAgg(fig)
            self.assertIsNone(fig._suptitle)
            if draw is not _plot_joint_posteriors:
                self.assertTrue(all(ax.get_title() == "" for ax in fig.axes))
            else:
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                top = max(ax.get_tightbbox(renderer).y1 for ax in fig.axes)
                gap = fig.legends[0].get_window_extent(renderer).y0 - top
                self.assertAlmostEqual(gap * 72 / fig.dpi, 6.0, places=4)

    def test_native_marginal_legend_is_compact_and_axis_labels_are_not_bold(self):
        from gw_warp_nnods.native_morphology import _write_native_marginals
        from gw_warp_nnods.likelihood import parameter_names
        names = parameter_names("native_twisted_warp_flare")
        samples = pd.DataFrame(np.random.default_rng(23).normal(
            [0, 1, 8, 1.4, .7, .03, 2, 7],
            [.02, .1, .3, .1, .1, .01, .1, .2], (500, 8)), columns=names)
        samples["logwt"] = 0.0
        figures = []
        with tempfile.TemporaryDirectory() as directory, plt.rc_context(
            {"font.weight": "bold", "axes.labelweight": "bold"}
        ), patch("gw_warp_nnods.native_morphology.save_figure_pdf",
                 side_effect=lambda fig, *a, **k: figures.append(fig)):
            _write_native_marginals(samples, {"h0": 2., "Rf": 7.}, Path(directory)/"native.pdf")
            fig = figures[0]
            FigureCanvasAgg(fig)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for ax in fig.axes:
                self.assertEqual(ax.xaxis.label.get_fontweight(), "normal")
                self.assertEqual(ax.yaxis.label.get_fontweight(), "normal")
            top = max(ax.get_tightbbox(renderer).y1 for ax in fig.axes)
            gap = fig.legends[0].get_window_extent(renderer).y0 - top
            self.assertAlmostEqual(gap * 72 / fig.dpi, 6.0, places=4)

    def test_fig1_radius_labels_distinguish_observed_map_from_mock_bins(self):
        parent = pd.DataFrame({"R_kpc": [2., 10.], "phi_rad": [0., 1.]})
        detected = pd.DataFrame({"R_true_kpc": [2., 10.], "phi_true_rad": [0., 1.],
                                 "R_observed_kpc": [3., 11.], "phi_observed_rad": [.1, 1.1]})
        tables = publication_figures.tracer_source_tables(parent, detected, {"selection": {"information_quality": {"enabled": False}}})
        figures = []
        with tempfile.TemporaryDirectory() as directory, patch.object(
            publication_figures, "save_figure_pdf", side_effect=lambda fig, *a, **k: figures.append(fig)
        ):
            publication_figures.plot_tracer_overview(*tables, Path(directory)/"tracers.pdf")
            axes = [ax for ax in figures[0].axes if ax.get_label() != "<colorbar>"]
            self.assertEqual([ax.name for ax in axes[:2]], ["polar", "polar"])
            self.assertIn(r"True $R,\phi$", axes[0].get_title())
            self.assertIn(r"Measured $R_{\rm obs},\phi_{\rm obs}$", axes[1].get_title())
            self.assertTrue(all(ax.get_xlabel() == r"$R$ [kpc]" for ax in axes[2:]))


if __name__ == "__main__":
    unittest.main()
