"""Prevent old displays and unsafe includes from returning to a source bundle."""
from pathlib import Path
import tempfile
import unittest
import zipfile

from gw_warp_nnods.manuscript import inspect_manuscript, package_manuscript
from gw_warp_nnods.publication_layout import FIGURES, TABLE_INPUTS


class ManuscriptPackagingTests(unittest.TestCase):
    def draft(self, root):
        source = root / "draft.tex"
        blocks = []
        for label, target, _ in FIGURES:
            name = Path(target).name
            (root / "figures").mkdir(exist_ok=True)
            (root / "figures" / name).write_bytes(b"%PDF fixture\n")
            blocks.append(r"\begin{figure}\figureasset{" + name + r"}\label{" + label + r"}\end{figure}")
        for relative in TABLE_INPUTS:
            path = root / relative
            path.parent.mkdir(exist_ok=True)
            path.write_text("fixture table\n")
        source.write_text("\n".join(blocks + [r"\input{" + p + "}" for p in TABLE_INPUTS]))
        return source

    def test_missing_asset_does_not_replace_existing_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.draft(root)
            bundle = root / "delivery.zip"
            bundle.write_bytes(b"previous delivery")
            (root / "figures" / Path(FIGURES[0][1]).name).unlink()
            with self.assertRaises(FileNotFoundError):
                package_manuscript(source, bundle)
            self.assertEqual(bundle.read_bytes(), b"previous delivery")

    def test_current_bundle_is_self_contained_and_does_not_change_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.draft(root)
            original = source.read_bytes()
            report = package_manuscript(source, root / "delivery.zip")
            self.assertFalse(report["inference_executed"])
            with zipfile.ZipFile(root / "delivery.zip") as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(len([p for p in archive.namelist() if p.startswith("figures/")]), 15)
                self.assertEqual(archive.read("manuscript.tex"), original)
            self.assertEqual(source.read_bytes(), original)

    def test_two_column_starred_figures_are_validated_and_packaged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.draft(root)
            text = source.read_text()
            text = text.replace(r"\begin{figure}", r"\begin{figure*}", 3)
            text = text.replace(r"\end{figure}", r"\end{figure*}", 3)
            source.write_text(text)
            report = package_manuscript(source, root / "delivery.zip")
            self.assertEqual(len(report["figure_order"]), 15)
            source.write_text(text.replace("Figure1_DWD_warp_tracers.pdf", "retired.pdf"))
            with self.assertRaises(ValueError):
                inspect_manuscript(source)

    def inline_draft(self, root):
        source = self.draft(root)
        text = source.read_text()
        for path, label in zip(TABLE_INPUTS, ("tab:noisy", "tab:evidence")):
            block = (r"\begin{table}\label{" + label + r"}"
                     r"\begin{tabular}{lr}Model & Value\\ M3 & 3.9142\end{tabular}\end{table}")
            text = text.replace(r"\input{" + path + "}", block)
            (root / path).unlink()
        (root / "tables").rmdir()
        text = (r"\begin{table}\label{tab:production}\begin{tabular}{lr}"
                r"Nodes & 1024\end{tabular}\end{table}" + "\n" + text)
        source.write_text(text)
        return source

    def test_inline_tables_package_without_external_table_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.inline_draft(root)
            report = package_manuscript(source, root / "delivery.zip")
            self.assertEqual(report["table_inputs"], [])
            self.assertEqual(report["inline_table_labels"], ["tab:production", "tab:noisy", "tab:evidence"])
            with zipfile.ZipFile(root / "delivery.zip") as archive:
                self.assertFalse(any(name.startswith("tables/") for name in archive.namelist()))
                self.assertIn(b"M3 & 3.9142", archive.read("manuscript.tex"))

    def test_inline_tables_cannot_be_missing_or_replaced_by_external_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = self.inline_draft(Path(temporary))
            original = source.read_text()
            for text in (
                original.replace("tab:evidence", "tab:retired"),
                original + r"\input{tables/noisy_parameters.tex}",
                original.replace(r"\begin{tabular}{lr}Model & Value\\ M3 & 3.9142\end{tabular}", ""),
            ):
                source.write_text(text)
                with self.assertRaises(ValueError):
                    inspect_manuscript(source)

    def test_line_numbers_first_citation_order_and_retired_displays_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.draft(root)
            original = source.read_text()
            for addition in (
                r"\linenumbers",
                r"\ref{ed:native-marginals} \ref{ed:quality}",
                r"\textbf{Contents.} Supplementary Figs. \ref{supp:evidence}--\ref{supp:precision}.",
                r"\begin{figure}\figureasset{Supp_Figure5_old.pdf}\label{supp:retired}\end{figure}",
            ):
                source.write_text(addition + "\n" + original)
                with self.assertRaises(ValueError):
                    inspect_manuscript(source)

    def test_extra_include_cannot_escape_or_restore_unused_assets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.draft(root)
            (root / "figures/retired.pdf").write_bytes(b"%PDF old\n")
            for include in ("../outside.txt", "figures"):
                with self.assertRaises(ValueError):
                    package_manuscript(source, root / "delivery.zip", includes=[include])

    def test_figure_range_counts_before_a_later_explicit_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = self.draft(Path(temporary))
            source.write_text(r"\ref{ed:quality} \ref{ed:asimov-parameters}--\ref{ed:noisy-joint} \ref{ed:asimov-curves}" + "\n" + source.read_text())
            report = inspect_manuscript(source)
            self.assertEqual(report["first_citations"]["ed:"][1:5], ["ed:asimov-parameters", "ed:asimov-curves", "ed:noisy-marginals", "ed:noisy-joint"])


if __name__ == "__main__":
    unittest.main()
