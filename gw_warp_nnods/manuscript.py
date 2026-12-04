"""Validate and package an existing manuscript without regenerating its text.

This command reads the final TeX and explicitly included assets. It does not
compile TeX, fit a model, refresh scientific products, or restore retired plots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import zipfile

from .publication_layout import (
    CURRENT_FIGURES, CURRENT_LAYOUT_VERSION, CURRENT_TABLES,
    FIGURES, PUBLICATION_LAYOUT_VERSION, TABLE_INPUTS,
)


def inspect_manuscript(source):
    source = Path(source).resolve()
    text = source.read_text(encoding="utf-8")
    active = re.sub(r"(?<!\\)%[^\n]*", "", text)
    if re.search(r"\\(?:linenumbers|usepackage\{lineno\})", active):
        raise ValueError("The current manuscript must not enable line numbers.")
    blocks = [body for _, body in re.findall(
        r"\\begin\{(figure\*?)\}(?:\[[^]]*\])?(.*?)\\end\{\1\}", active, re.S
    )]
    figures = []
    for block in blocks:
        asset = re.search(r"\\figureasset\{([^}]+)\}", block)
        label = re.search(r"\\label\{([^}]+)\}", block)
        if not asset or not label:
            raise ValueError("Every manuscript figure needs an asset and label.")
        figures.append((label[1], asset[1]))
    legacy_figures = [(label, target) for label, target, _ in FIGURES]
    if figures == [(label, Path(target).name) for label, target in CURRENT_FIGURES]:
        layout, version = CURRENT_FIGURES, CURRENT_LAYOUT_VERSION
    elif figures == [(label, Path(target).name) for label, target in legacy_figures]:
        layout, version = legacy_figures, PUBLICATION_LAYOUT_VERSION
    else:
        raise ValueError("Figure labels/assets/order differ from the current publication layout.")
    tables = re.findall(r"\\(?:input|include)\{([^}]+)\}", active)
    table_blocks = re.findall(
        r"\\begin\{(table\*?)\}(?:\[[^]]*\])?(.*?)\\end\{\1\}", active, re.S
    )
    inline_labels = []
    for _, block in table_blocks:
        if re.search(r"\\begin\{tabular\*?\}", block):
            label = re.search(r"\\label\{([^}]+)\}", block)
            if not label:
                raise ValueError("Every inline manuscript table needs a label.")
            inline_labels.append(label[1])
    if version == CURRENT_LAYOUT_VERSION:
        if tables or tuple(inline_labels) != CURRENT_TABLES or len(table_blocks) != len(CURRENT_TABLES):
            raise ValueError("The current manuscript requires its three labeled inline tables in publication order.")
    elif tables:
        if tuple(tables) != TABLE_INPUTS or any(
            label in inline_labels for label in ("tab:noisy", "tab:evidence")
        ):
            raise ValueError("External tables must be the two current fragments without inline duplicates.")
    elif inline_labels != ["tab:production", "tab:noisy", "tab:evidence"] or len(table_blocks) != 3:
        raise ValueError("The inline manuscript must contain the three current labeled tables.")
    contents = re.search(r"\\textbf\{Contents\.\}([^\n]*)", active)
    if contents:
        last_supplement = [label for label, _ in layout if label.startswith("supp:")][-1]
        listed = re.findall(r"\\ref\{(supp:[^}]+)\}", contents[1])
        if listed and listed[-1] != last_supplement:
            raise ValueError("Supplementary contents do not include the final current figure.")
    body = active.split(r"\begin{thebibliography}", 1)[0]
    labels = [label for label, _ in layout]
    references = []
    for match in re.finditer(r"\\ref\{([^}]+)\}(?:\s*--\s*\\ref\{([^}]+)\})?", body):
        first, last = match.groups()
        if last and first in labels and last in labels:
            start, stop = labels.index(first), labels.index(last)
            if first.split(":")[0] != last.split(":")[0] or stop < start:
                raise ValueError("Invalid manuscript figure-reference range.")
            references.extend(labels[start:stop + 1])
        else:
            references.extend(label for label in (first, last) if label is not None)
    first_citations = {}
    for family in ("fig:", "ed:", "supp:"):
        order = [label for label in labels if label.startswith(family)]
        seen = list(dict.fromkeys(label for label in references if label in order))
        ranks = [order.index(label) for label in seen]
        if version == PUBLICATION_LAYOUT_VERSION and ranks != sorted(ranks):
            raise ValueError(f"First citations are out of order for {family}: {seen}")
        first_citations[family] = seen
    return {
        "layout_version": version,
        "figure_order": [target for _, target in layout],
        "table_inputs": tables,
        "inline_table_labels": inline_labels,
        "first_citations": first_citations,
        "line_numbers_enabled": False,
    }


def package_manuscript(source, bundle, *, pdf=None, includes=()):
    source, bundle = Path(source).resolve(), Path(bundle).resolve()
    report = inspect_manuscript(source)
    base = source.parent
    files = {source.name: source, "manuscript.tex": source}

    def resource(relative):
        path = (base / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(base):
            raise ValueError(f"Manuscript include escapes its source directory: {relative}")
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    for target in report["figure_order"]:
        relative = "figures/" + Path(target).name
        files[relative] = resource(relative)
    for relative in report["table_inputs"]:
        files[relative] = resource(relative)
    for relative in includes:
        path = resource(relative)
        additions = sorted(path.rglob("*")) if path.is_dir() else [path]
        for item in additions:
            if not item.is_file() or item.name.startswith("."):
                continue
            if not item.resolve().is_relative_to(base):
                raise ValueError(f"Manuscript include escapes its source directory: {item}")
            key = item.relative_to(base).as_posix()
            if key.startswith(("figures/", "tables/")) and key not in files:
                raise ValueError(f"Unreferenced manuscript asset in include: {key}")
            if key in files and files[key] != item:
                raise ValueError(f"Duplicate manuscript include: {key}")
            files[key] = item
    if pdf is not None:
        pdf = Path(pdf).resolve()
        if not pdf.read_bytes().startswith(b"%PDF"):
            raise ValueError("The supplied compiled manuscript is not a PDF.")
        files["nature_astronomy_manuscript_draft.pdf"] = pdf
    if bundle in files.values():
        raise ValueError("Bundle destination would overwrite a source file.")
    report["files"] = [
        {"path": name, "bytes": path.stat().st_size,
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in sorted(files.items())
    ]
    report["inference_executed"] = False
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=bundle.parent, suffix=".zip", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, name)
            archive.writestr("manuscript_package_manifest.json", json.dumps(report, indent=2) + "\n")
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("Manuscript bundle failed its integrity check.")
        temporary.replace(bundle)
    finally:
        temporary.unlink(missing_ok=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--bundle", type=Path, help="Omit to validate the TeX layout only.")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--include", action="append", default=[], help="Explicit file/directory relative to the TeX source; repeat as needed.")
    args = parser.parse_args()
    report = (package_manuscript(args.source, args.bundle, pdf=args.pdf, includes=args.include)
              if args.bundle else inspect_manuscript(args.source))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
