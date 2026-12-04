from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

YEAR = 31557600.0
C_SI = 299792458.0
G_SI = 6.67430e-11
MSUN_SI = 1.98847e30
TSUN = 4.925490947e-6
KPC_M = 3.0856775814913673e19
KPC_IN_SECONDS = KPC_M / C_SI


def expand_env(obj):
    if isinstance(obj, str):
        return os.path.expandvars(os.path.expanduser(obj))
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    return obj


def load_config(path):
    with open(path, 'r') as f:
        return expand_env(yaml.safe_load(f))


def ensure_dir(path):
    p=Path(path); p.mkdir(parents=True, exist_ok=True); return p


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def pdf_output_path(path):
    """Return *path* with a .pdf suffix and create its parent directory."""
    out = Path(path).with_suffix(".pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def save_figure_pdf(fig, path, dpi=300, bbox_inches="tight", **kwargs):
    """Save a Matplotlib figure as publication-ready PDF.

    The suffix is forced to ``.pdf`` so callers cannot accidentally emit mixed
    PNG/EPS output. Vector artists remain vector objects; explicitly rasterized
    map/scatter artists are embedded at the requested DPI.
    """
    out = pdf_output_path(path)
    fig.savefig(out, format="pdf", dpi=dpi, bbox_inches=bbox_inches, **kwargs)
    return out
