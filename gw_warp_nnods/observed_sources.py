from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_RZ_COLUMNS = ("R_kpc", "Z_kpc")
ERROR_COLUMNS = ("R_err_low", "R_err_high", "Z_err_low", "Z_err_high")


def observed_disk_dwd_path(cfg) -> Path:
    entry = cfg.get("observed_disk_dwd_systems", {}) or cfg.get("verification_binaries", {})
    return Path(entry.get("input_csv", "./data/galactic_disk_dwd_systems.csv"))


def load_observed_disk_dwd_systems(cfg) -> pd.DataFrame:
    path = observed_disk_dwd_path(cfg)
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_RZ_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"{path} is missing required observed-source columns: {missing}")
    out = df.copy()
    for col in REQUIRED_RZ_COLUMNS + ERROR_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce") if col in out else 0.0
    good = np.isfinite(out["R_kpc"]) & np.isfinite(out["Z_kpc"])
    return out.loc[good].reset_index(drop=True)


def overlay_observed_rz(ax, observed: pd.DataFrame | None, label: str = "known Galactic DWDs"):
    if observed is None or len(observed) == 0:
        return
    xerr = np.vstack([
        np.clip(observed["R_err_low"].to_numpy(float), 0.0, None),
        np.clip(observed["R_err_high"].to_numpy(float), 0.0, None),
    ])
    yerr = np.vstack([
        np.clip(observed["Z_err_low"].to_numpy(float), 0.0, None),
        np.clip(observed["Z_err_high"].to_numpy(float), 0.0, None),
    ])
    ax.errorbar(
        observed["R_kpc"].to_numpy(float),
        observed["Z_kpc"].to_numpy(float),
        xerr=xerr,
        yerr=yerr,
        fmt="D",
        ms=3.6,
        mfc="none",
        mec="k",
        ecolor="k",
        elinewidth=0.65,
        capsize=1.5,
        alpha=0.9,
        label=label,
        zorder=8,
    )
