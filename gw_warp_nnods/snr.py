from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from .tdi_gwspace import (
    GWSpaceTDIBackend,
    carrier_phase_shifted_row,
    normalise_tdi_channels,
    psd_dict_from_gwspace,
    quadrature_mean_product,
    require_analytic_carrier_phase_average,
)

__SNR_PATCH_VERSION__ = "analytic-carrier-phase-hard-network-v4"
YEAR_S = 31557600.0


def snr_config_fingerprint(cfg):
    payload = {
        "schema": __SNR_PATCH_VERSION__,
        "observing": cfg.get("observing", {}),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def snr_cache_is_current(df, cfg):
    required = {"snr_schema_version", "snr_config_fingerprint", "rho_network", "detected_network"}
    if not required.issubset(df.columns) or len(df) == 0:
        return False
    return (
        set(df["snr_schema_version"].dropna().astype(str).unique()) == {__SNR_PATCH_VERSION__}
        and set(df["snr_config_fingerprint"].dropna().astype(str).unique()) == {snr_config_fingerprint(cfg)}
    )


def _noise_options(cfg):
    obs = cfg.get("observing", {})
    noise = obs.get("gwspace_noise", {}) or {}
    return {
        "unit": noise.get("unit", obs.get("psd_unit", obs.get("unit", "relative_frequency"))),
        "TDIgen": int(noise.get("TDIgen", obs.get("TDIgen", 1))),
        "wd_foreground": float(noise.get("wd_foreground", obs.get("wd_foreground", 0.0))),
    }


def _use_gwspace(cfg) -> bool:
    obs = cfg.get("observing", {})
    gwspace = obs.get("gwspace", {}) or {}
    return bool(gwspace.get("use_gwspace", obs.get("use_gwspace", True)))


def _safe_psd(value, detector, channel):
    arr = np.asarray(value, dtype=float)
    if arr.shape != ():
        arr = np.asarray(arr).reshape(-1)[0]
    psd = float(arr)
    if not np.isfinite(psd) or psd <= 0.0:
        raise ValueError(f"Invalid PSD for {detector}:{channel}: {psd}")
    return psd


def get_backend_channels(backend, row_dict, detector):
    """Call backend.channels, with compatibility for stale local backend copies."""
    bound = getattr(backend, "channels", None)
    if callable(bound):
        return bound(row_dict, detector=detector)
    class_method = getattr(type(backend), "channels", None)
    if callable(class_method):
        return class_method(backend, row_dict, detector=detector)
    raise TypeError("GWSpaceTDIBackend.channels is not callable; check tdi_gwspace.py.")


def inner_product_time(
    chans,
    f0,
    detector,
    Tobs,
    cfg,
    channel_names=None,
    quadrature_channels=None,
):
    """Single-frequency inner product with exact carrier-phase averaging."""
    require_analytic_carrier_phase_average(cfg)
    if quadrature_channels is None:
        raise ValueError(
            "Publication SNR requires the pi/2 carrier quadrature; a single "
            "sparsely sampled real carrier is not a converged time integral."
        )
    names = normalise_tdi_channels(channel_names or tuple(chans.keys()))
    opts = _noise_options(cfg)
    psds = psd_dict_from_gwspace(
        f0,
        detector,
        channels=names,
        unit=opts["unit"],
        TDIgen=opts["TDIgen"],
        wd_foreground=opts["wd_foreground"],
    )

    rho2 = 0.0
    for ch, arr in chans.items():
        key = str(ch).upper()
        data = np.asarray(arr, dtype=float)
        if ch not in quadrature_channels and key not in quadrature_channels:
            raise KeyError(f"Missing carrier quadrature for TDI channel {key}.")
        quadrature = np.asarray(
            quadrature_channels.get(ch, quadrature_channels.get(key)),
            dtype=float,
        )
        if data.ndim != 1:
            data = np.ravel(data)
        if quadrature.ndim != 1:
            quadrature = np.ravel(quadrature)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        quadrature = np.nan_to_num(
            quadrature, nan=0.0, posinf=0.0, neginf=0.0
        )
        psd = _safe_psd(psds.get(key), detector, key)
        phase_averaged_power = quadrature_mean_product(
            data, quadrature, data, quadrature
        )
        rho2 += 2.0 * float(Tobs) * phase_averaged_power / psd
    return float(rho2)


def snr_one(row_dict, cfg):
    obs = cfg.get("observing", {})
    carrier_method = require_analytic_carrier_phase_average(cfg)
    n_time = int(obs.get("n_time_samples", 1024))
    Tobs_years = obs.get("Tobs_years", {}) or {}
    detectors = list(obs.get("detectors", ["LISA"]))
    tdi_channels = obs.get("tdi_channels", "AET")
    opts = _noise_options(cfg)

    out = {}
    rho2_net = 0.0
    for det in detectors:
        Tobs_yr = float(Tobs_years.get(det, 4.0))
        Tobs = Tobs_yr * YEAR_S
        backend = GWSpaceTDIBackend(
            n_time_samples=n_time,
            t_obs_years=Tobs_yr,
            channels=tdi_channels,
            TDIgen=opts["TDIgen"],
            use_gwspace=_use_gwspace(cfg),
            time_grid=obs.get("time_grid", "midpoint"),
        )
        chans = get_backend_channels(backend, row_dict, detector=det)
        quadrature_chans = get_backend_channels(
            backend,
            carrier_phase_shifted_row(row_dict),
            detector=det,
        )
        rho2 = inner_product_time(
            chans,
            row_dict["f_gw"],
            det,
            Tobs,
            cfg,
            channel_names=tuple(chans.keys()),
            quadrature_channels=quadrature_chans,
        )
        out[f"rho_{det}"] = float(np.sqrt(max(rho2, 0.0)))
        rho2_net += rho2
    out["rho_network"] = float(np.sqrt(max(rho2_net, 0.0)))
    out["carrier_phase_average"] = carrier_method
    return out


def _make_unique_columns(df: pd.DataFrame) -> pd.DataFrame:
    seen = {}
    cols = []
    changed = False
    for col in map(str, df.columns):
        if col not in seen:
            seen[col] = 0
            cols.append(col)
        else:
            seen[col] += 1
            cols.append(f"{col}__dup{seen[col]}")
            changed = True
    if changed:
        df = df.copy()
        df.columns = cols
    return df


def compute_snr_catalogue(df, cfg, outfile=None):
    thr = float(cfg.get("observing", {}).get("detection_snr_threshold", 7.0))
    pre = cfg.get("observing", {}).get("prefilter_snr", None)
    if pre is not None:
        raise ValueError(
            "Publication config should use prefilter_snr: null. If enabling prefilter, validate zero missed detections."
        )

    rows = df.to_dict("records")
    par = cfg.get("parallel", {}) or {}
    results = []
    if par.get("enabled", False):
        ctx = mp.get_context(par.get("start_method", "fork"))
        workers = int(par.get("workers", 4))
        chunksize = int(par.get("chunksize", 16))
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            iterator = ex.map(snr_one, rows, repeat(cfg), chunksize=chunksize)
            results = list(tqdm(iterator, total=len(rows), desc="Formal GWSpace TDI SNR"))
    else:
        for r in tqdm(rows, desc="Formal GWSpace TDI SNR"):
            results.append(snr_one(r, cfg))

    snr = pd.DataFrame(results)
    out = pd.concat([df.reset_index(drop=True), snr], axis=1)
    out = _make_unique_columns(out)
    out["detected_LISA"] = out.get("rho_LISA", 0) >= thr
    out["detected_network"] = out["rho_network"] >= thr
    out["snr_schema_version"] = __SNR_PATCH_VERSION__
    out["snr_config_fingerprint"] = snr_config_fingerprint(cfg)
    out["detection_rule"] = f"rho_network >= {thr:g}"

    if outfile:
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(outfile, index=False)
    return out
