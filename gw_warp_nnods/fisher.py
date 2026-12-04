from __future__ import annotations

import inspect
import json
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .coordinates import (
    cart_to_cyl,
    cyl_to_cart,
    galactic_to_ecliptic,
    galactocentric_to_heliocentric,
    heliocentric_ecliptic_to_galactocentric,
    jacobian_galcoords_wrt_obs,
    sun_position_from_config,
)
from .tdi_gwspace import (
    GWSpaceTDIBackend,
    carrier_phase_shifted_row,
    psd_from_gwspace_or_config,
    quadrature_mean_product,
    require_analytic_carrier_phase_average,
)
from .utils import KPC_IN_SECONDS, TSUN

try:
    # New publication-mode tdi_gwspace.py exposes channel-by-channel PSDs.
    from .tdi_gwspace import psd_dict_from_gwspace
except Exception:  # pragma: no cover - compatibility with older tdi_gwspace.py
    psd_dict_from_gwspace = None


__FISHER_PATCH_VERSION__ = "analytic-carrier-measurement-likelihood-8d-fisher-v14"

MEASUREMENT_LIKELIHOOD_COVARIANCE = "measurement_likelihood"
MEASUREMENT_INFORMATION_SOURCE = "Gamma_data"

PARAMS = ["lnA", "cosi", "psi", "theta", "phi", "f0", "fdot", "phi0"]
YEAR_S = 31557600.0

GALACTOCENTRIC_COVARIANCE_COLUMNS = (
    "cov_R_R_kpc2",
    "cov_R_phi_kpc_rad",
    "cov_R_Z_kpc2",
    "cov_phi_phi_rad2",
    "cov_phi_Z_kpc_rad",
    "cov_Z_Z_kpc2",
)

CARTESIAN_COVARIANCE_COLUMNS = (
    "cov_X_X_kpc2",
    "cov_X_Y_kpc2",
    "cov_X_Z_kpc2",
    "cov_Y_Y_kpc2",
    "cov_Y_Z_kpc2",
    "cov_Z_Z_kpc2",
)

OBSERVATIONAL_COVARIANCE_COLUMNS = (
    "cov_lnD_lnD",
    "cov_lnD_theta_ecl_rad",
    "cov_lnD_phi_ecl_rad",
    "cov_theta_ecl_theta_ecl_rad2",
    "cov_theta_ecl_phi_ecl_rad2",
    "cov_phi_ecl_phi_ecl_rad2",
)


def fisher_config_fingerprint(cfg):
    require_measurement_likelihood_fisher_config(cfg)
    fisher_cfg = {
        key: value
        for key, value in (cfg.get("fisher", {}) or {}).items()
        if key not in {"write_csv", "prior_sigma"}
    }
    fisher_cfg["covariance_semantics"] = configured_fisher_covariance_semantics(
        cfg
    )
    fisher_cfg["prior_precision_scale"] = configured_fisher_prior_scale(cfg)
    payload = {
        "schema": __FISHER_PATCH_VERSION__,
        "observing": cfg.get("observing", {}),
        "fisher": fisher_cfg,
        "sun_position_kpc": sun_position_from_config(cfg).tolist(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _normalise_channel_names(channels):
    """Return a stable tuple such as ('A','E','T') or ('X','Y','Z')."""
    if isinstance(channels, str):
        raw = channels.strip().upper()
        if not raw:
            return ("A", "E", "T")
        if "," in raw:
            names = [x.strip().upper() for x in raw.split(",") if x.strip()]
        elif raw in {"AET", "XYZ", "AE", "XY", "A", "E", "T", "X", "Y", "Z"}:
            names = list(raw)
        else:
            names = [raw]
    else:
        names = [str(x).strip().upper() for x in channels if str(x).strip()]

    allowed = {"A", "E", "T", "X", "Y", "Z"}
    names = tuple(x for x in names if x in allowed)
    return names if names else ("A", "E", "T")


def _detectors_for_set(cfg, detector_set="LISA"):
    """Map Fisher detector-set labels to concrete detector names."""
    ds = str(detector_set).strip()
    if ds.upper() == "NETWORK":
        return list(cfg.get("observing", {}).get("detectors", ["LISA"]))
    if ds.upper() == "ALL":
        return list(cfg.get("observing", {}).get("detectors", ["LISA"]))
    # Keep historical behaviour: detector_set='LISA' means LISA only.
    return [ds]


def _noise_options(cfg):
    """Read GWSpace noise options from either old flat keys or nested keys."""
    obs = cfg.get("observing", {})
    noise = obs.get("gwspace_noise", {}) or {}

    return {
        "unit": noise.get("unit", obs.get("psd_unit", obs.get("unit", "relative_frequency"))),
        "TDIgen": int(noise.get("TDIgen", obs.get("TDIgen", 1))),
        "wd_foreground": float(noise.get("wd_foreground", obs.get("wd_foreground", 0.0))),
    }


def _use_gwspace(cfg):
    obs = cfg.get("observing", {})
    gwspace = obs.get("gwspace", {}) or {}
    return bool(gwspace.get("use_gwspace", obs.get("use_gwspace", True)))


def _call_psd_dict(f_hz, detector, channels, cfg):
    """Get channel-by-channel PSDs, with robust fallback to scalar PSD."""
    names = _normalise_channel_names(channels)
    opts = _noise_options(cfg)

    if psd_dict_from_gwspace is not None:
        # Different tdi_gwspace.py revisions may expose slightly different
        # keyword names. Filter keywords by signature when possible.
        kwargs = {
            "channels": "".join(names),
            "unit": opts["unit"],
            "TDIgen": opts["TDIgen"],
            "wd_foreground": opts["wd_foreground"],
        }
        try:
            sig = inspect.signature(psd_dict_from_gwspace)
            kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        except Exception:
            pass
        try:
            out = psd_dict_from_gwspace(f_hz, detector, **kwargs)
            return {str(k).upper(): float(np.asarray(v).reshape(-1)[0]) for k, v in dict(out).items()}
        except TypeError:
            # Last compatibility attempt for a minimal implementation.
            out = psd_dict_from_gwspace(f_hz, detector, "".join(names))
            return {str(k).upper(): float(np.asarray(v).reshape(-1)[0]) for k, v in dict(out).items()}

    scalar = float(psd_from_gwspace_or_config(f_hz, detector))
    return {name: scalar for name in names}


def _safe_psd(psd):
    psd = float(psd)
    if not np.isfinite(psd) or psd <= 0.0:
        raise ValueError(f"Invalid non-positive PSD encountered in Fisher calculation: {psd}")
    return psd


def get_backend_channels(backend, row, detector):
    """Call backend.channels while remaining compatible with older broken files.

    Some early versions of tdi_gwspace.py assigned ``self.channels = 'AET'`` in
    __init__, which shadows the ``channels()`` method. New files should not do
    this, but keeping this helper makes Fisher robust to stale local copies.
    """
    channels_attr = getattr(backend, "channels", None)
    if callable(channels_attr):
        return channels_attr(row, detector=detector)

    class_channels = getattr(type(backend), "channels", None)
    if callable(class_channels):
        return class_channels(backend, row, detector=detector)

    raise TypeError(
        "GWSpaceTDIBackend.channels is not callable. Check tdi_gwspace.py and "
        "avoid assigning self.channels in __init__."
    )


def waveform_blocks(row, cfg, detector_set="LISA"):
    """Return channel blocks instead of one concatenated vector.

    Each block carries its detector name, channel name, observation time, and
    waveform array. This is required for final publication-mode Fisher
    calculations because each detector and TDI channel has its own PSD.
    """
    require_analytic_carrier_phase_average(cfg)
    detectors = _detectors_for_set(cfg, detector_set)
    obs = cfg.get("observing", {})
    fish = cfg.get("fisher", {})

    n_time = fish.get("n_time_samples", obs.get("n_time_samples", 1024))
    tdi_channels = obs.get("tdi_channels", "AET")
    requested = _normalise_channel_names(tdi_channels)

    blocks = []
    for det in detectors:
        Tobs_years = float(obs.get("Tobs_years", {}).get(det, 4.0))
        opts = _noise_options(cfg)
        backend = GWSpaceTDIBackend(
            n_time_samples=n_time,
            t_obs_years=Tobs_years,
            channels=tdi_channels,
            TDIgen=opts["TDIgen"],
            use_gwspace=_use_gwspace(cfg),
            time_grid=obs.get("time_grid", "midpoint"),
        )
        chans = get_backend_channels(backend, row, detector=det)
        if not isinstance(chans, dict):
            raise TypeError(f"backend.channels({det}) must return a dict, got {type(chans)!r}")

        # Prefer the requested order, but keep any returned keys if the backend
        # returns a subset or a custom order.
        upper_map = {str(k).upper(): v for k, v in chans.items()}
        ordered = [c for c in requested if c in upper_map]
        if not ordered:
            ordered = sorted(upper_map.keys())

        for ch in ordered:
            arr = np.asarray(upper_map[ch], dtype=float)
            if arr.ndim != 1:
                arr = np.ravel(arr)
            if not np.all(np.isfinite(arr)):
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            blocks.append(
                {
                    "detector": det,
                    "channel": ch,
                    "Tobs_seconds": Tobs_years * YEAR_S,
                    "data": arr,
                }
            )

    if not blocks:
        raise RuntimeError(f"No waveform blocks were generated for detector_set={detector_set!r}")
    return blocks


def waveform_quadrature_blocks(row, cfg, detector_set="LISA"):
    """Return the 0 and pi/2 carrier quadratures on one slow response grid."""
    phase0 = waveform_blocks(row, cfg, detector_set)
    phase90 = waveform_blocks(
        carrier_phase_shifted_row(row),
        cfg,
        detector_set,
    )
    _validate_matching_blocks(phase0, phase90, "carrier_phase_quadrature")
    return phase0, phase90


def _first_existing(row, names, default=np.nan):
    for name in names:
        if name in row:
            try:
                val = float(row[name])
            except Exception:
                continue
            if np.isfinite(val):
                return val
    return default


def _set_if_present_or_primary(row, names, value, primary):
    """Update all existing aliases; if none exists, set the primary name."""
    found = False
    for name in names:
        if name in row:
            row[name] = value
            found = True
    if not found:
        row[primary] = value


def perturb_row(row, p, step):
    r = dict(row)

    if p == "lnA":
        amp = _first_existing(
            r,
            ("gw_amplitude", "h0", "h_0", "amp", "amplitude", "Amplitude", "strain", "A"),
            np.nan,
        )
        lnA0 = float(r.get("lnA", np.log(amp if np.isfinite(amp) and amp > 0.0 else 1.0e-22)))
        lnA = lnA0 + step
        amp_new = float(np.exp(lnA))
        r["lnA"] = lnA
        _set_if_present_or_primary(
            r,
            ("gw_amplitude", "h0", "h_0", "amp", "amplitude", "Amplitude", "strain", "A"),
            amp_new,
            "gw_amplitude",
        )

    elif p == "cosi":
        cosi0 = _first_existing(r, ("cos_iota", "cosi", "cos_inc", "cosinclination"), np.nan)
        if not np.isfinite(cosi0):
            iota0 = _first_existing(r, ("iota_rad", "iota", "inclination", "inc"), 0.0)
            cosi0 = np.cos(iota0)
        c = float(np.clip(cosi0 + step, -0.999999, 0.999999))
        r["cos_iota"] = c
        r["cosi"] = c
        r["iota_rad"] = float(np.arccos(c))
        # Also update common non-suffixed aliases used by waveform adapters.
        if "iota" in r:
            r["iota"] = r["iota_rad"]
        if "inclination" in r:
            r["inclination"] = r["iota_rad"]

    elif p == "psi":
        psi0 = _first_existing(r, ("psi_rad", "psi", "polarization", "polarisation"), 0.0)
        psi = float(psi0 + step)
        r["psi_rad"] = psi
        r["psi"] = psi

    elif p == "theta":
        th0 = _first_existing(r, ("thetaS_rad", "theta", "colatitude", "ecl_colat"), np.nan)
        if not np.isfinite(th0):
            beta = _first_existing(r, ("beta", "lat", "latitude", "ecl_lat"), 0.0)
            th0 = 0.5 * np.pi - beta
        theta = float(th0 + step)
        r["thetaS_rad"] = theta
        r["theta"] = theta

    elif p == "phi":
        ph0 = _first_existing(r, ("phiS_rad", "phi", "lambda", "lon", "longitude", "ecl_lon"), 0.0)
        phi = float(ph0 + step)
        r["phiS_rad"] = phi
        r["phi"] = phi

    elif p == "f0":
        r["f_gw"] = float(r["f_gw"] + step)

    elif p == "fdot":
        aliases = ("f_gw_dot", "fdot", "f_dot", "dfdt", "dot_f")
        fdot0 = _first_existing(r, aliases, np.nan)
        if not np.isfinite(fdot0):
            raise KeyError(
                "The fdot Fisher parameter requires f_gw_dot (or a supported alias) "
                "for every source. Rebuild the intrinsic catalogue with the current gw_warp_nnods schema."
            )
        _set_if_present_or_primary(r, aliases, float(fdot0 + step), "f_gw_dot")

    elif p == "phi0":
        ph0 = _first_existing(r, ("phi0_rad", "phi0", "phase0", "phase", "varphi0"), 0.0)
        phi0 = float(ph0 + step)
        r["phi0_rad"] = phi0
        r["phi0"] = phi0

    else:
        raise ValueError(p)

    return r


def _row_at_cosi(row, cosine):
    """Return a row at an exact inclination cosine without endpoint clipping."""
    r = dict(row)
    cosine = float(cosine)
    if not -1.0 <= cosine <= 1.0:
        raise ValueError("Inclination cosine must lie in [-1, 1].")
    iota = float(np.arccos(cosine))
    r["cos_iota"] = cosine
    r["cosi"] = cosine
    r["iota_rad"] = iota
    if "iota" in r:
        r["iota"] = iota
    if "inclination" in r:
        r["inclination"] = iota
    return r


def _fisher_steps(row, cfg, params):
    user_steps = cfg.get("fisher", {}).get("steps", {}) or {}
    observing_times = cfg.get("observing", {}).get("Tobs_years", {}) or {}
    if isinstance(observing_times, dict) and observing_times:
        max_tobs_s = max(float(value) for value in observing_times.values()) * YEAR_S
    else:
        max_tobs_s = 4.0 * YEAR_S
    # A central fdot step that changes the terminal phase pi*fdot*Tobs^2 by
    # about 1e-3 rad is small enough for linearity but large enough to avoid
    # subtractive cancellation. It remains user-overridable in the YAML file.
    fdot_step = 1.0e-3 / (np.pi * max_tobs_s**2)
    defaults = {
        "lnA": 1e-5,
        "cosi": 1e-5,
        "psi": 1e-5,
        "theta": 1e-5,
        "phi": 1e-5,
        "f0": max(1e-10, float(row["f_gw"]) * 1e-7),
        "fdot": fdot_step,
        "phi0": 1e-5,
    }
    return {p: float(user_steps.get(p, defaults[p])) for p in params}


def _validate_matching_blocks(blocks_p, blocks_m, p):
    if len(blocks_p) != len(blocks_m):
        raise RuntimeError(f"Perturbation {p}: plus/minus waveform blocks have different lengths.")
    for bp, bm in zip(blocks_p, blocks_m):
        if bp["detector"] != bm["detector"] or bp["channel"] != bm["channel"]:
            raise RuntimeError(
                f"Perturbation {p}: plus/minus block mismatch "
                f"{bp['detector']}:{bp['channel']} vs {bm['detector']}:{bm['channel']}."
            )
        if len(bp["data"]) != len(bm["data"]):
            raise RuntimeError(
                f"Perturbation {p}: plus/minus arrays have different lengths for "
                f"{bp['detector']}:{bp['channel']}."
            )


def fisher_parameter_scales(params, observation_time_seconds):
    """Return ``d(theta_physical)/d(theta_dimensionless)``.

    Frequency and chirp are inverted as ``f*T`` and ``fdot*T**2``.  All other
    coordinates are already dimensionless.  This prevents an SVD/eigenvalue
    cutoff from comparing Hz and Hz/s directly with angles and log-amplitude.
    """
    T = float(observation_time_seconds)
    if not np.isfinite(T) or T <= 0.0:
        raise ValueError("observation_time_seconds must be finite and positive")
    scale = np.ones(len(params), dtype=float)
    for i, name in enumerate(params):
        if name == "f0":
            scale[i] = 1.0 / T
        elif name == "fdot":
            scale[i] = 1.0 / T**2
    return scale


def invert_fisher_dimensionless(Gamma_physical, params, observation_time_seconds, condition_max=1.0e12):
    """Regularize/invert a Fisher matrix only after dimensionless scaling."""
    Gamma_physical = 0.5 * (np.asarray(Gamma_physical, dtype=float) + np.asarray(Gamma_physical, dtype=float).T)
    scale = fisher_parameter_scales(params, observation_time_seconds)
    Gamma_scaled = scale[:, None] * Gamma_physical * scale[None, :]
    Gamma_scaled = 0.5 * (Gamma_scaled + Gamma_scaled.T)
    evals, evecs = np.linalg.eigh(Gamma_scaled)
    lam_max = float(np.nanmax(evals)) if evals.size else np.nan
    floor = (lam_max / float(condition_max)) if np.isfinite(lam_max) and lam_max > 0.0 else 1.0 / float(condition_max)
    clipped = evals < floor
    evals_regularized = np.where(clipped, floor, evals)
    covariance_scaled = (evecs * (1.0 / evals_regularized)) @ evecs.T
    covariance_physical = scale[:, None] * covariance_scaled * scale[None, :]
    Gamma_regularized_scaled = (evecs * evals_regularized) @ evecs.T
    identity = np.eye(len(params))
    raw_identity_error = float(np.linalg.norm(Gamma_scaled @ covariance_scaled - identity, ord=np.inf))
    regularized_identity_error = float(
        np.linalg.norm(Gamma_regularized_scaled @ covariance_scaled - identity, ord=np.inf)
    )
    positive = evals[evals > 0.0]
    raw_condition = np.inf if positive.size != evals.size or not positive.size else lam_max / float(np.min(positive))
    return covariance_physical, {
        "parameter_scale": scale,
        "Gamma_scaled": Gamma_scaled,
        "Gamma_regularized_scaled": Gamma_regularized_scaled,
        "covariance_scaled": covariance_scaled,
        "eigenvalues_scaled": evals,
        "eigenvalue_floor_scaled": float(floor),
        "clipped": clipped,
        "raw_condition_scaled": float(raw_condition),
        "regularized_condition_scaled": float(lam_max / floor) if np.isfinite(lam_max) else np.inf,
        "raw_identity_error": raw_identity_error,
        "regularized_identity_error": regularized_identity_error,
    }


def _chirp_mass_from_f_fdot(f_hz, fdot_hz_s):
    if not (np.isfinite(f_hz) and np.isfinite(fdot_hz_s) and f_hz > 0.0 and fdot_hz_s > 0.0):
        return np.nan
    factor = fdot_hz_s / ((96.0 / 5.0) * np.pi ** (8.0 / 3.0) * f_hz ** (11.0 / 3.0))
    return float(factor ** (3.0 / 5.0) / TSUN)


def chirp_distance_covariance(row, covariance, params):
    """Propagate the full 8-D covariance to chirp mass and distance.

    The diagonal-only values reproduce equations (30) and (31) of
    arXiv:2305.05202 for e=0 (with its eccentricity term omitted).  The full
    values additionally retain the measured A--f--fdot correlations and are
    used for the spatial covariance.
    """
    index = {name: i for i, name in enumerate(params)}
    required = {"lnA", "f0", "fdot"}
    if not required.issubset(index):
        raise KeyError(f"Distance inference requires Fisher parameters {sorted(required)}")
    f = float(row["f_gw"])
    fdot = _first_existing(row, ("f_gw_dot", "fdot", "f_dot", "dfdt", "dot_f"), np.nan)
    amplitude = _first_existing(
        row, ("gw_amplitude", "h0", "h_0", "amp", "amplitude", "Amplitude", "strain", "A"), np.nan
    )
    valid = bool(np.isfinite(f) and f > 0.0 and np.isfinite(fdot) and fdot > 0.0 and np.isfinite(amplitude) and amplitude > 0.0)
    if not valid:
        return {"valid": False, "gradient_lnD": np.full(len(params), np.nan)}

    gf = np.zeros(len(params), dtype=float)
    gd = np.zeros(len(params), dtype=float)
    gf[index["f0"]] = -11.0 / (5.0 * f)
    gf[index["fdot"]] = 3.0 / (5.0 * fdot)
    gd[index["lnA"]] = -1.0
    gd[index["f0"]] = -3.0 / f
    gd[index["fdot"]] = 1.0 / fdot
    sigma_lnMc = float(np.sqrt(max(gf @ covariance @ gf, 0.0)))
    sigma_lnD = float(np.sqrt(max(gd @ covariance @ gd, 0.0)))

    sigma_lnf = float(np.sqrt(max(covariance[index["f0"], index["f0"]], 0.0)) / f)
    sigma_lnfdot = float(np.sqrt(max(covariance[index["fdot"], index["fdot"]], 0.0)) / fdot)
    sigma_lnh0 = float(np.sqrt(max(covariance[index["lnA"], index["lnA"]], 0.0)))
    sigma_lnMc_eq30 = float(np.hypot((11.0 / 5.0) * sigma_lnf, (3.0 / 5.0) * sigma_lnfdot))
    sigma_lnD_eq31 = float(
        np.sqrt(((5.0 / 3.0) * sigma_lnMc_eq30) ** 2 + ((2.0 / 3.0) * sigma_lnf) ** 2 + sigma_lnh0**2)
    )
    chirp_mass = _chirp_mass_from_f_fdot(f, fdot)
    distance = (
        2.0 * (chirp_mass * TSUN) ** (5.0 / 3.0) * (np.pi * f) ** (2.0 / 3.0)
        / (amplitude * KPC_IN_SECONDS)
    )
    return {
        "valid": True,
        "chirp_mass_msun": float(chirp_mass),
        "distance_kpc": float(distance),
        "sigma_lnMc": sigma_lnMc,
        "sigma_lnD": sigma_lnD,
        "sigma_lnMc_eq30_diagonal": sigma_lnMc_eq30,
        "sigma_lnD_eq31_diagonal": sigma_lnD_eq31,
        "gradient_lnMc": gf,
        "gradient_lnD": gd,
    }


def fisher_prior_precision(cfg, params, scale=1.0):
    """Return the physical-coordinate Gaussian-prior precision matrix.

    ``scale`` is an audit knob: production uses zero, one adds the historical
    configured Gaussian prior, and values above one strengthen only that
    counterfactual prior. Numerical eigenvalue regularization remains
    controlled separately by ``svd_condition_max``.
    """
    scale = float(scale)
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError("Fisher prior scale must be finite and non-negative.")
    precision = np.zeros((len(params), len(params)), dtype=float)
    prior = cfg.get("fisher", {}).get("prior_sigma", {})
    for i, parameter in enumerate(params):
        sigma = prior.get(parameter, None)
        if sigma is not None and float(sigma) > 0.0:
            precision[i, i] = scale / float(sigma) ** 2
    return precision


def configured_fisher_prior_scale(cfg, override=None):
    """Return the physical-prior multiplier for one Fisher matrix.

    Production defaults to zero: coordinate covariance represents a Gaussian
    approximation to the measurement likelihood, not a posterior. Passing an
    explicit nonzero override is reserved for the legacy prior-sensitivity
    diagnostic and is rejected by the production ``compute_fisher`` entrypoint.
    """
    value = (
        (cfg.get("fisher", {}) or {}).get("prior_precision_scale", 0.0)
        if override is None
        else override
    )
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(
            "fisher.prior_precision_scale must be finite and non-negative."
        )
    return value


def configured_fisher_covariance_semantics(cfg) -> str:
    value = str(
        (cfg.get("fisher", {}) or {}).get(
            "covariance_semantics",
            MEASUREMENT_LIKELIHOOD_COVARIANCE,
        )
    ).strip().lower().replace("-", "_")
    if value != MEASUREMENT_LIKELIHOOD_COVARIANCE:
        raise ValueError(
            "fisher.covariance_semantics must be 'measurement_likelihood'; "
            "posterior/prior-regularized coordinate covariance is forbidden."
        )
    return value


def require_measurement_likelihood_fisher_config(cfg) -> dict:
    """Validate the production Fisher covariance contract."""
    semantics = configured_fisher_covariance_semantics(cfg)
    prior_scale = configured_fisher_prior_scale(cfg)
    if prior_scale != 0.0:
        raise ValueError(
            "Measurement-likelihood Fisher covariance requires "
            "fisher.prior_precision_scale=0; physical prior curvature must not "
            "be added to Gamma_data."
        )
    return {
        "covariance_semantics": semantics,
        "information_source": MEASUREMENT_INFORMATION_SOURCE,
        "prior_precision_scale": prior_scale,
    }


def numerical_fisher_one(
    row,
    cfg,
    detector_set="LISA",
    *,
    prior_scale=None,
    return_audit_matrices=False,
):
    carrier_method = require_analytic_carrier_phase_average(cfg)
    params = cfg.get("fisher", {}).get("parameters", PARAMS)
    steps = _fisher_steps(row, cfg, params)
    convergence_cfg = cfg.get("fisher", {}).get("step_convergence", {}) or {}
    check_steps = bool(convergence_cfg.get("enabled", True))
    use_richardson = bool(convergence_cfg.get("use_richardson", True))
    convergence_tolerance = float(convergence_cfg.get("relative_tolerance", 0.20))

    deriv_by_param = []
    step_relative_change = {}
    reference_phase0, reference_phase90 = waveform_quadrature_blocks(
        row, cfg, detector_set
    )
    reference_blocks = [
        {
            "detector": b["detector"],
            "channel": b["channel"],
            "Tobs_seconds": b["Tobs_seconds"],
            "n": len(b["data"]),
        }
        for b in reference_phase0
    ]

    for p in params:
        if p == "lnA":
            deriv_by_param.append(
                (
                    [np.asarray(block["data"], dtype=float) for block in reference_phase0],
                    [np.asarray(block["data"], dtype=float) for block in reference_phase90],
                )
            )
            step_relative_change[p] = 0.0
            continue
        if p == "phi0":
            deriv_by_param.append(
                (
                    [np.asarray(block["data"], dtype=float) for block in reference_phase90],
                    [-np.asarray(block["data"], dtype=float) for block in reference_phase0],
                )
            )
            step_relative_change[p] = 0.0
            continue
        if p == "psi":
            # GWSpace uses p_+=(p0_+ cos2psi + p0_x sin2psi) and
            # p_x=(-p0_+ sin2psi + p0_x cos2psi).  Therefore
            # dh/dpsi = 2 h(psi + pi/4), exactly, including the TDI response.
            shifted = waveform_quadrature_blocks(
                perturb_row(row, "psi", 0.25 * np.pi),
                cfg,
                detector_set,
            )
            deriv_by_param.append(
                tuple(
                    [
                        2.0 * np.asarray(block["data"], dtype=float)
                        for block in shifted[quadrature]
                    ]
                    for quadrature in range(2)
                )
            )
            step_relative_change[p] = 0.0
            continue
        if p == "cosi":
            # For fixed catalogue amplitude, hp is proportional to 1+c^2 and
            # hc to 2c.  If H0 and H1 denote the complete TDI response at
            # c=0 and c=1, respectively, then
            # dH/dc = H1 + 2(c-1)H0.  This is exact and avoids four
            # Richardson pairs for each carrier quadrature.
            cosine = _first_existing(
                row,
                ("cos_iota", "cosi", "cos_inc", "cosinclination"),
                np.nan,
            )
            if not np.isfinite(cosine):
                iota = _first_existing(
                    row,
                    ("iota_rad", "iota", "inclination", "inc"),
                    0.0,
                )
                cosine = float(np.cos(iota))
            cosine = float(np.clip(cosine, -1.0, 1.0))
            response_c0 = waveform_quadrature_blocks(
                _row_at_cosi(row, 0.0),
                cfg,
                detector_set,
            )
            response_c1 = waveform_quadrature_blocks(
                _row_at_cosi(row, 1.0),
                cfg,
                detector_set,
            )
            deriv_by_param.append(
                tuple(
                    [
                        np.asarray(at_one["data"], dtype=float)
                        + 2.0
                        * (cosine - 1.0)
                        * np.asarray(at_zero["data"], dtype=float)
                        for at_zero, at_one in zip(
                            response_c0[quadrature],
                            response_c1[quadrature],
                        )
                    ]
                    for quadrature in range(2)
                )
            )
            step_relative_change[p] = 0.0
            continue

        h = steps[p]
        blocks_p = waveform_quadrature_blocks(
            perturb_row(row, p, +h), cfg, detector_set
        )
        blocks_m = waveform_quadrature_blocks(
            perturb_row(row, p, -h), cfg, detector_set
        )
        for quadrature in range(2):
            _validate_matching_blocks(
                blocks_p[quadrature], blocks_m[quadrature], p
            )
        derivative_h = tuple(
            [
                (bp["data"] - bm["data"]) / (2.0 * h)
                for bp, bm in zip(blocks_p[quadrature], blocks_m[quadrature])
            ]
            for quadrature in range(2)
        )
        if check_steps:
            blocks_hp = waveform_quadrature_blocks(
                perturb_row(row, p, +0.5 * h), cfg, detector_set
            )
            blocks_hm = waveform_quadrature_blocks(
                perturb_row(row, p, -0.5 * h), cfg, detector_set
            )
            for quadrature in range(2):
                _validate_matching_blocks(
                    blocks_hp[quadrature], blocks_hm[quadrature], p
                )
            derivative_half = tuple(
                [
                    (bp["data"] - bm["data"]) / h
                    for bp, bm in zip(
                        blocks_hp[quadrature], blocks_hm[quadrature]
                    )
                ]
                for quadrature in range(2)
            )
            numerator = np.sqrt(
                sum(
                    float(np.sum((d2 - d1) ** 2))
                    for quadrature in range(2)
                    for d1, d2 in zip(
                        derivative_h[quadrature],
                        derivative_half[quadrature],
                    )
                )
            )
            denominator = np.sqrt(
                sum(
                    float(np.sum(d2**2))
                    for quadrature in range(2)
                    for d2 in derivative_half[quadrature]
                )
            )
            step_relative_change[p] = float(numerator / max(denominator, np.finfo(float).tiny))
            if use_richardson:
                derivative = tuple(
                    [
                        (4.0 * d2 - d1) / 3.0
                        for d1, d2 in zip(
                            derivative_h[quadrature],
                            derivative_half[quadrature],
                        )
                    ]
                    for quadrature in range(2)
                )
            else:
                derivative = derivative_half
        else:
            step_relative_change[p] = np.nan
            derivative = derivative_h
        deriv_by_param.append(derivative)

    npar = len(params)
    Gamma = np.zeros((npar, npar), dtype=float)

    # Cache PSD dictionaries per detector, because many blocks share one detector.
    psd_cache = {}
    tdi_channels = cfg.get("observing", {}).get("tdi_channels", "AET")

    for iblk, block in enumerate(reference_blocks):
        det = block["detector"]
        ch = block["channel"]
        Tobs = float(block["Tobs_seconds"])

        if det not in psd_cache:
            psd_cache[det] = _call_psd_dict(row["f_gw"], det, tdi_channels, cfg)

        psd = psd_cache[det].get(ch)
        if psd is None:
            # Be forgiving if PSD function returns only A/E/T while the backend
            # returned aliases or vice versa.
            psd = psd_cache[det].get(ch.upper())
        if psd is None:
            scalar = float(psd_from_gwspace_or_config(row["f_gw"], det))
            psd = scalar

        psd = _safe_psd(psd)

        for i in range(npar):
            di0 = np.asarray(deriv_by_param[i][0][iblk], dtype=float)
            di90 = np.asarray(deriv_by_param[i][1][iblk], dtype=float)
            for j in range(i, npar):
                dj0 = np.asarray(deriv_by_param[j][0][iblk], dtype=float)
                dj90 = np.asarray(deriv_by_param[j][1][iblk], dtype=float)
                # The slow grid resolves detector motion.  The fast carrier is
                # averaged analytically from its two orthogonal quadratures.
                averaged_product = quadrature_mean_product(
                    di0, di90, dj0, dj90
                )
                val = 2.0 * Tobs * averaged_product / psd
                Gamma[i, j] += val
                if j != i:
                    Gamma[j, i] += val

    Gamma = 0.5 * (Gamma + Gamma.T)
    Gamma_data = Gamma.copy()
    diagnostic_override = prior_scale is not None
    if diagnostic_override:
        prior_scale = configured_fisher_prior_scale(cfg, prior_scale)
        covariance_semantics = (
            MEASUREMENT_LIKELIHOOD_COVARIANCE
            if prior_scale == 0.0
            else "diagnostic_data_plus_scaled_physical_prior"
        )
        information_source = (
            MEASUREMENT_INFORMATION_SOURCE
            if prior_scale == 0.0
            else "Gamma_data_plus_scaled_Gamma_prior"
        )
    else:
        contract = require_measurement_likelihood_fisher_config(cfg)
        prior_scale = contract["prior_precision_scale"]
        covariance_semantics = contract["covariance_semantics"]
        information_source = contract["information_source"]
    prior_precision = fisher_prior_precision(cfg, params, scale=prior_scale)
    Gamma = (
        Gamma_data.copy()
        if prior_scale == 0.0
        else Gamma_data + prior_precision
    )

    cond_max = float(cfg.get("fisher", {}).get("svd_condition_max", 1e12))
    scaling_time = max(float(block["Tobs_seconds"]) for block in reference_blocks)
    Cov, inversion = invert_fisher_dimensionless(Gamma, params, scaling_time, condition_max=cond_max)
    clipped = inversion["clipped"]
    suffix = str(detector_set)
    max_step_change = float(np.nanmax(list(step_relative_change.values()))) if check_steps else np.nan
    identity_tolerance = float(cfg.get("fisher", {}).get("identity_tolerance", 1.0e-3))
    out = {
        f"carrier_phase_average_{suffix}": carrier_method,
        f"fisher_condition_{suffix}": inversion["raw_condition_scaled"],
        f"fisher_condition_regularized_{suffix}": inversion["regularized_condition_scaled"],
        f"fisher_n_clipped_{suffix}": int(np.sum(clipped)),
        f"fisher_clipped_fraction_{suffix}": float(np.mean(clipped)),
        f"fisher_scaling_time_s_{suffix}": float(scaling_time),
        f"fisher_gamma_c_identity_error_raw_{suffix}": inversion["raw_identity_error"],
        f"fisher_gamma_c_identity_error_regularized_{suffix}": inversion["regularized_identity_error"],
        f"fisher_gamma_c_identity_pass_{suffix}": bool(inversion["regularized_identity_error"] <= identity_tolerance),
        f"fisher_step_max_relative_change_{suffix}": max_step_change,
        f"fisher_step_convergence_pass_{suffix}": bool(not check_steps or max_step_change <= convergence_tolerance),
        f"fisher_prior_precision_scale_{suffix}": float(prior_scale),
        f"fisher_covariance_semantics_{suffix}": covariance_semantics,
        f"fisher_information_source_{suffix}": information_source,
    }
    for p in params:
        out[f"fisher_step_relative_change_{p}_{suffix}"] = step_relative_change[p]

    if bool(cfg.get("fisher", {}).get("strict_identity_check", True)) and not out[f"fisher_gamma_c_identity_pass_{suffix}"]:
        raise RuntimeError(
            f"Dimensionless Fisher inversion failed Gamma*C~=I for {suffix}: "
            f"error={inversion['regularized_identity_error']:.3e}."
        )
    if bool(convergence_cfg.get("strict", False)) and not out[f"fisher_step_convergence_pass_{suffix}"]:
        raise RuntimeError(
            f"Fisher derivative step convergence failed for {suffix}: "
            f"max relative change={max_step_change:.3e}."
        )

    for i, p in enumerate(params):
        out[f"sigma_{p}_{detector_set}"] = float(np.sqrt(max(Cov[i, i], 0.0)))

    # Chirp mass comes from (f, fdot); distance comes from (A, f, Mc).  The
    # complete covariance, not a diagonal error sum, is used below.
    gal_names = ("R", "phigal", "Z", "X", "Y")
    for ii, left in enumerate(gal_names):
        for right in gal_names[ii:]:
            out[f"cov_{left}_{right}_{detector_set}"] = np.nan

    try:
        parameter_index = {name: i for i, name in enumerate(params)}
        derived = chirp_distance_covariance(row, Cov, params)
        out[f"distance_inference_valid_{suffix}"] = bool(derived["valid"])
        if not derived["valid"]:
            raise ValueError("f, fdot and amplitude must be positive for chirp-mass/distance inference")
        distance_central = float(row["distance_kpc"])
        out[f"chirp_mass_from_f_fdot_msun_{suffix}"] = derived["chirp_mass_msun"]
        out[f"distance_from_f_fdot_A_kpc_{suffix}"] = derived["distance_kpc"]
        distance_relation_residual = abs(derived["distance_kpc"] - distance_central) / max(distance_central, 1.0e-12)
        distance_relation_tolerance = float(cfg.get("fisher", {}).get("distance_relation_tolerance", 1.0e-3))
        out[f"distance_relation_fractional_residual_{suffix}"] = distance_relation_residual
        out[f"distance_relation_consistent_{suffix}"] = bool(
            distance_relation_residual <= distance_relation_tolerance
        )
        out[f"fractional_chirp_mass_error_{suffix}"] = derived["sigma_lnMc"]
        out[f"fractional_distance_error_{suffix}"] = derived["sigma_lnD"]
        out[f"fractional_chirp_mass_error_eq30_diagonal_{suffix}"] = derived["sigma_lnMc_eq30_diagonal"]
        out[f"fractional_distance_error_eq31_diagonal_{suffix}"] = derived["sigma_lnD_eq31_diagonal"]
        out[f"sigma_chirp_mass_msun_{suffix}"] = derived["chirp_mass_msun"] * derived["sigma_lnMc"]
        out[f"sigma_distance_kpc_{suffix}"] = distance_central * derived["sigma_lnD"]
        out[f"chirp_mass_measurement_informative_{suffix}"] = bool(derived["sigma_lnMc"] < 1.0)
        out[f"distance_measurement_informative_{suffix}"] = bool(derived["sigma_lnD"] < 1.0)
        out[f"formal_fisher_distance_uncertainty_{suffix}"] = bool(derived["sigma_lnD"] >= 1.0)
        out[f"distance_uncertainty_regime_{suffix}"] = (
            "Non-informative Fisher regime (sigma_D/D >= 1; excluded)"
            if derived["sigma_lnD"] >= 1.0
            else "Locally informative Fisher regime (sigma_D/D < 1; retained)"
        )

        transform = np.zeros((3, len(params)), dtype=float)
        transform[0] = derived["gradient_lnD"]
        transform[1, parameter_index["theta"]] = 1.0
        transform[2, parameter_index["phi"]] = 1.0
        Cobs = transform @ Cov @ transform.T
        Cobs = 0.5 * (Cobs + Cobs.T)

        q_names = ("lnD", "theta", "phi")
        for ii, left in enumerate(q_names):
            for jj in range(ii, len(q_names)):
                right = q_names[jj]
                out[f"cov_{left}_{right}_{suffix}"] = float(Cobs[ii, jj])

        theta0 = _first_existing(row, ("thetaS_rad", "theta", "colatitude"), np.nan)
        phi0 = _first_existing(row, ("phiS_rad", "phi", "lambda", "lon"), np.nan)
        if not np.isfinite(theta0):
            theta0 = row["thetaS_rad"]
        if not np.isfinite(phi0):
            phi0 = row["phiS_rad"]

        J = jacobian_galcoords_wrt_obs(
            distance_central,
            theta0,
            phi0,
            sun_position_from_config(cfg),
        )
        Cgal = J @ Cobs @ J.T
        Cgal = 0.5 * (Cgal + Cgal.T)
        for name, val in zip(gal_names, np.sqrt(np.maximum(np.diag(Cgal), 0.0))):
            out[f"sigma_{name}_{detector_set}"] = float(val)
        for ii, left in enumerate(gal_names):
            for jj in range(ii, len(gal_names)):
                right = gal_names[jj]
                out[f"cov_{left}_{right}_{detector_set}"] = float(Cgal[ii, jj])
        out[f"sigma_pos3d_{detector_set}"] = float(
            np.sqrt(
                out[f"sigma_X_{detector_set}"] ** 2
                + out[f"sigma_Y_{detector_set}"] ** 2
                + out[f"sigma_Z_{detector_set}"] ** 2
            )
        )
        angular_det = max(float(Cobs[1, 1] * Cobs[2, 2] - Cobs[1, 2] ** 2), 0.0)
        delta_omega_sr = 2.0 * np.pi * abs(np.sin(theta0)) * np.sqrt(angular_det)
        out[f"delta_omega_sr_{suffix}"] = float(delta_omega_sr)
        out[f"delta_omega_deg2_{suffix}"] = float(delta_omega_sr * (180.0 / np.pi) ** 2)
    except (KeyError, ValueError, FloatingPointError, np.linalg.LinAlgError):
        out.setdefault(f"distance_inference_valid_{suffix}", False)

    if bool(cfg.get("fisher", {}).get("strict_distance_relation", True)) and out.get(
        f"distance_relation_consistent_{suffix}"
    ) is False:
        raise ValueError(
            "Injected A/f/fdot are inconsistent with the circular-GR chirp-mass distance relation: "
            f"fractional residual={out[f'distance_relation_fractional_residual_{suffix}']:.3e}."
        )

    if return_audit_matrices:
        # Private diagnostic fields are deliberately absent from the normal
        # catalogue path.  They let the prior-sensitivity audit reuse the
        # expensive waveform derivatives for several prior strengths without
        # changing or enlarging the production Fisher catalogue.
        out["_fisher_data_physical"] = Gamma_data
        out["_fisher_prior_physical"] = prior_precision
        out["_fisher_covariance_physical"] = Cov
        out["_fisher_parameters"] = tuple(params)
        out["_fisher_scaling_time_seconds"] = float(scaling_time)

    return out


def _make_unique_columns(df):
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


def _canonical_position_covariances(df):
    """Return one Galactocentric (R, phi, Z) covariance matrix per row."""
    n = len(df)
    cov = np.zeros((n, 3, 3), dtype=float)
    named = all(name in df for name in GALACTOCENTRIC_COVARIANCE_COLUMNS)
    if named:
        values = [df[name].to_numpy(dtype=float) for name in GALACTOCENTRIC_COVARIANCE_COLUMNS]
        cov[:, 0, 0] = values[0]
        cov[:, 0, 1] = cov[:, 1, 0] = values[1]
        cov[:, 0, 2] = cov[:, 2, 0] = values[2]
        cov[:, 1, 1] = values[3]
        cov[:, 1, 2] = cov[:, 2, 1] = values[4]
        cov[:, 2, 2] = values[5]
    else:
        aliases = (
            ("sigma_R_kpc", "sigma_R_Network"),
            ("sigma_phigal_rad", "sigma_phigal_Network"),
            ("sigma_Z_kpc", "sigma_Z_Network"),
        )
        for i, names in enumerate(aliases):
            sigma = None
            for name in names:
                if name in df:
                    sigma = df[name].to_numpy(dtype=float)
                    break
            if sigma is not None:
                cov[:, i, i] = sigma**2

    cov = np.where(np.isfinite(cov), cov, 0.0)
    cov = 0.5 * (cov + np.swapaxes(cov, 1, 2))
    return cov


def _canonical_cartesian_covariances(df):
    """Return one Galactocentric (X, Y, Z) covariance matrix per row."""
    if not all(name in df for name in CARTESIAN_COVARIANCE_COLUMNS):
        return None
    values = [df[name].to_numpy(dtype=float) for name in CARTESIAN_COVARIANCE_COLUMNS]
    cov = np.zeros((len(df), 3, 3), dtype=float)
    cov[:, 0, 0] = values[0]
    cov[:, 0, 1] = cov[:, 1, 0] = values[1]
    cov[:, 0, 2] = cov[:, 2, 0] = values[2]
    cov[:, 1, 1] = values[3]
    cov[:, 1, 2] = cov[:, 2, 1] = values[4]
    cov[:, 2, 2] = values[5]
    cov = np.where(np.isfinite(cov), cov, 0.0)
    return 0.5 * (cov + np.swapaxes(cov, 1, 2))


def _positive_semidefinite_factors(cov):
    """Return square-root factors after clipping numerical negative modes."""
    if len(cov) == 0:
        return np.empty((0, 3, 3)), np.empty(0, dtype=int)
    evals, evecs = np.linalg.eigh(cov)
    scale = np.maximum(np.max(np.abs(evals), axis=1), 1.0)
    tolerance = 1.0e-12 * scale[:, None]
    materially_negative = np.sum(evals < -tolerance, axis=1)
    evals = np.maximum(evals, 0.0)
    factors = evecs * np.sqrt(evals)[:, None, :]
    return factors, materially_negative.astype(int)


def _canonical_observational_covariances(df, detector_set=None):
    """Return covariance in q=(ln D, ecliptic theta, ecliptic phi)."""
    detector = "Network" if detector_set is None else str(detector_set)
    detector_names = tuple(
        f"{stem}_{detector}"
        for stem in (
            "cov_lnD_lnD",
            "cov_lnD_theta",
            "cov_lnD_phi",
            "cov_theta_theta",
            "cov_theta_phi",
            "cov_phi_phi",
        )
    )
    canonical_names = OBSERVATIONAL_COVARIANCE_COLUMNS
    names = (
        detector_names
        if all(name in df for name in detector_names)
        else canonical_names
    )
    if not all(name in df for name in names):
        return None
    values = [df[name].to_numpy(dtype=float) for name in names]
    cov = np.zeros((len(df), 3, 3), dtype=float)
    cov[:, 0, 0] = values[0]
    cov[:, 0, 1] = cov[:, 1, 0] = values[1]
    cov[:, 0, 2] = cov[:, 2, 0] = values[2]
    cov[:, 1, 1] = values[3]
    cov[:, 1, 2] = cov[:, 2, 1] = values[4]
    cov[:, 2, 2] = values[5]
    cov = np.where(np.isfinite(cov), cov, 0.0)
    return 0.5 * (cov + np.swapaxes(cov, 1, 2))


def _attach_network_canonical_covariances(df):
    """Attach unambiguous canonical Network covariance columns.

    Galactocentric ``phi`` and ecliptic ``phi`` are different coordinates and
    must never share a canonical column.  Keeping the maps separate makes a
    future namespace collision a hard error rather than silently overwriting a
    dictionary entry.
    """
    spatial_map = {
        "cov_R_R_kpc2": "cov_R_R_Network",
        "cov_R_phi_kpc_rad": "cov_R_phigal_Network",
        "cov_R_Z_kpc2": "cov_R_Z_Network",
        "cov_phi_phi_rad2": "cov_phigal_phigal_Network",
        "cov_phi_Z_kpc_rad": "cov_phigal_Z_Network",
        "cov_Z_Z_kpc2": "cov_Z_Z_Network",
        "cov_X_X_kpc2": "cov_X_X_Network",
        "cov_X_Y_kpc2": "cov_X_Y_Network",
        "cov_X_Z_kpc2": "cov_Z_X_Network",
        "cov_Y_Y_kpc2": "cov_Y_Y_Network",
        "cov_Y_Z_kpc2": "cov_Z_Y_Network",
    }
    observational_map = {
        "cov_lnD_lnD": "cov_lnD_lnD_Network",
        "cov_lnD_theta_ecl_rad": "cov_lnD_theta_Network",
        "cov_lnD_phi_ecl_rad": "cov_lnD_phi_Network",
        "cov_theta_ecl_theta_ecl_rad2": "cov_theta_theta_Network",
        "cov_theta_ecl_phi_ecl_rad2": "cov_theta_phi_Network",
        "cov_phi_ecl_phi_ecl_rad2": "cov_phi_phi_Network",
    }
    overlap = set(spatial_map).intersection(observational_map)
    if overlap:
        raise RuntimeError(f"Galactocentric/ecliptic covariance namespace collision: {sorted(overlap)}")
    out = df.copy()
    for canonical, detector_column in {**spatial_map, **observational_map}.items():
        if detector_column in out:
            out[canonical] = out[detector_column].to_numpy(dtype=float)
    return out


def _canonicalize_ecliptic_angles(theta, phi):
    """Map arbitrary Gaussian angular draws onto the physical sphere."""
    theta = np.mod(np.asarray(theta, dtype=float), 2.0 * np.pi)
    phi = np.asarray(phi, dtype=float).copy()
    reflected = theta > np.pi
    theta[reflected] = 2.0 * np.pi - theta[reflected]
    phi[reflected] += np.pi
    return theta, np.mod(phi, 2.0 * np.pi)


def draw_observed_positions(
    df,
    cfg,
    seed=None,
    simulate=True,
    center="truth",
    detector_set="Network",
):
    """Draw correlated detector-Fisher positions without overwriting truth.

    The primary approximation is Gaussian in ``(ln D, theta, phi)``.  It is
    transformed nonlinearly to Galactocentric coordinates, which guarantees a
    positive distance and avoids the large-error bias of a Cartesian Gaussian.
    Legacy Cartesian/R-phi-Z covariances are retained only as explicit
    fallbacks for non-publication test catalogues.
    """
    out = df.copy()
    required = {"R_kpc", "phi_rad", "Z_kpc"}
    if not required.issubset(out.columns):
        return out

    for name in ("R", "phi", "Z"):
        truth_name = f"{name}_true_kpc" if name != "phi" else "phi_true_rad"
        source_name = f"{name}_kpc" if name != "phi" else "phi_rad"
        if truth_name not in out:
            out[truth_name] = out[source_name].to_numpy(dtype=float)

    Xtrue, Ytrue, _ = cyl_to_cart(
        out["R_true_kpc"].to_numpy(dtype=float),
        out["phi_true_rad"].to_numpy(dtype=float),
        out["Z_true_kpc"].to_numpy(dtype=float),
    )
    if "X_true_kpc" not in out:
        out["X_true_kpc"] = Xtrue
    if "Y_true_kpc" not in out:
        out["Y_true_kpc"] = Ytrue

    if center == "observed":
        cartesian_centre_names = ("X_observed_kpc", "Y_observed_kpc", "Z_observed_kpc")
        cylindrical_centre_names = ("R_observed_kpc", "phi_observed_rad", "Z_observed_kpc")
        q_centre_names = ("ln_distance_observed", "theta_observed_rad", "phi_ecl_observed_rad")
        if not all(name in out for name in q_centre_names):
            raise KeyError("center='observed' requires lnD/theta/phi observed columns.")
    elif center == "truth":
        cartesian_centre_names = ("X_true_kpc", "Y_true_kpc", "Z_true_kpc")
        cylindrical_centre_names = ("R_true_kpc", "phi_true_rad", "Z_true_kpc")
        q_centre_names = ("distance_kpc", "thetaS_rad", "phiS_rad")
    else:
        raise ValueError("center must be 'truth' or 'observed'.")

    if seed is None:
        inference = cfg.get("inference", {}) or {}
        seed = int(inference.get("measurement_noise_seed", cfg.get("random_seed", 1234) + 1701))
    rng = np.random.default_rng(int(seed))

    observational_cov = _canonical_observational_covariances(
        out, detector_set=detector_set
    )
    if observational_cov is not None:
        if center == "truth":
            centre_q = np.column_stack(
                (
                    np.log(np.maximum(out[q_centre_names[0]].to_numpy(dtype=float), np.finfo(float).tiny)),
                    out[q_centre_names[1]].to_numpy(dtype=float),
                    out[q_centre_names[2]].to_numpy(dtype=float),
                )
            )
        else:
            centre_q = np.column_stack([out[name].to_numpy(dtype=float) for name in q_centre_names])
        factors, n_clipped = _positive_semidefinite_factors(observational_cov)
        observed_q = centre_q + (
            np.einsum("nij,nj->ni", factors, rng.normal(size=(len(out), 3)))
            if simulate
            else 0.0
        )
        bounds = ((cfg.get("inference", {}) or {}).get("coordinate_marginalization", {}) or {}).get(
            "distance_bounds_kpc", [1.0e-4, 500.0]
        )
        dmin, dmax = map(float, bounds)
        if not (0.0 < dmin < dmax):
            raise ValueError("coordinate_marginalization.distance_bounds_kpc must be positive and increasing.")
        raw_lnD = observed_q[:, 0].copy()
        observed_q[:, 0] = np.clip(observed_q[:, 0], np.log(dmin), np.log(dmax))
        distance_clipped = raw_lnD != observed_q[:, 0]
        observed_q[:, 1], observed_q[:, 2] = _canonicalize_ecliptic_angles(
            observed_q[:, 1], observed_q[:, 2]
        )
        Dobs = np.exp(observed_q[:, 0])
        thetaobs, phieclobs = observed_q[:, 1], observed_q[:, 2]
        Robs, phiobs, Zobs, Xobs, Yobs = heliocentric_ecliptic_to_galactocentric(
            Dobs, thetaobs, phieclobs, sun_position_from_config(cfg)
        )
        observed = np.column_stack((Robs, phiobs, Zobs))
        observed_cartesian = np.column_stack((Xobs, Yobs, Zobs))
        radial_clipped = np.zeros(len(out), dtype=bool)
        method = (
            f"gaussian_{detector_set}_lnD_theta_phi_full_covariance_nonlinear_to_R_phi_Z"
            if simulate
            else f"deterministic_{detector_set}_lnD_theta_phi_nonlinear_to_R_phi_Z"
        )
    else:
        cartesian_cov = _canonical_cartesian_covariances(out)
        distance_clipped = np.zeros(len(out), dtype=bool)
        if cartesian_cov is not None:
            centre_cartesian = np.column_stack(
                [out[name].to_numpy(dtype=float) for name in cartesian_centre_names]
            )
            factors, n_clipped = _positive_semidefinite_factors(cartesian_cov)
            observed_cartesian = centre_cartesian + (
                np.einsum("nij,nj->ni", factors, rng.normal(size=(len(out), 3)))
                if simulate
                else 0.0
            )
            Robs, phiobs, Zobs = cart_to_cyl(
                observed_cartesian[:, 0], observed_cartesian[:, 1], observed_cartesian[:, 2]
            )
            observed = np.column_stack((Robs, phiobs, Zobs))
            radial_clipped = np.zeros(len(out), dtype=bool)
            method = "legacy_gaussian_X_Y_Z_to_R_phi_Z" if simulate else "legacy_deterministic_X_Y_Z"
        else:
            centre = np.column_stack(
                [out[name].to_numpy(dtype=float) for name in cylindrical_centre_names]
            )
            factors, n_clipped = _positive_semidefinite_factors(_canonical_position_covariances(out))
            observed = centre + (
                np.einsum("nij,nj->ni", factors, rng.normal(size=(len(out), 3)))
                if simulate
                else 0.0
            )
            negative = observed[:, 0] <= 0.0
            radial_clipped = negative.copy()
            observed[negative, 0] = np.finfo(float).eps
            observed[:, 1] = np.mod(observed[:, 1], 2.0 * np.pi)
            observed_cartesian = np.column_stack(cyl_to_cart(observed[:, 0], observed[:, 1], observed[:, 2]))
            method = "legacy_gaussian_R_phi_Z_fallback" if simulate else "legacy_deterministic_R_phi_Z"
    out["R_observed_kpc"] = observed[:, 0]
    out["phi_observed_rad"] = observed[:, 1]
    out["Z_observed_kpc"] = observed[:, 2]
    out["measurement_realisation"] = method
    out["measurement_detector_set"] = str(detector_set)
    out["measurement_seed"] = int(seed)
    out["measurement_covariance_negative_modes_clipped"] = n_clipped
    out["measurement_radial_draw_clipped"] = radial_clipped
    out["measurement_log_distance_draw_clipped"] = distance_clipped

    Xobs, Yobs, Zobs = observed_cartesian.T
    Dobs, lobs, bobs = galactocentric_to_heliocentric(Xobs, Yobs, Zobs, sun_position_from_config(cfg))
    thetaobs, phieclobs = galactic_to_ecliptic(lobs, bobs)
    out["X_observed_kpc"] = Xobs
    out["Y_observed_kpc"] = Yobs
    out["distance_observed_kpc"] = Dobs
    out["ln_distance_observed"] = np.log(np.maximum(Dobs, np.finfo(float).tiny))
    out["theta_observed_rad"] = thetaobs
    out["phi_ecl_observed_rad"] = phieclobs
    out["l_observed_deg"] = np.degrees(lobs) % 360.0
    out["b_observed_deg"] = np.degrees(bobs)
    return out


def _attach_observed_positions(df, cfg):
    inference = cfg.get("inference", {}) or {}
    return draw_observed_positions(
        df,
        cfg,
        simulate=bool(inference.get("simulate_measurement_noise", True)),
        center="truth",
    )


def compute_fisher(df, cfg, outfile=None):
    covariance_contract = require_measurement_likelihood_fisher_config(cfg)
    detector_sets = cfg.get("fisher", {}).get("detectors_to_compute", ["LISA", "Network"])
    parameters = list(cfg.get("fisher", {}).get("parameters", PARAMS))
    if "fdot" not in parameters:
        raise ValueError(
            "Publication Fisher calculations require fdot in fisher.parameters. "
            "Use the supplied gw_warp_nnods configuration or add it explicitly."
        )
    if isinstance(detector_sets, str):
        detector_sets = [detector_sets]
    det = df[df["detected_network"]].copy() if "detected_network" in df else df.copy()
    rows = det.to_dict("records")
    par = cfg.get("parallel", {})
    allres = []

    for ds in detector_sets:
        if par.get("enabled", False):
            ctx = mp.get_context(par.get("start_method", "fork"))
            workers = int(par.get("workers", 4))
            chunksize = int(par.get("chunksize", 16))
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                iterator = ex.map(numerical_fisher_one, rows, repeat(cfg), repeat(ds), chunksize=chunksize)
                res = list(tqdm(iterator, total=len(rows), desc=f"Numerical Fisher {ds}"))
        else:
            res = [numerical_fisher_one(r, cfg, ds) for r in tqdm(rows, desc=f"Numerical Fisher {ds}")]
        allres.append(pd.DataFrame(res))

    out = pd.concat([det.reset_index(drop=True), *allres], axis=1)
    out = _make_unique_columns(out)

    # Adopt Network errors and the complete R--phi--Z covariance for downstream
    # inference. Detector-set-specific columns remain available for comparisons.
    for c in ["R", "phigal", "Z", "X", "Y", "pos3d"]:
        if f"sigma_{c}_Network" in out:
            out[f"sigma_{c}_kpc" if c != "phigal" else "sigma_phigal_rad"] = out[f"sigma_{c}_Network"]
    if "sigma_phigal_rad" in out:
        out["sigma_phigal_deg"] = np.degrees(out["sigma_phigal_rad"])

    out = _attach_network_canonical_covariances(out)

    covariance_available = all(name in out for name in GALACTOCENTRIC_COVARIANCE_COLUMNS)
    if covariance_available:
        covariance_values = out[list(GALACTOCENTRIC_COVARIANCE_COLUMNS)].to_numpy(dtype=float)
        galactocentric_valid = np.all(np.isfinite(covariance_values), axis=1)
        galactocentric_valid &= covariance_values[:, 0] >= 0.0
        galactocentric_valid &= covariance_values[:, 3] >= 0.0
        galactocentric_valid &= covariance_values[:, 5] >= 0.0
        covariance_matrices = _canonical_position_covariances(out)
        covariance_spectrum = np.linalg.eigvalsh(covariance_matrices)
        minimum_eigenvalue = covariance_spectrum[:, 0]
        covariance_scale = np.maximum(
            np.max(np.abs(covariance_spectrum), axis=1),
            1.0,
        )
        galactocentric_valid &= minimum_eigenvalue >= -1.0e-10 * covariance_scale
    else:
        galactocentric_valid = np.zeros(len(out), dtype=bool)
        minimum_eigenvalue = np.full(len(out), np.nan)
    cartesian_available = all(name in out for name in CARTESIAN_COVARIANCE_COLUMNS)
    if cartesian_available:
        cartesian_values = out[list(CARTESIAN_COVARIANCE_COLUMNS)].to_numpy(dtype=float)
        cartesian_matrices = _canonical_cartesian_covariances(out)
        cartesian_spectrum = np.linalg.eigvalsh(cartesian_matrices)
        cartesian_minimum_eigenvalue = cartesian_spectrum[:, 0]
        cartesian_scale = np.maximum(np.max(np.abs(cartesian_spectrum), axis=1), 1.0)
        cartesian_valid = np.all(np.isfinite(cartesian_values), axis=1)
        cartesian_valid &= cartesian_values[:, 0] >= 0.0
        cartesian_valid &= cartesian_values[:, 3] >= 0.0
        cartesian_valid &= cartesian_values[:, 5] >= 0.0
        cartesian_valid &= cartesian_minimum_eigenvalue >= -1.0e-10 * cartesian_scale
    else:
        cartesian_valid = np.zeros(len(out), dtype=bool)
        cartesian_minimum_eigenvalue = np.full(len(out), np.nan)
    observational_available = all(name in out for name in OBSERVATIONAL_COVARIANCE_COLUMNS)
    observational_covariance = _canonical_observational_covariances(out) if observational_available else None
    if observational_covariance is None:
        observational_valid = np.zeros(len(out), dtype=bool)
        observational_minimum_eigenvalue = np.full(len(out), np.nan)
    else:
        observational_values = out[list(OBSERVATIONAL_COVARIANCE_COLUMNS)].to_numpy(dtype=float)
        observational_spectrum = np.linalg.eigvalsh(observational_covariance)
        observational_minimum_eigenvalue = observational_spectrum[:, 0]
        observational_scale = np.maximum(np.max(np.abs(observational_spectrum), axis=1), 1.0)
        observational_valid = np.all(np.isfinite(observational_values), axis=1)
        observational_valid &= observational_values[:, 0] >= 0.0
        observational_valid &= observational_values[:, 3] >= 0.0
        observational_valid &= observational_values[:, 5] >= 0.0
        observational_valid &= observational_minimum_eigenvalue >= -1.0e-10 * observational_scale
    covariance_valid = galactocentric_valid & cartesian_valid & observational_valid
    out["galactocentric_covariance_valid"] = galactocentric_valid
    out["cartesian_covariance_valid"] = cartesian_valid
    out["observational_covariance_valid"] = observational_valid
    out["position_covariance_valid"] = covariance_valid
    out["position_covariance_min_eigenvalue"] = minimum_eigenvalue
    out["cartesian_covariance_min_eigenvalue"] = cartesian_minimum_eigenvalue
    out["observational_covariance_min_eigenvalue"] = observational_minimum_eigenvalue
    if bool(cfg.get("fisher", {}).get("strict_position_covariance", True)) and not np.all(covariance_valid):
        raise RuntimeError(
            f"Network Fisher failed to produce finite lnD-theta-phi and Galactocentric covariances for "
            f"{int(np.sum(~covariance_valid))}/{len(out)} detected sources. Invalid components: "
            f"Galactocentric={int(np.sum(~galactocentric_valid))}, "
            f"Cartesian={int(np.sum(~cartesian_valid))}, "
            f"observational={int(np.sum(~observational_valid))}."
        )

    sun = sun_position_from_config(cfg)
    out["fisher_schema_version"] = __FISHER_PATCH_VERSION__
    out["fisher_config_fingerprint"] = fisher_config_fingerprint(cfg)
    out["fisher_detector_sets"] = ",".join(map(str, detector_sets))
    out["fisher_parameters"] = ",".join(map(str, parameters))
    out["sun_X_kpc"] = float(sun[0])
    out["sun_Y_kpc"] = float(sun[1])
    out["sun_Z_kpc"] = float(sun[2])

    if "distance_inference_valid_Network" in out and bool(
        cfg.get("fisher", {}).get("strict_distance_inference", True)
    ) and not bool(np.all(out["distance_inference_valid_Network"].to_numpy(dtype=bool))):
        raise RuntimeError(
            "At least one detected source has non-positive/invalid f, fdot or amplitude; "
            "the chirp-mass distance forecast is therefore undefined."
        )

    out = _make_unique_columns(out)
    out = _attach_observed_positions(out, cfg)

    if outfile:
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(outfile, index=False)
        if bool(cfg.get("fisher", {}).get("write_csv", True)):
            out.to_csv(Path(outfile).with_suffix(".csv"), index=False)
        diagnostics = {
            "schema_version": __FISHER_PATCH_VERSION__,
            "covariance_semantics": covariance_contract["covariance_semantics"],
            "information_source": covariance_contract["information_source"],
            "physical_prior_precision_scale": covariance_contract[
                "prior_precision_scale"
            ],
            "parameterization": "lnA, cosi, psi, theta, phi, f0*T, fdot*T^2, phi0",
            "detector_sets": list(map(str, detector_sets)),
            "n_sources": int(len(out)),
            "distance_relation": "circular-GR f/fdot chirp mass plus A/f/Mc luminosity distance",
            "reference_equations": "arXiv:2305.05202 equations (30) and (31), e=0; eccentricity term omitted",
        }
        for ds in detector_sets:
            ds = str(ds)
            diagnostics[ds] = {
                "max_regularized_GammaC_identity_error": float(
                    np.nanmax(out[f"fisher_gamma_c_identity_error_regularized_{ds}"])
                ),
                "step_convergence_pass_fraction": float(
                    np.mean(out[f"fisher_step_convergence_pass_{ds}"].to_numpy(dtype=bool))
                ),
                "median_truncated_modes": float(np.nanmedian(out[f"fisher_n_clipped_{ds}"])),
                "max_truncated_modes": int(np.nanmax(out[f"fisher_n_clipped_{ds}"])),
                "median_scaled_condition": float(np.nanmedian(out[f"fisher_condition_{ds}"])),
                "chirp_mass_informative_fraction": float(
                    np.mean(out[f"chirp_mass_measurement_informative_{ds}"].to_numpy(dtype=bool))
                ),
                "distance_informative_fraction": float(
                    np.mean(out[f"distance_measurement_informative_{ds}"].to_numpy(dtype=bool))
                ),
                "formal_fisher_distance_uncertainty_fraction": float(
                    np.mean(out[f"formal_fisher_distance_uncertainty_{ds}"].to_numpy(dtype=bool))
                ),
            }
        Path(outfile).with_name(Path(outfile).stem + "_fisher_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2), encoding="utf-8"
        )

    return out
