from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Iterable
from typing import Any

import numpy as np

__TDI_GWSPACE_PATCH_VERSION__ = "gwspace-analytic-carrier-phase-average-v2"

YEAR_S = 31557600.0
PC_M = 3.0856775814913673e16
CARRIER_PHASE_AVERAGE_METHOD = "analytic_quadrature"
CARRIER_PHASE_QUADRATURE_OFFSET = 0.5 * np.pi


class GWSpaceUnavailable(RuntimeError):
    """Raised when the installed GWSpace package cannot provide final-mode TDI/PSD."""


def require_analytic_carrier_phase_average(cfg) -> str:
    """Require the publication-mode analytic average over the fast GW carrier.

    A millihertz Galactic-binary carrier completes hundreds of thousands of
    cycles during the observation.  The sparse multi-year response grid is
    intended to resolve the detector motion, not that carrier.  Because the
    response is linear in the two waveform quadratures, the carrier average is
    evaluated exactly from phase offsets 0 and pi/2.
    """
    observing = cfg.get("observing", {}) or {}
    method = str(
        observing.get("carrier_phase_average", CARRIER_PHASE_AVERAGE_METHOD)
    ).lower().replace("-", "_")
    if method != CARRIER_PHASE_AVERAGE_METHOD:
        raise ValueError(
            "Publication SNR/Fisher calculations require "
            f"observing.carrier_phase_average: {CARRIER_PHASE_AVERAGE_METHOD}."
        )
    return method


def carrier_phase_shifted_row(
    row: dict[str, Any],
    offset: float = CARRIER_PHASE_QUADRATURE_OFFSET,
) -> dict[str, Any]:
    """Return a row with its GCB carrier phase shifted by ``offset``."""
    shifted = dict(row)
    aliases = ("phi0_rad", "phi0", "phase0", "phase", "varphi0", "phi_0")
    phase = None
    for name in aliases:
        if name in shifted:
            try:
                candidate = float(shifted[name])
            except Exception:
                continue
            if np.isfinite(candidate):
                phase = candidate
                break
    if phase is None:
        phase = 0.0
    value = float(phase + offset)
    found = False
    for name in aliases:
        if name in shifted:
            shifted[name] = value
            found = True
    if not found:
        shifted["phi0_rad"] = value
    shifted["phi0"] = value
    return shifted


def quadrature_mean_product(x0, x90, y0, y90) -> float:
    """Carrier-phase average of a product of two linear responses."""
    x0 = np.asarray(x0, dtype=float)
    x90 = np.asarray(x90, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    y90 = np.asarray(y90, dtype=float)
    if not (x0.shape == x90.shape == y0.shape == y90.shape):
        raise ValueError("Carrier quadrature arrays must have identical shapes.")
    if x0.ndim != 1 or len(x0) == 0:
        raise ValueError("Carrier quadrature arrays must be non-empty and one-dimensional.")
    return 0.5 * float(np.mean(x0 * y0 + x90 * y90, dtype=np.float64))


# -----------------------------------------------------------------------------
# Small, public helpers used by snr.py, fisher.py and foreground.py
# -----------------------------------------------------------------------------


def normalise_tdi_channels(channels: str | Iterable[str] | None = "AET") -> tuple[str, ...]:
    """Normalise channel requests to a tuple, e.g. ``('A','E','T')`` or ``('X','Y','Z')``."""
    if channels is None:
        return ("A", "E", "T")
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


def detector_aliases(detector: str) -> tuple[str, ...]:
    """Return likely GWSpace detector keys in a safe trial order."""
    d = str(detector).strip()
    low = d.lower()
    if low in {"tq", "tianqin", "tian-qin"}:
        return ("TianQin", "TQ")
    if low == "lisa":
        return ("LISA",)
    if low == "taiji":
        return ("Taiji",)
    return (d,)


def _scalar_or_array(x: np.ndarray):
    arr = np.asarray(x)
    return float(arr.reshape(-1)[0]) if arr.shape == () or arr.size == 1 else arr


def _positive_frequency(f_hz):
    f = np.asarray(f_hz, dtype=float)
    return np.maximum(f, 1.0e-12)


def psd_dict_from_gwspace(
    f_hz,
    detector: str,
    channels: str | Iterable[str] = "AET",
    unit: str = "relative_frequency",
    TDIgen: int = 1,
    wd_foreground: float = 0.0,
) -> dict[str, Any]:
    """Return GWSpace PSDs for requested TDI channels.

    GWSpace exposes the official noise model through ``gwspace.Noise``:
    ``detector_noises[det]().noise_AET(...)`` returns ``S_AE, S_T`` and
    ``noise_XYZ(...)`` returns ``S_X, S_XY``.  For the current pipeline we use
    the diagonal PSD for each channel; CSDs are intentionally not folded into
    the scalar inner products.
    """
    try:
        noise_mod = importlib.import_module("gwspace.Noise")
    except Exception as exc:  # pragma: no cover - depends on external package
        raise GWSpaceUnavailable(
            "Cannot import gwspace.Noise. Install the official GWSpace package in this conda environment."
        ) from exc

    det_cls = None
    last_error: Exception | None = None
    for det_key in detector_aliases(detector):
        try:
            det_cls = noise_mod.detector_noises[det_key]
            break
        except Exception as exc:
            last_error = exc
    if det_cls is None:
        raise GWSpaceUnavailable(f"GWSpace noise model does not know detector {detector!r}.") from last_error

    noise = det_cls()
    f = _positive_frequency(f_hz)
    names = normalise_tdi_channels(channels)
    need_aet = any(c in {"A", "E", "T"} for c in names)
    need_xyz = any(c in {"X", "Y", "Z"} for c in names)

    out: dict[str, Any] = {}
    if need_aet:
        s_ae, s_t = noise.noise_AET(f, unit=unit, TDIgen=int(TDIgen), wd_foreground=float(wd_foreground))
        out.update({"A": s_ae, "E": s_ae, "T": s_t})
    if need_xyz:
        s_x, _s_xy = noise.noise_XYZ(f, unit=unit, TDIgen=int(TDIgen), wd_foreground=float(wd_foreground))
        out.update({"X": s_x, "Y": s_x, "Z": s_x})

    return {k: _scalar_or_array(np.asarray(v, dtype=float)) for k, v in out.items() if k in names}


def psd_from_gwspace_or_config(
    f_hz,
    detector: str,
    channels: str | Iterable[str] = "AET",
    unit: str = "relative_frequency",
    TDIgen: int = 1,
    wd_foreground: float = 0.0,
):
    """Backward-compatible scalar PSD: mean of requested channel PSDs."""
    psds = psd_dict_from_gwspace(
        f_hz,
        detector,
        channels=channels,
        unit=unit,
        TDIgen=TDIgen,
        wd_foreground=wd_foreground,
    )
    if not psds:
        raise GWSpaceUnavailable(f"No PSD returned for detector={detector!r}, channels={channels!r}.")
    vals = [np.asarray(v, dtype=float) for v in psds.values()]
    return _scalar_or_array(np.mean(vals, axis=0))


# -----------------------------------------------------------------------------
# GWSpace waveform/response adapter
# -----------------------------------------------------------------------------


class _AmplitudeScaledWaveform:
    """Delegate to a GWSpace waveform while enforcing a catalogue amplitude."""

    def __init__(self, base: Any, amplitude_override: float):
        self._base = base
        base_amp = float(getattr(base, "amplitude", np.nan))
        if np.isfinite(base_amp) and base_amp > 0.0 and np.isfinite(amplitude_override) and amplitude_override > 0.0:
            self._scale = float(amplitude_override) / base_amp
        else:
            self._scale = 1.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def polarization(self):
        return self._base.polarization()

    @property
    def vec_k(self):
        return self._base.vec_k

    def get_hphc(self, t):
        hp, hc = self._base.get_hphc(t)
        return self._scale * hp, self._scale * hc


class GWSpaceTDIBackend:
    """Formal GWSpace TDI adapter for Galactic compact binaries.

    This adapter uses the public GWSpace API:
    ``gwspace.Waveform.GCBWaveform`` plus ``gwspace.response.get_AET_td`` /
    ``get_XYZ_td``.  No analytic fallback is used by default, so a failure here
    means the installed GWSpace version or the source-column mapping should be
    fixed before claiming final publication numbers.
    """

    _times_cache: dict[tuple[int, float, str], np.ndarray] = {}

    def __init__(
        self,
        n_time_samples: int = 1024,
        t_obs_years: float = 4.0,
        channels: str | Iterable[str] = "AET",
        TDIgen: int = 1,
        use_gwspace: bool = True,
        time_grid: str = "left",
    ):
        self.n_time_samples = int(n_time_samples)
        self.t_obs_years = float(t_obs_years)
        self.channel_names = normalise_tdi_channels(channels)
        self.TDIgen = int(TDIgen)
        self.use_gwspace = bool(use_gwspace)
        self.time_grid = str(time_grid).lower()
        if self.time_grid not in {"midpoint", "left"}:
            raise ValueError("time_grid must be 'midpoint' or 'left'.")

        key = (self.n_time_samples, self.t_obs_years, self.time_grid)
        if key not in self._times_cache:
            step = self.t_obs_years * YEAR_S / self.n_time_samples
            offset = 0.5 * step if self.time_grid == "midpoint" else 0.0
            self._times_cache[key] = offset + step * np.arange(self.n_time_samples, dtype=float)
        self.times = self._times_cache[key]

        if self.use_gwspace:
            self._import_gwspace(required=True)

    @staticmethod
    def _import_gwspace(required: bool = True):
        for name in ("gwspace", "GWSpace"):
            spec = importlib.util.find_spec(name)
            if spec is not None:
                return importlib.import_module(name)
        if required:
            raise GWSpaceUnavailable(
                "GWSpace is required for final publication-mode TDI. Install it in the active conda environment."
            )
        return None

    def channels(self, row: dict[str, Any], detector: str = "LISA") -> dict[str, np.ndarray]:
        return self._channels_one_detector(row, detector)

    def _channels_one_detector(self, row: dict[str, Any], detector: str = "LISA") -> dict[str, np.ndarray]:
        if not self.use_gwspace:
            raise GWSpaceUnavailable(
                "use_gwspace=False is not allowed for final publication-mode runs. "
                "Set observing.use_gwspace: true or omit it."
            )

        try:
            wf_mod = importlib.import_module("gwspace.Waveform")
            response = importlib.import_module("gwspace.response")
        except Exception as exc:  # pragma: no cover - depends on external package
            raise GWSpaceUnavailable("Cannot import gwspace.Waveform or gwspace.response.") from exc

        kwargs, amplitude_override = _row_to_gcb_kwargs(row, self.t_obs_years * YEAR_S)
        try:
            wf = wf_mod.GCBWaveform(**kwargs)
        except Exception as exc:
            raise GWSpaceUnavailable(
                "Failed to construct gwspace.Waveform.GCBWaveform. Check catalogue column names and units."
            ) from exc

        if amplitude_override is not None:
            wf = _AmplitudeScaledWaveform(wf, amplitude_override)

        all_channels: dict[str, np.ndarray] = {}
        last_error: Exception | None = None
        for det_key in detector_aliases(detector):
            try:
                if any(c in {"A", "E", "T"} for c in self.channel_names):
                    A, E, T = response.get_AET_td(wf, self.times, det=det_key, TDIgen=self.TDIgen)
                    all_channels.update({"A": np.asarray(A, dtype=float), "E": np.asarray(E, dtype=float), "T": np.asarray(T, dtype=float)})
                if any(c in {"X", "Y", "Z"} for c in self.channel_names):
                    X, Y, Z = response.get_XYZ_td(wf, self.times, det=det_key, TDIgen=self.TDIgen)
                    all_channels.update({"X": np.asarray(X, dtype=float), "Y": np.asarray(Y, dtype=float), "Z": np.asarray(Z, dtype=float)})
                break
            except Exception as exc:
                last_error = exc
                all_channels.clear()
        if not all_channels:
            raise GWSpaceUnavailable(
                f"GWSpace TDI response failed for detector={detector!r}. Tried aliases {detector_aliases(detector)!r}."
            ) from last_error

        out = {name: np.nan_to_num(all_channels[name], nan=0.0, posinf=0.0, neginf=0.0) for name in self.channel_names}
        return out


def _row_to_gcb_kwargs(row: dict[str, Any], T_obs_seconds: float) -> tuple[dict[str, Any], float | None]:
    f0 = _first_float(row, ("f_gw", "fgw", "f", "frequency", "freq"), required=True)
    fdot = _optional_float(row, ("f_gw_dot", "fdot", "f_dot", "dfdt", "dot_f"))
    fddot = _optional_float(row, ("f_gw_ddot", "fddot", "f_ddot", "ddot_f"))

    m1 = _optional_float(row, ("mass_1", "m1", "m_1", "mass1", "primary_mass"))
    m2 = _optional_float(row, ("mass_2", "m2", "m_2", "mass2", "secondary_mass"))
    if m1 is None or m2 is None or m1 <= 0.0 or m2 <= 0.0:
        mc = _optional_float(row, ("chirp_mass_msun", "chirp_mass", "mchirp", "m_chirp", "Mc", "mc"))
        if mc is not None and mc > 0.0:
            # Equal-mass surrogate when only chirp mass is available.
            m1 = m2 = float(mc) * 2.0 ** (1.0 / 5.0)
        else:
            m1, m2 = 0.6, 0.3

    dl_mpc = _distance_mpc(row)
    if dl_mpc is None or dl_mpc <= 0.0:
        dl_mpc = 1.0e-3  # 1 kpc surrogate; amplitude may be scaled below if h0 exists.

    lam, beta = _ecliptic_lambda_beta(row)
    iota = _first_float(row, ("iota_rad", "iota", "inclination", "inc"), default=0.0)
    psi = _first_float(row, ("psi_rad", "psi", "polarization", "polarisation"), default=0.0)
    phi0 = _first_float(row, ("phi0_rad", "phi0", "phase0", "phase", "varphi0", "phi_0"), default=0.0)
    var_phi = _first_float(row, ("var_phi", "varphi", "observer_phase"), default=0.0)

    amp = _optional_float(row, ("gw_amplitude", "h0", "h_0", "amp", "amplitude", "Amplitude", "strain", "A"))
    amplitude_override = float(amp) if amp is not None and amp > 0.0 else None

    kwargs: dict[str, Any] = {
        "mass1": float(m1),
        "mass2": float(m2),
        "T_obs": float(T_obs_seconds),
        "phi0": float(phi0),
        "f0": float(f0),
        "fdot": None if fdot is None else float(fdot),
        "fddot": None if fddot is None else float(fddot),
        "DL": float(dl_mpc),
        "Lambda": float(lam),
        "Beta": float(beta),
        "iota": float(iota),
        "var_phi": float(var_phi),
        "psi": float(psi),
    }
    return kwargs, amplitude_override


def _lower_row(row: dict[str, Any]) -> dict[str, Any]:
    return {str(k).lower(): v for k, v in row.items()}


def _optional_float(row: dict[str, Any], names: Iterable[str]) -> float | None:
    lower = None
    for name in names:
        if name in row:
            try:
                val = float(row[name])
            except Exception:
                continue
            if np.isfinite(val):
                return val
    lower = _lower_row(row)
    for name in names:
        key = str(name).lower()
        if key in lower:
            try:
                val = float(lower[key])
            except Exception:
                continue
            if np.isfinite(val):
                return val
    return None


def _first_float(row: dict[str, Any], names: Iterable[str], default: float | None = None, required: bool = False) -> float:
    val = _optional_float(row, names)
    if val is not None:
        return float(val)
    if required:
        raise KeyError(f"Missing required source column. Tried aliases: {tuple(names)!r}")
    return float(default if default is not None else math.nan)


def _distance_mpc(row: dict[str, Any]) -> float | None:
    d = _optional_float(row, ("distance_mpc", "dist_mpc", "d_mpc", "DL_Mpc", "luminosity_distance_mpc"))
    if d is not None and d > 0.0:
        return d
    d = _optional_float(row, ("distance_kpc", "dist_kpc", "d_kpc", "D_kpc", "r_kpc"))
    if d is not None and d > 0.0:
        return d / 1000.0
    d = _optional_float(row, ("distance_pc", "dist_pc", "d_pc", "D_pc"))
    if d is not None and d > 0.0:
        return d / 1.0e6
    d = _optional_float(row, ("distance", "dist", "D", "d", "r"))
    if d is None or d <= 0.0:
        return None
    # Heuristic for Galactic catalogues: small distances are usually kpc; large are pc.
    if d < 1.0e4:
        return d / 1000.0
    if d < 1.0e9:
        return d / 1.0e6
    return d / (1.0e6 * PC_M)


def _ecliptic_lambda_beta(row: dict[str, Any]) -> tuple[float, float]:
    lam = _optional_float(row, ("lambda_ecl", "lambda", "Lambda", "phiS_rad", "phi", "lon", "longitude"))
    if lam is None:
        lam = 0.0

    beta = _optional_float(row, ("beta_ecl", "beta", "Beta", "lat", "latitude", "ecl_lat"))
    if beta is not None:
        return float(lam) % (2.0 * np.pi), float(beta)

    theta = _optional_float(row, ("thetaS_rad", "theta", "colatitude", "ecl_colat"))
    if theta is None:
        theta = np.pi / 2.0
    return float(lam) % (2.0 * np.pi), float(np.pi / 2.0 - theta)
