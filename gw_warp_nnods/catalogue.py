from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .coordinates import (
    cart_to_cyl,
    cyl_to_cart,
    galactocentric_to_heliocentric,
    galactic_to_ecliptic,
    sun_position_from_config,
)
from .utils import KPC_IN_SECONDS, TSUN
from .warp_models import FLARE_REGISTRY, WARP_REGISTRY

# Version the controlled transform and exact original-Z native path together;
# v6 removes the former r_3D <= 300 kpc loader cut.  Stale intrinsic caches
# must not silently retain that obsolete spherical selection.
__CATALOGUE_PATCH_VERSION__ = "segmented-f3-collection-v6-no-r3d-cut"
EMBEDDING_SCHEMA_VERSION = "randomized-R-age-quantile-static-M3-v2"

SEGMENTED_COLLECTION_VERSION = "LISA-f3-fiducial-segment-union-v1"


SOURCE_ID_COLUMN = "source_id"


def available_catalogue_sources(cfg):
    """Return configured catalogue aliases in their stable YAML order."""
    return list(((cfg.get("catalogue", {}) or {}).get("sources", {}) or {}).keys())


def resolve_catalogue_source(cfg, source_name=None):
    """Resolve one named catalogue without mutating the loaded configuration.

    Source entries are shallow overrides of ``catalogue``.  This keeps common
    disk cuts, orientation policy and spatial settings in one place while
    allowing the command line to switch the raw file, format and output root.
    """
    out = copy.deepcopy(cfg)
    catalogue = out.get("catalogue", {}) or {}
    sources = catalogue.get("sources", {}) or {}
    selected = (
        source_name
        or os.environ.get("GW_WARP_CATALOGUE_SOURCE")
        or catalogue.get("active_source")
    )
    if selected is None:
        return out
    if not sources and str(catalogue.get("source_name", "")) == str(selected):
        return out
    if selected not in sources:
        choices = ", ".join(map(str, sources)) or "<none configured>"
        raise KeyError(f"Unknown catalogue source {selected!r}; available sources: {choices}.")

    override = copy.deepcopy(sources[selected]) or {}
    source_output = override.pop("output_dir", None)
    config_overrides = override.pop("config_overrides", {}) or {}
    merged = {
        key: copy.deepcopy(value)
        for key, value in catalogue.items()
        if key not in {"sources", "active_source"}
    }
    merged.update(override)
    merged["source_name"] = str(selected)
    out["catalogue"] = merged
    if source_output is not None:
        out["output_dir"] = str(source_output)

    def merge_nested(target, updates):
        for key, value in updates.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge_nested(target[key], value)
            else:
                target[key] = copy.deepcopy(value)

    merge_nested(out, config_overrides)
    return out


def embedding_config_fingerprint(cfg, warp_model_name=None, flare_model_name=None):
    sm = cfg.get("spatial_model", {}) or {}
    payload = {
        "schema": EMBEDDING_SCHEMA_VERSION,
        "random_seed": int(cfg.get("random_seed", 1234)),
        "spatial_mode": (cfg.get("catalogue", {}) or {}).get("spatial_mode", "vertical_transform"),
        "sun_position_kpc": list(map(float, sm.get("sun_position_kpc", [-8.178, 0.0, 0.025]))),
        "warp_model": warp_model_name or sm.get("fiducial_warp", "uppal2024_old_rc"),
        "flare_model": flare_model_name or sm.get("fiducial_flare", "uppal2024_polynomial"),
        "vertical_transform": sm.get("vertical_transform", {}),
        "warp_domain": sm.get("warp_domain", {}),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def embedding_cache_is_current(df, cfg, warp_model_name=None, flare_model_name=None):
    if not catalogue_cache_is_current(df, cfg):
        return False
    required = {"embedding_schema_version", "embedding_config_fingerprint"}
    if not required.issubset(df.columns) or len(df) == 0:
        return False
    schemas = set(df["embedding_schema_version"].dropna().astype(str).unique())
    fingerprints = set(df["embedding_config_fingerprint"].dropna().astype(str).unique())
    return schemas == {EMBEDDING_SCHEMA_VERSION} and fingerprints == {
        embedding_config_fingerprint(cfg, warp_model_name, flare_model_name)
    }


def ensure_source_id(df):
    """Return a copy with a unique, persistent integer ``source_id`` column."""
    out = df.copy()
    if SOURCE_ID_COLUMN not in out.columns:
        out.insert(0, SOURCE_ID_COLUMN, np.arange(len(out), dtype=np.int64))
    if out[SOURCE_ID_COLUMN].isna().any():
        raise ValueError("source_id contains missing values.")
    if not out[SOURCE_ID_COLUMN].is_unique:
        raise ValueError("source_id must be unique within each catalogue.")
    return out


def require_source_id(df, catalogue_name="catalogue"):
    """Fail rather than silently matching catalogues by mutable row index."""
    if SOURCE_ID_COLUMN not in df.columns:
        raise KeyError(
            f"{catalogue_name} has no source_id column. Re-run the embed and SNR "
            "stages with the updated pipeline before constructing foreground maps."
        )
    if df[SOURCE_ID_COLUMN].isna().any() or not df[SOURCE_ID_COLUMN].is_unique:
        raise ValueError(f"{catalogue_name}.source_id must be complete and unique.")
    return df


def select_central_disk_catalogue(df, cfg):
    """Select the configured cylindrical parent domain before embedding.

    The controlled catalogue uses R <= 20 kpc and |Z| <= 10 kpc before its
    target warp/flare is imposed.  Native ``preserve_input`` catalogues use the
    same radial parent window but may set the vertical limit to ``None`` so the
    original high-|Z| tail is not silently changed.  A separate spherical
    r_3D cut is deliberately absent: it was redundant for the controlled
    cylinder and acted as an implicit native vertical-tail truncation.

    This loader-level parent window is distinct from the smaller half-open
    latent radial domain used by the formal hierarchical likelihood.  Original
    ``source_id`` values are preserved across both layers.
    """
    require_source_id(df, "input catalogue")
    selection = cfg.get("catalogue", {}).get("disk_selection", {}) or {}
    if not bool(selection.get("enabled", True)):
        return df.copy()

    required = {"xGx", "yGx", "zGx"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(
            "Central-disk selection requires Galactocentric Cartesian columns "
            f"{sorted(required)}; missing {sorted(missing)}."
        )

    out = df.copy()
    scale = float(selection.get("coordinate_scale_to_kpc", 1.0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("catalogue.disk_selection.coordinate_scale_to_kpc must be positive.")

    x = out["xGx"].to_numpy(dtype=float) * scale
    y = out["yGx"].to_numpy(dtype=float) * scale
    z = out["zGx"].to_numpy(dtype=float) * scale
    R = np.hypot(x, y)
    # Retain r_3D only as provenance for boundary/contamination audits.  It is
    # not a catalogue-selection variable.
    r3d = np.sqrt(x * x + y * y + z * z)

    R_min = float(selection.get("R_min_kpc", 0.0))
    R_max = float(selection.get("R_max_kpc", 20.0))
    abs_Z_value = selection.get("abs_Z_max_kpc", 10.0)
    abs_Z_max = None if abs_Z_value is None else float(abs_Z_value)
    if not (0 <= R_min < R_max):
        raise ValueError("Require 0 <= R_min_kpc < R_max_kpc for the disk selection.")
    if abs_Z_max is not None and abs_Z_max <= 0:
        raise ValueError("abs_Z_max_kpc must be positive or null.")

    mask = (
        np.isfinite(R)
        & np.isfinite(z)
        & np.isfinite(r3d)
        & (R >= R_min)
        & (R <= R_max)
    )
    if abs_Z_max is not None:
        mask &= np.abs(z) <= abs_Z_max

    selected = out.loc[mask].copy()
    if selected.empty:
        raise ValueError(
            "Central Galactic-disk selection returned no sources. Check the "
            "coordinate units and catalogue.disk_selection limits."
        )

    selected["xGx"] = x[mask]
    selected["yGx"] = y[mask]
    selected["zGx"] = z[mask]
    selected["R_original_kpc"] = R[mask]
    selected["Z_original_kpc"] = z[mask]
    selected["r3d_original_kpc"] = r3d[mask]

    # Keep the original source_id values so that all downstream matched-
    # catalogue masks remain traceable to the same parent rows.
    selected = selected.reset_index(drop=True)

    fraction = len(selected) / max(len(out), 1)
    print(
        "[catalogue] central-disk selection: "
        f"kept {len(selected):,}/{len(out):,} sources ({fraction:.3%}); "
        f"R=[{np.nanmin(selected['R_original_kpc']):.3f}, "
        f"{np.nanmax(selected['R_original_kpc']):.3f}] kpc, "
        f"|Z|_max={np.nanmax(np.abs(selected['Z_original_kpc'])):.3f} kpc"
    )
    return selected


# -----------------------------------------------------------------------------
# Catalogue loaders
# -----------------------------------------------------------------------------


def _natural_path_key(path):
    """Sort numbered HDF segments as 0, 1, 2, ..., 10 rather than lexically."""
    return tuple(
        int(piece) if piece.isdigit() else piece.lower()
        for piece in re.split(r"(\d+)", Path(path).name)
    )


def _sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _segmented_collection_files(catalogue_cfg):
    directory = Path(catalogue_cfg["input_directory"]).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Segmented DWD catalogue directory does not exist: {directory}. "
            "Extract LISA_f3_fiducial.tar.gz into this directory."
        )

    patterns = catalogue_cfg.get("file_patterns", catalogue_cfg.get("file_pattern", "*.hdf"))
    if isinstance(patterns, str):
        patterns = [patterns]
    files = []
    for pattern in patterns:
        files.extend(directory.glob(str(pattern)))
    files = sorted({path.resolve() for path in files if path.is_file()}, key=_natural_path_key)
    if not files:
        raise FileNotFoundError(
            f"No HDF segments matching {patterns!r} were found in {directory}."
        )

    expected = catalogue_cfg.get("expected_segment_count")
    if expected is not None and len(files) != int(expected):
        raise ValueError(
            f"Expected {int(expected)} DWD HDF segments in {directory}, found {len(files)}. "
            "Refusing to analyse a partial collection."
        )
    return files


def _segmented_collection_fingerprint(files, catalogue_cfg):
    """Content fingerprint used to reject an intrinsic cache from older input."""
    digest = hashlib.sha256()
    digest.update(SEGMENTED_COLLECTION_VERSION.encode("utf-8"))
    digest.update(str(catalogue_cfg.get("hdf_key", "LISA_f3_FZ_fiducial")).encode("utf-8"))
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("ascii"))
        digest.update(_sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def catalogue_input_fingerprint(cfg):
    """Return a stable fingerprint of the configured raw catalogue input."""
    c = cfg["catalogue"]
    fmt = str(c.get("format", "cosmic_hdf5")).lower()
    if fmt in {"pandas_hdf_collection", "segmented_hdf_collection"}:
        files = _segmented_collection_files(c)
        return _segmented_collection_fingerprint(files, c)

    key = (
        "input_parquet"
        if fmt == "table_parquet"
        else (
            "input_csv"
            if fmt == "table_csv"
            else ("sangria_catalogue" if fmt == "ldc_sangria_csv" else "input_hdf5")
        )
    )
    path = Path(c[key]).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    digest.update(fmt.encode("utf-8"))
    digest.update(path.name.encode("utf-8"))
    digest.update(str(c.get("source_name", "")).encode("utf-8"))
    digest.update(str(c.get("hdf5_group", "")).encode("utf-8"))
    digest.update(
        json.dumps(c.get("column_map", {}) or {}, sort_keys=True).encode("utf-8")
    )
    digest.update(_sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def catalogue_cache_is_current(df, cfg):
    """Check that an intrinsic cache belongs to the configured raw input."""
    required = {"catalogue_source_fingerprint", "catalogue_loader_version"}
    if not required.issubset(df.columns) or len(df) == 0:
        return False
    # ``pd.unique`` avoids materializing a second all-string Series for very
    # large selection pools, where these provenance values repeat per row.
    fingerprints = {str(value) for value in pd.unique(df["catalogue_source_fingerprint"].dropna())}
    versions = {str(value) for value in pd.unique(df["catalogue_loader_version"].dropna())}
    return (
        fingerprints == {catalogue_input_fingerprint(cfg)}
        and versions == {__CATALOGUE_PATCH_VERSION__}
    )


def _gw_driven_fdot(f_gw_hz, chirp_mass_msun):
    """Circular quadrupole frequency derivative in Hz s^-1."""
    f = np.asarray(f_gw_hz, dtype=float)
    mc = np.asarray(chirp_mass_msun, dtype=float)
    return (96.0 / 5.0) * np.pi ** (8.0 / 3.0) * (mc * TSUN) ** (5.0 / 3.0) * f ** (11.0 / 3.0)


def _standardize_dwd_columns(df, cfg, seed):
    """Map collection columns and fill only physically required missing fields."""
    out = df.copy()
    rename = {
        "inc": "iota_rad",
        "pol": "psi_rad",
        "ref": "phi0_rad",
        "age": "age_Gyr",
        "fgw_present": "f_gw",
        "fdot": "f_gw_dot",
        "f_dot": "f_gw_dot",
        "dfdt": "f_gw_dot",
    }
    rename.update((cfg.get("catalogue", {}) or {}).get("column_map", {}) or {})
    out = out.rename(columns={old: new for old, new in rename.items() if old in out.columns and new not in out.columns})

    required = {"mass_1", "mass_2", "f_gw", "xGx", "yGx", "zGx"}
    missing = sorted(required.difference(out.columns))
    if missing:
        raise KeyError(f"Segmented DWD catalogue is missing required columns {missing}.")

    for name in required:
        out[name] = pd.to_numeric(out[name], errors="coerce")
    finite_required = np.column_stack([np.isfinite(out[name].to_numpy(dtype=float)) for name in required])
    if not np.all(finite_required):
        raise ValueError("Segmented DWD catalogue contains non-finite mass, frequency, or position values.")
    if np.any(out[["mass_1", "mass_2", "f_gw"]].to_numpy(dtype=float) <= 0.0):
        raise ValueError("DWD masses and present-day GW frequencies must be positive.")

    m1 = out["mass_1"].to_numpy(dtype=float)
    m2 = out["mass_2"].to_numpy(dtype=float)
    chirp_mass = (m1 * m2) ** (3.0 / 5.0) / (m1 + m2) ** (1.0 / 5.0)
    out["chirp_mass_msun"] = chirp_mass

    if "f_gw_dot" in out:
        fdot = pd.to_numeric(out["f_gw_dot"], errors="coerce").to_numpy(dtype=float)
        missing_fdot = ~np.isfinite(fdot)
    else:
        fdot = np.full(len(out), np.nan)
        missing_fdot = np.ones(len(out), dtype=bool)
    c = cfg.get("catalogue", {}) or {}
    fdot_mode = str(c.get("fdot_if_missing", "circular_gw_quadrupole")).lower()
    if np.any(missing_fdot) and fdot_mode not in {
        "circular_gw_quadrupole",
        "quadrupole_from_masses_and_f",
    }:
        raise ValueError(
            "The input catalogue has no finite fdot values. Set "
            "catalogue.fdot_if_missing: circular_gw_quadrupole or supply fdot."
        )
    if np.any(missing_fdot):
        fdot[missing_fdot] = _gw_driven_fdot(
            out["f_gw"].to_numpy(dtype=float)[missing_fdot],
            chirp_mass[missing_fdot],
        )
    if not np.all(np.isfinite(fdot)):
        raise ValueError("Could not construct a finite f_gw_dot for every DWD source.")
    out["f_gw_dot"] = fdot
    out["f_gw_dot_source"] = np.where(missing_fdot, "quadrupole_from_masses_and_f", "input_catalogue")

    orientation_mode = str(c.get("orientation_if_missing", "isotropic")).lower()
    rng = np.random.default_rng(int(seed) + int(c.get("orientation_seed_offset", 314159)))
    generated = []
    if "iota_rad" not in out:
        if orientation_mode != "isotropic":
            raise KeyError("Missing inclination; set catalogue.orientation_if_missing: isotropic.")
        out["iota_rad"] = np.arccos(rng.uniform(-1.0, 1.0, len(out)))
        generated.append("iota")
    if "psi_rad" not in out:
        if orientation_mode != "isotropic":
            raise KeyError("Missing polarization; set catalogue.orientation_if_missing: isotropic.")
        out["psi_rad"] = rng.uniform(0.0, np.pi, len(out))
        generated.append("psi")
    if "phi0_rad" not in out:
        if orientation_mode != "isotropic":
            raise KeyError("Missing initial phase; set catalogue.orientation_if_missing: isotropic.")
        out["phi0_rad"] = rng.uniform(0.0, 2.0 * np.pi, len(out))
        generated.append("phi0")
    out["orientation_source"] = (
        "isotropic_seeded:" + ",".join(generated) if generated else "input_catalogue"
    )

    if "age_Gyr" not in out:
        out["age_Gyr"] = 0.0
    out["age_Gyr"] = pd.to_numeric(out["age_Gyr"], errors="coerce")
    if not np.all(np.isfinite(out["age_Gyr"].to_numpy(dtype=float))):
        raise ValueError("DWD ages must be finite after conversion to age_Gyr.")
    out["lnA_intrinsic_placeholder"] = 0.0
    return out


def load_segmented_hdf_collection(cfg):
    """Read and concatenate every HDF segment in ``LISA_f3_fiducial``.

    Empty, schema-free segment files are accepted only when explicitly enabled.
    Exact duplicate physical rows are removed before provenance and persistent
    source IDs are assigned.
    """
    c = cfg["catalogue"]
    files = _segmented_collection_files(c)
    fingerprint = _segmented_collection_fingerprint(files, c)
    configured_key = str(c.get("hdf_key", "LISA_f3_FZ_fiducial"))
    configured_key = configured_key if configured_key.startswith("/") else f"/{configured_key}"
    allow_empty = bool(c.get("allow_empty_segments", True))

    parts = []
    empty_files = []
    schema = None
    for path in files:
        try:
            with pd.HDFStore(path, mode="r") as store:
                keys = store.keys()
        except ImportError as exc:
            raise ImportError(
                "Reading the segmented pandas HDF collection requires PyTables. "
                "Install the project dependencies (and requirements-cluster.txt on Slurm)."
            ) from exc

        if not keys:
            if not allow_empty:
                raise ValueError(f"HDF segment contains no pandas datasets: {path}")
            empty_files.append(path.name)
            continue
        if configured_key not in keys:
            raise KeyError(
                f"HDF segment {path.name} has keys {keys}, expected {configured_key}."
            )
        part = pd.read_hdf(path, key=configured_key)
        if part.empty:
            if not allow_empty:
                raise ValueError(f"HDF segment contains an empty table: {path}")
            empty_files.append(path.name)
            continue
        if schema is None:
            schema = tuple(part.columns)
        elif bool(c.get("strict_schema", True)) and tuple(part.columns) != schema:
            raise ValueError(f"HDF segment schema mismatch in {path.name}.")
        part = part.reset_index(drop=True)
        part["catalogue_segment"] = path.name
        part["catalogue_segment_row"] = np.arange(len(part), dtype=np.int64)
        parts.append(part)

    if not parts:
        raise ValueError("All configured DWD HDF segments were empty.")
    combined = pd.concat(parts, ignore_index=True, sort=False)
    provenance = {"catalogue_segment", "catalogue_segment_row"}
    physical_columns = [name for name in combined.columns if name not in provenance]
    duplicate_mask = combined.duplicated(subset=physical_columns, keep="first")
    duplicate_count = int(np.sum(duplicate_mask))
    if duplicate_count:
        if bool(c.get("drop_exact_duplicates", True)):
            combined = combined.loc[~duplicate_mask].reset_index(drop=True)
        else:
            raise ValueError(
                f"The segmented collection contains {duplicate_count} exact duplicate rows; "
                "enable catalogue.drop_exact_duplicates or clean the source files."
            )

    combined = _standardize_dwd_columns(combined, cfg, cfg.get("random_seed", 1234))
    combined["catalogue_source_fingerprint"] = fingerprint
    combined["catalogue_loader_version"] = __CATALOGUE_PATCH_VERSION__
    combined["catalogue_collection_version"] = SEGMENTED_COLLECTION_VERSION
    combined["catalogue_segment_count"] = len(files)
    combined["catalogue_nonempty_segment_count"] = len(parts)
    combined["catalogue_empty_segment_count"] = len(empty_files)
    combined["catalogue_exact_duplicates_removed"] = duplicate_count
    print(
        "[catalogue] segmented collection: "
        f"{len(files)} files, {len(parts)} non-empty, {len(empty_files)} empty, "
        f"{len(combined):,} unique rows ({duplicate_count} exact duplicates removed)"
    )
    return combined


def _discover_lisa_band_group(hdf, configured_group=None):
    """Return the configured or uniquely discoverable ``*/lisa_band`` group."""
    if configured_group:
        normalized = str(configured_group).strip("/")
        if normalized in hdf and isinstance(hdf[normalized], h5py.Group):
            return normalized

    candidates = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Group) and name.rstrip("/").endswith("/lisa_band"):
            candidates.append(name)

    hdf.visititems(visitor)
    if len(candidates) == 1:
        return candidates[0]
    if configured_group:
        raise KeyError(
            f"HDF5 group {configured_group!r} was not found and automatic discovery "
            f"found {len(candidates)} lisa_band groups: {candidates}."
        )
    raise KeyError(
        "Set catalogue.hdf5_group: automatic discovery requires exactly one "
        f"*/lisa_band group, found {candidates}."
    )


def load_cosmic_hdf5(path, group=None):
    """Load a basil-cosmic/COSMIC LISA-band group of parallel 1-D datasets."""
    path = Path(path).expanduser()
    with h5py.File(path, "r") as hdf:
        group_name = _discover_lisa_band_group(hdf, group)
        hdf_group = hdf[group_name]
        columns = {
            key: dataset[()]
            for key, dataset in hdf_group.items()
            if isinstance(dataset, h5py.Dataset) and dataset.ndim == 1
        }

    if not columns:
        raise ValueError(f"HDF5 group /{group_name} contains no one-dimensional datasets.")
    lengths = {key: len(values) for key, values in columns.items()}
    unique_lengths = sorted(set(lengths.values()))
    if len(unique_lengths) != 1:
        raise ValueError(
            f"HDF5 group /{group_name} has inconsistent one-dimensional dataset "
            f"lengths: {lengths}."
        )
    frame = pd.DataFrame(columns)
    frame["catalogue_hdf5_group"] = f"/{group_name}"
    print(
        f"[catalogue] COSMIC LISA-band file: {path.name}, group=/{group_name}, "
        f"{len(frame):,} rows, {len(columns)} datasets"
    )
    return frame


def load_sangria_csv(path):
    df = pd.read_csv(path)
    mapping = {
        "Frequency": "f_gw",
        "FrequencyDerivative": "f_gw_dot",
        "EclipticLatitude": "beta_ecl",
        "EclipticLongitude": "lambda_ecl",
        "Amplitude": "amplitude",
        "Inclination": "iota_rad",
        "Polarization": "psi_rad",
        "InitialPhase": "phi0_rad",
    }
    return df.rename(columns={k: v for k, v in mapping.items() if k in df.columns})


# -----------------------------------------------------------------------------
# Sampling and vertical-profile utilities
# -----------------------------------------------------------------------------


def sample_radial_exponential(n, Rd=2.5, Rmax=20.0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    out = []
    need = int(n)
    while need > 0:
        cand = rng.gamma(2.0, Rd, size=max(need * 3, 5000))
        cand = cand[cand <= Rmax]
        take = cand[:need]
        out.append(take)
        need -= len(take)
    return np.concatenate(out)


def sech2_sample(h, rng):
    u = np.clip(rng.random(len(h)), 1e-12, 1 - 1e-12)
    return h * np.arctanh(2 * u - 1)


def _inverse_vertical_cdf(q, h, profile="sech2", q_clip=1.0e-6):
    """Inverse CDF for the target vertical residual distribution.

    ``q_clip`` truncates only the extreme empirical endpoints, preventing a
    finite catalogue from producing arbitrarily large sech-squared tails.
    """
    q_clip = float(q_clip)
    if not (0.0 < q_clip < 0.5):
        raise ValueError("vertical_transform.quantile_clip must lie in (0, 0.5).")
    q = np.clip(np.asarray(q, dtype=float), q_clip, 1.0 - q_clip)
    h = np.maximum(np.asarray(h, dtype=float), 1e-8)
    profile = str(profile).lower()
    if profile in {"sech2", "sech^2", "sech_squared"}:
        return h * np.arctanh(2.0 * q - 1.0)
    if profile in {"gaussian", "normal"}:
        from scipy.special import erfinv

        return np.sqrt(2.0) * h * erfinv(2.0 * q - 1.0)
    raise ValueError(f"Unsupported target vertical profile {profile!r}; use 'sech2' or 'gaussian'.")


def _robust_scale_by_group(values, codes, min_count=20, floor=1e-4):
    """Groupwise robust scale; used only for the fallback scaled-residual transform."""
    values = np.asarray(values, dtype=float)
    tmp = pd.DataFrame({"v": values, "code": np.asarray(codes)})
    med = tmp.groupby("code", sort=False)["v"].transform("median").to_numpy()
    mad = np.abs(values - med)
    scale = pd.Series(mad).groupby(tmp["code"], sort=False).transform("median").to_numpy()
    count = tmp.groupby("code", sort=False)["v"].transform("count").to_numpy()
    global_scale = np.nanmedian(np.abs(values - np.nanmedian(values)))
    global_scale = max(float(1.4826 * global_scale), floor)
    scale = 1.4826 * scale
    scale = np.where((count >= min_count) & np.isfinite(scale) & (scale > floor), scale, global_scale)
    return np.maximum(scale, floor)


def _column_or_default(df, names, default=0.0):
    for name in names:
        if name in df:
            return df[name].to_numpy(dtype=float)
    return np.full(len(df), default, dtype=float)


def _age_array(df):
    age = _column_or_default(df, ("age_Gyr", "age_gyr", "t_age_Gyr", "t_age_gyr", "age"), default=np.nan)
    return age if np.any(np.isfinite(age)) else None


def _finite_edges_from_config(values, cfg_value, default_edges):
    if cfg_value is not None:
        edges = np.asarray(cfg_value, dtype=float)
    else:
        edges = np.asarray(default_edges, dtype=float)
    edges = np.unique(edges[np.isfinite(edges)])
    if len(edges) < 2:
        lo, hi = np.nanmin(values), np.nanmax(values)
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            lo, hi = 0.0, 1.0
        edges = np.linspace(lo, hi, 8)
    return edges


def _bin_index(values, edges):
    idx = np.digitize(values, edges) - 1
    return np.clip(idx, 0, len(edges) - 2).astype(np.int32)


def _groupwise_median_with_fallback(
    values,
    primary_codes,
    fallback_codes=None,
    min_count=30,
    return_level=False,
):
    """Return groupwise median using primary codes, with safe coarse/global fallback.

    ``pandas.Series.to_numpy()`` can return a read-only view on some pandas/NumPy
    combinations, especially after groupby-transform.  The arrays are mutated
    below, so we always request writable copies.  We also track the effective
    group count after fallback; otherwise a valid coarse-bin median could be
    overwritten by the global median simply because the fine bin was small.
    """
    values = np.asarray(values, dtype=float)
    tmp = pd.DataFrame({"v": values, "primary": np.asarray(primary_codes)})

    med = np.array(tmp.groupby("primary", sort=False)["v"].transform("median"), dtype=float, copy=True)
    cnt = np.array(tmp.groupby("primary", sort=False)["v"].transform("count"), dtype=float, copy=True)
    eff_cnt = cnt.copy()
    level = np.zeros(len(values), dtype=np.int8)

    bad = (~np.isfinite(med)) | (eff_cnt < min_count)
    if fallback_codes is not None and np.any(bad):
        tmp["fallback"] = np.asarray(fallback_codes)
        med_fb = np.array(tmp.groupby("fallback", sort=False)["v"].transform("median"), dtype=float, copy=True)
        cnt_fb = np.array(tmp.groupby("fallback", sort=False)["v"].transform("count"), dtype=float, copy=True)
        use_fb = bad & np.isfinite(med_fb) & (cnt_fb >= min_count)
        med[use_fb] = med_fb[use_fb]
        eff_cnt[use_fb] = cnt_fb[use_fb]
        level[use_fb] = 1
        bad = (~np.isfinite(med)) | (eff_cnt < min_count)

    global_med = float(np.nanmedian(values)) if np.any(np.isfinite(values)) else 0.0
    med[bad] = global_med
    level[bad] = 2
    if return_level:
        return med, level
    return med


def _empirical_quantile_by_group(values, primary_codes, fallback_codes=None, min_count=30):
    """Empirical rank/quantile of values inside bins, with coarse/global fallback.

    The plotting-position convention q=(rank-0.5)/N avoids exact 0 or 1 and
    therefore avoids infinities in the target inverse CDF.
    """
    values = np.asarray(values, dtype=float)
    tmp = pd.DataFrame({"v": values, "primary": np.asarray(primary_codes)})
    rank = np.array(tmp.groupby("primary", sort=False)["v"].rank(method="average"), dtype=float, copy=True)
    cnt = np.array(tmp.groupby("primary", sort=False)["v"].transform("count"), dtype=float, copy=True)
    q = np.array((rank - 0.5) / np.maximum(cnt, 1.0), dtype=float, copy=True)
    group_count = cnt.copy()
    level = np.zeros(len(values), dtype=np.int8)

    bad = (~np.isfinite(q)) | (cnt < min_count)
    if fallback_codes is not None and np.any(bad):
        tmp["fallback"] = np.asarray(fallback_codes)
        rank_fb = np.array(tmp.groupby("fallback", sort=False)["v"].rank(method="average"), dtype=float, copy=True)
        cnt_fb = np.array(tmp.groupby("fallback", sort=False)["v"].transform("count"), dtype=float, copy=True)
        q_fb = np.array((rank_fb - 0.5) / np.maximum(cnt_fb, 1.0), dtype=float, copy=True)
        use_fb = bad & np.isfinite(q_fb) & (cnt_fb >= min_count)
        q[use_fb] = q_fb[use_fb]
        group_count[use_fb] = cnt_fb[use_fb]
        level[use_fb] = 1
        bad = (~np.isfinite(q)) | (group_count < min_count)

    if np.any(bad):
        rank_all = np.array(pd.Series(values).rank(method="average"), dtype=float, copy=True)
        q_all = np.array((rank_all - 0.5) / max(len(values), 1), dtype=float, copy=True)
        q[bad] = q_all[bad]
        group_count[bad] = len(values)
        level[bad] = 2

    return (
        np.clip(q, 1e-12, 1 - 1e-12),
        group_count.astype(np.int32),
        level,
    )


def _target_scale_height(R, cfg, flare_func):
    """Age-independent target h_z(R) used in the controlled transform."""
    sm = cfg.get("spatial_model", {})
    vt = sm.get("vertical_transform", {}) or {}
    if flare_func is not None:
        return np.asarray(flare_func(R), dtype=float)
    return np.full(len(R), float(vt.get("fallback_h_kpc", 0.35)), dtype=float)


def _validate_vertical_transform_domain(R, phi, Z0, h_target, cfg):
    """Fail fast when a Galactic-disk warp is evaluated outside its domain."""
    vt = cfg.get("spatial_model", {}).get("vertical_transform", {}) or {}
    domain = cfg.get("spatial_model", {}).get("warp_domain", {}) or {}
    R_min = float(domain.get("R_min_kpc", 0.0))
    R_max = float(domain.get("R_max_kpc", 20.0))

    arrays = {"R": R, "phi": phi, "Z0": Z0, "h_target": h_target}
    for name, values in arrays.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Vertical transform received non-finite {name} values.")

    if np.any(R < R_min) or np.any(R > R_max):
        raise ValueError(
            "Warp injection received sources outside the configured Galactic-disk "
            f"domain [{R_min:.3f}, {R_max:.3f}] kpc: "
            f"R_min={np.nanmin(R):.3f}, R_max={np.nanmax(R):.3f} kpc. "
            "Apply catalogue.disk_selection before embedding or enlarge the "
            "domain only after validating the warp model there."
        )

    h_min = float(vt.get("min_target_h_kpc", 1.0e-3))
    h_max = float(vt.get("max_target_h_kpc", 5.0))
    if np.any(h_target < h_min) or np.any(h_target > h_max):
        raise ValueError(
            "Target scale heights are outside the configured range "
            f"[{h_min:.4g}, {h_max:.4g}] kpc: "
            f"h_min={np.nanmin(h_target):.4g}, h_max={np.nanmax(h_target):.4g}."
        )


def _validate_vertical_transform_output(
    R_before,
    phi_before,
    Z_new,
    out,
    cfg,
    *,
    enforce_transformed_height_limit=True,
):
    """Verify geometry and, for controlled transforms, the generated height.

    ``max_abs_Z_new_kpc`` protects a synthetic controlled vertical transform
    from producing an unphysical result.  It is not a native-catalogue cut:
    preserve-input mode must retain every finite original height exactly.
    """
    if not np.allclose(out["R_kpc"].to_numpy(dtype=float), R_before, rtol=0.0, atol=1.0e-10):
        raise RuntimeError("Vertical transform changed Galactocentric radius R.")
    dphi = np.angle(np.exp(1j * (out["phi_rad"].to_numpy(dtype=float) - phi_before)))
    if not np.allclose(dphi, 0.0, rtol=0.0, atol=1.0e-10):
        raise RuntimeError("Vertical transform changed Galactocentric azimuth phi.")

    if not np.all(np.isfinite(Z_new)):
        raise ValueError("The vertical coordinates contain non-finite values.")
    if not enforce_transformed_height_limit:
        return

    max_abs_Z = float(
        cfg.get("spatial_model", {})
        .get("vertical_transform", {})
        .get("max_abs_Z_new_kpc", 30.0)
    )
    if np.nanmax(np.abs(Z_new)) > max_abs_Z:
        raise ValueError(
            "The vertical transform generated an unphysical height: "
            f"max|Z_new|={np.nanmax(np.abs(Z_new)):.3f} kpc, "
            f"configured limit={max_abs_Z:.3f} kpc."
        )


def _permute_quantiles_for_static_closure(q, primary_codes, fallback_codes, fallback_level, rng):
    """Break inherited age--height ordering while preserving each rank grid."""
    q = np.asarray(q, dtype=float)
    primary_codes = np.asarray(primary_codes, dtype=np.int64)
    fallback_codes = np.asarray(fallback_codes, dtype=np.int64)
    level = np.asarray(fallback_level, dtype=np.int8)
    effective = np.where(
        level == 0,
        primary_codes,
        np.where(level == 1, 1_000_000 + fallback_codes, 2_000_000),
    )
    shuffled = q.copy()
    for code in np.unique(effective):
        idx = np.flatnonzero(effective == code)
        if len(idx) > 1:
            shuffled[idx] = q[rng.permutation(idx)]
    return shuffled


def _vertical_transform_quantile(R, phi, Z0, age, Zw_target, h_target, cfg, rng):
    """Formal robust rank/quantile vertical transform.

    It estimates the original local mid-plane, ranks original residuals in R-age
    bins, maps those ranks through the target residual distribution, and finally
    adds the target warp mid-plane.
    """
    vt = cfg.get("spatial_model", {}).get("vertical_transform", {}) or {}
    n = len(Z0)

    R_edges = _finite_edges_from_config(
        R,
        vt.get("R_bins_kpc"),
        default_edges=np.array([0, 4, 6, 8, 10, 12, 14, 16, 18, 20], dtype=float),
    )
    rbin = _bin_index(R, R_edges)

    phi_bins = int(vt.get("phi_bins", 12))
    phibin = np.floor((np.mod(phi, 2 * np.pi) / (2 * np.pi)) * phi_bins).astype(np.int32)
    phibin = np.clip(phibin, 0, phi_bins - 1)

    use_age_bins = bool(vt.get("use_age_bins", False)) and age is not None and np.any(np.isfinite(age))
    if use_age_bins:
        age_edges = _finite_edges_from_config(
            np.nan_to_num(age, nan=np.nanmedian(age)),
            vt.get("age_bins_Gyr"),
            default_edges=np.array([0, 1, 3, 6, 9, 12, 20], dtype=float),
        )
        agebin = _bin_index(np.nan_to_num(age, nan=np.nanmedian(age)), age_edges)
    else:
        agebin = np.zeros(n, dtype=np.int32)

    # Estimate one original geometric mid-plane from (R, phi), independent of
    # age.  Age enters the conditional residual ranks, not the mid-plane itself.
    # This prevents a latent simulation label from defining the controlled
    # mid-plane. Age is used only to stratify the residual-rank shuffle.
    mid_primary = rbin + 100 * phibin
    mid_fallback = rbin
    q_primary = rbin + 10000 * agebin
    q_fallback = rbin

    min_mid = int(vt.get("min_midplane_bin_size", vt.get("min_bin_size", 30)))
    min_q = int(vt.get("min_quantile_bin_size", vt.get("min_bin_size", 30)))

    Z_mid_orig, mid_fallback_level = _groupwise_median_with_fallback(
        Z0,
        mid_primary,
        mid_fallback,
        min_count=min_mid,
        return_level=True,
    )
    residual_orig = Z0 - Z_mid_orig
    q, q_count, q_fallback_level = _empirical_quantile_by_group(
        residual_orig,
        q_primary,
        q_fallback,
        min_count=min_q,
    )

    assignment = str(vt.get("quantile_assignment", "randomized_within_R_age")).lower()
    if assignment in {"randomized_within_r_age", "randomized", "shuffle", "shuffled"}:
        q = _permute_quantiles_for_static_closure(q, q_primary, q_fallback, q_fallback_level, rng)
        assignment = "randomized_within_R_age"
    elif assignment in {"preserved", "deterministic", "original_rank"}:
        assignment = "preserved_original_rank"
    else:
        raise ValueError(
            "vertical_transform.quantile_assignment must be randomized_within_R_age or preserved"
        )

    profile = vt.get("target_profile", cfg.get("spatial_model", {}).get("vertical_profile", "sech2"))
    q_clip = float(vt.get("quantile_clip", 1.0e-6))
    q_used = np.clip(q, q_clip, 1.0 - q_clip)
    residual_new = _inverse_vertical_cdf(q_used, h_target, profile=profile, q_clip=q_clip)
    Z_new = Zw_target + residual_new

    meta = {
        "Z_mid_orig_kpc": Z_mid_orig,
        "Z_residual_orig_kpc": residual_orig,
        "Z_residual_new_kpc": residual_new,
        "vertical_quantile": q,
        "vertical_quantile_used": q_used,
        "vertical_bin_count": q_count,
        "midplane_fallback_level": mid_fallback_level,
        "quantile_fallback_level": q_fallback_level,
        "h_z_target_kpc": h_target,
        "vertical_quantile_assignment": np.repeat(assignment, n),
    }
    return Z_new, meta


def _vertical_transform_scaled_or_preserved(R, phi, Z0, age, Zw_target, h_target, cfg, method):
    vt = cfg.get("spatial_model", {}).get("vertical_transform", {}) or {}
    r_edges = _finite_edges_from_config(R, vt.get("R_bins_kpc"), np.array([0, 4, 6, 8, 10, 12, 14, 16, 18, 20]))
    rbin = _bin_index(R, r_edges)
    Z_mid_orig = _groupwise_median_with_fallback(Z0, rbin, None, int(vt.get("min_bin_size", 30)))
    residual_orig = Z0 - Z_mid_orig
    if method in {"preserve", "preserve_residual", "old"}:
        residual_new = residual_orig
    else:
        h_orig = _robust_scale_by_group(residual_orig, rbin, min_count=int(vt.get("min_bin_size", 30)))
        residual_new = residual_orig / np.maximum(h_orig, 1e-8) * h_target
    return Zw_target + residual_new, {
        "Z_mid_orig_kpc": Z_mid_orig,
        "Z_residual_orig_kpc": residual_orig,
        "Z_residual_new_kpc": residual_new,
        "h_z_target_kpc": h_target,
    }


# -----------------------------------------------------------------------------
# Observable updates
# -----------------------------------------------------------------------------


def update_observables_from_cylindrical(df, cfg):
    """Recompute X/Y, sky position, distance and amplitude after changing R/phi/Z."""
    out = df.copy()
    sun_position = sun_position_from_config(cfg)
    R = out["R_kpc"].to_numpy(dtype=float)
    phi = out["phi_rad"].to_numpy(dtype=float)
    Z = out["Z_kpc"].to_numpy(dtype=float)
    X, Y, _ = cyl_to_cart(R, phi, Z)
    D, l, b = galactocentric_to_heliocentric(X, Y, Z, sun_position)
    thetaS, phiS = galactic_to_ecliptic(l, b)

    m1 = out["mass_1"].to_numpy(dtype=float) if "mass_1" in out else np.ones(len(out)) * 0.6
    m2 = out["mass_2"].to_numpy(dtype=float) if "mass_2" in out else np.ones(len(out)) * 0.3
    f = out["f_gw"].to_numpy(dtype=float)
    mc = (m1 * m2) ** (3 / 5) / (m1 + m2) ** (1 / 5)
    A = 2 * (mc * TSUN) ** (5 / 3) / (D * KPC_IN_SECONDS) * (np.pi * f) ** (2 / 3)

    out["X_kpc"] = X
    out["Y_kpc"] = Y
    out["distance_kpc"] = D
    out["l_deg"] = np.degrees(l) % 360
    out["b_deg"] = np.degrees(b)
    out["thetaS_rad"] = thetaS
    out["phiS_rad"] = phiS
    out["gw_amplitude"] = A
    out["lnA"] = np.log(np.maximum(A, 1e-300))
    return out


def make_flat_counterpart(df, cfg):
    """Make a no-warp counterpart with identical R,phi and vertical residual ranks.

    This fixes the older diagnostic shortcut that subtracted Z_warp_kpc but left
    l,b,distance and amplitudes unchanged.
    """
    require_source_id(df, "warped catalogue")
    flat = df.copy()
    if "Z_residual_new_kpc" in flat:
        flat["Z_kpc"] = flat["Z_residual_new_kpc"].to_numpy(dtype=float)
    elif "Z_warp_kpc" in flat:
        flat["Z_kpc"] = flat["Z_kpc"].to_numpy(dtype=float) - flat["Z_warp_kpc"].to_numpy(dtype=float)
    else:
        flat["Z_kpc"] = flat["Z_kpc"].to_numpy(dtype=float) - np.nanmedian(flat["Z_kpc"].to_numpy(dtype=float))
    flat["Z_warp_kpc"] = 0.0
    flat["warp_model"] = "flat_counterpart"
    return update_observables_from_cylindrical(flat, cfg)


# -----------------------------------------------------------------------------
# Embedding
# -----------------------------------------------------------------------------


def _native_vertical_components(R, phi, Z, cfg):
    """Estimate a non-parametric native mid-plane without changing the input."""
    analysis = cfg.get("input_structure_analysis", {}) or {}
    edges = _finite_edges_from_config(
        R,
        analysis.get("radial_bins_kpc"),
        np.asarray([0, 4, 6, 7.4, 9, 11, 13, 15, 17.5, 20], dtype=float),
    )
    rbin = _bin_index(R, edges)
    phi_bins = int(analysis.get("azimuth_bins", 24))
    if phi_bins < 4:
        raise ValueError("input_structure_analysis.azimuth_bins must be at least 4.")
    phibin = np.floor(np.mod(phi, 2.0 * np.pi) / (2.0 * np.pi) * phi_bins).astype(int)
    phibin = np.clip(phibin, 0, phi_bins - 1)
    minimum = int(analysis.get("minimum_bin_count", 30))
    midplane = _groupwise_median_with_fallback(
        Z,
        rbin + 1000 * phibin,
        rbin,
        min_count=minimum,
    )
    residual = np.asarray(Z, dtype=float) - midplane
    scale = _robust_scale_by_group(residual, rbin, min_count=minimum)
    return midplane, residual, scale


def embed_catalogue(df, cfg, warp_model_name=None, flare_model_name=None, seed=None):
    """Embed intrinsic binaries into a Galactic warp+flare model.

    The publication scheme keeps parent R and phi, estimates residual ranks in
    local R-age bins, randomly permutes ranks within each effective bin, maps
    them to the target sech^2 profile, and adds the target warp mid-plane.  It
    preserves the cell rank grid without retaining source-specific age/height
    ordering.
    """
    df = ensure_source_id(df)
    rng = np.random.default_rng(seed or cfg.get("random_seed", 1234))
    sm = cfg["spatial_model"]
    cat = cfg["catalogue"]
    n = len(df)
    mode = str(cat.get("spatial_mode", "vertical_transform")).lower()
    vt = sm.get("vertical_transform", {}) or {}

    if mode in {"preserve_input", "native", "native_input"}:
        required = {"xGx", "yGx", "zGx"}
        missing = required.difference(df.columns)
        if missing:
            raise KeyError(
                "catalogue.spatial_mode=preserve_input requires Galactocentric "
                f"Cartesian columns; missing {sorted(missing)}."
            )
        X = df["xGx"].to_numpy(dtype=float)
        Y = df["yGx"].to_numpy(dtype=float)
        Z = df["zGx"].to_numpy(dtype=float)
        R, phi, _ = cart_to_cyl(X, Y, Z)
        age = None
        Zw, residual, h_target = _native_vertical_components(R, phi, Z, cfg)
        meta = {
            "Z_mid_orig_kpc": Zw,
            "Z_residual_orig_kpc": residual,
            "Z_residual_new_kpc": residual,
            "h_z_target_kpc": h_target,
        }
        transform_method = "preserve_input"
        warp_model_name = "native_input_nonparametric_midplane"
        flare_model_name = "native_input_nonparametric_scale"
    else:
        warp_model_name = warp_model_name or sm.get("fiducial_warp", "uppal2024_old_rc")
        flare_model_name = flare_model_name or sm.get("fiducial_flare", "uppal2024_polynomial")
        warp = WARP_REGISTRY[warp_model_name]
        flare = FLARE_REGISTRY.get(flare_model_name)

    if mode == "vertical_transform" and all(c in df.columns for c in ["xGx", "yGx", "zGx"]):
        X0 = df["xGx"].to_numpy(dtype=float)
        Y0 = df["yGx"].to_numpy(dtype=float)
        Z0 = df["zGx"].to_numpy(dtype=float)
        R, phi, _ = cart_to_cyl(X0, Y0, Z0)
        age = _age_array(df)
        Zw = warp(R, phi)
        h_target = _target_scale_height(R, cfg, flare)
        _validate_vertical_transform_domain(R, phi, Z0, h_target, cfg)

        method = str(vt.get("method", "quantile")).lower()
        # Backward compatibility with the old boolean option.
        if "method" not in vt and vt.get("preserve_vertical_residual", False):
            method = "preserve_residual"

        if method in {"quantile", "rank", "rank_quantile"}:
            Z, meta = _vertical_transform_quantile(R, phi, Z0, age, Zw, h_target, cfg, rng)
        elif method in {"scaled", "scaled_residual", "u_scaled"}:
            Z, meta = _vertical_transform_scaled_or_preserved(R, phi, Z0, age, Zw, h_target, cfg, method="scaled")
        elif method in {"preserve", "preserve_residual", "old"}:
            Z, meta = _vertical_transform_scaled_or_preserved(R, phi, Z0, age, Zw, h_target, cfg, method="preserve")
        elif method in {"resample", "sech2_sample"}:
            residual = sech2_sample(h_target, rng)
            Z = Zw + residual
            meta = {
                "Z_mid_orig_kpc": np.full(n, np.nan),
                "Z_residual_orig_kpc": np.full(n, np.nan),
                "Z_residual_new_kpc": residual,
                "h_z_target_kpc": h_target,
            }
        else:
            raise ValueError(f"Unknown spatial_model.vertical_transform.method={method!r}")

        X, Y, _ = cyl_to_cart(R, phi, Z)
        transform_method = method

    elif mode not in {"preserve_input", "native", "native_input"}:
        R = sample_radial_exponential(n, sm.get("radial_scale_length_kpc", 2.5), sm.get("R_max_kpc", 20.0), rng)
        phi = rng.uniform(0, 2 * np.pi, n)
        Zw = warp(R, phi)
        age = _age_array(df)
        h_target = _target_scale_height(R, cfg, flare)
        residual = sech2_sample(h_target, rng)
        Z = Zw + residual
        X, Y, _ = cyl_to_cart(R, phi, Z)
        meta = {
            "Z_mid_orig_kpc": np.full(n, np.nan),
            "Z_residual_orig_kpc": np.full(n, np.nan),
            "Z_residual_new_kpc": residual,
            "h_z_target_kpc": h_target,
        }
        transform_method = "resample_spatial"

    out = df.copy()
    out["R_kpc"] = R
    out["phi_rad"] = phi
    out["phi_deg"] = np.degrees(phi) % 360
    out["X_kpc"] = X
    out["Y_kpc"] = Y
    out["Z_kpc"] = Z
    out["Z_warp_kpc"] = Zw
    for key, val in meta.items():
        out[key] = val
    if mode == "vertical_transform":
        standardized_height = np.asarray(
            meta["Z_residual_new_kpc"], dtype=float
        ) / np.maximum(h_target, 1.0e-12)
        finite_age = age is not None and np.sum(np.isfinite(age)) > 2
        age_height_corr = (
            float(
                np.corrcoef(
                    np.asarray(age)[np.isfinite(age)],
                    np.abs(standardized_height[np.isfinite(age)]),
                )[0, 1]
            )
            if finite_age
            else np.nan
        )
        out["vertical_closure_abs_u_age_correlation"] = age_height_corr
        if "vertical_quantile_used" in meta:
            qs = np.sort(np.asarray(meta["vertical_quantile_used"], dtype=float))
            reference_q = (np.arange(len(qs), dtype=float) + 0.5) / max(len(qs), 1)
            out["vertical_closure_uniform_rank_KS"] = float(
                np.max(np.abs(qs - reference_q))
            )
        closure_cfg = vt.get("closure_check", {}) or {}
        if bool(closure_cfg.get("strict", True)) and np.isfinite(age_height_corr):
            tolerance = float(
                closure_cfg.get("max_abs_age_height_correlation", 0.05)
            )
            if abs(age_height_corr) > tolerance:
                raise RuntimeError(
                    "Static warp+flare injection retained an age--height "
                    "correlation after resampling: "
                    f"|corr(age, |Z-Zw|/h)|={abs(age_height_corr):.4f} "
                    f"> {tolerance:.4f}."
                )
    out["warp_model"] = warp_model_name
    out["flare_model"] = flare_model_name
    out["embedding_mode"] = mode
    out["vertical_transform_method"] = transform_method
    out["embedding_schema_version"] = EMBEDDING_SCHEMA_VERSION
    out["embedding_config_fingerprint"] = embedding_config_fingerprint(
        cfg, warp_model_name, flare_model_name
    )
    out = update_observables_from_cylindrical(out, cfg)
    if mode in {"vertical_transform", "preserve_input", "native", "native_input"} and all(c in df.columns for c in ["xGx", "yGx", "zGx"]):
        _validate_vertical_transform_output(
            R,
            phi,
            Z,
            out,
            cfg,
            enforce_transformed_height_limit=(mode == "vertical_transform"),
        )
    if mode in {"preserve_input", "native", "native_input"}:
        original_z = df["zGx"].to_numpy(dtype=float)
        if not np.array_equal(out["Z_kpc"].to_numpy(dtype=float), original_z):
            raise RuntimeError(
                "Native catalogue integrity failure: embedding changed original zGx."
            )
        out["native_original_Z_preserved"] = True
    return out


# -----------------------------------------------------------------------------
# Config entrypoint
# -----------------------------------------------------------------------------


def prepare_intrinsic_catalogue(df, cfg):
    """Apply persistent IDs and the central-disk selection to any catalogue.

    This helper is intentionally safe to call on a cached ``intrinsic.parquet``.
    It prevents an old, unfiltered cache from bypassing the updated disk cut.
    The LISA_f3_fiducial coordinates are in kpc, so the publication
    configurations use ``coordinate_scale_to_kpc: 1.0``.
    """
    out = ensure_source_id(df)
    if str(cfg.get("catalogue", {}).get("spatial_mode", "vertical_transform")).lower() in {
        "vertical_transform",
        "preserve_input",
        "native",
        "native_input",
    }:
        out = select_central_disk_catalogue(out, cfg)
    return out


def load_catalogue_from_config(cfg):
    c = cfg["catalogue"]
    fmt = str(c.get("format", "cosmic_hdf5")).lower()
    if fmt in {"pandas_hdf_collection", "segmented_hdf_collection"}:
        df = load_segmented_hdf_collection(cfg)
    elif fmt == "ldc_sangria_csv":
        df = load_sangria_csv(c["sangria_catalogue"])
    elif fmt == "table_csv":
        df = pd.read_csv(c["input_csv"])
    elif fmt == "table_parquet":
        df = pd.read_parquet(c["input_parquet"])
    elif fmt in {"cosmic_hdf5", "basil_cosmic_hdf5", "lisa_band_hdf5"}:
        df = load_cosmic_hdf5(c["input_hdf5"], c.get("hdf5_group", "CEb60-m12i/lisa_band"))
        df = _standardize_dwd_columns(df, cfg, cfg.get("random_seed", 1234))
    else:
        raise ValueError(
            f"Unsupported catalogue.format={fmt!r}. Use pandas_hdf_collection, "
            "basil_cosmic_hdf5, ldc_sangria_csv, table_csv, or table_parquet."
        )
    if fmt == "table_parquet":
        # Generated controlled catalogues retain native-parent provenance in
        # their rows, but downstream caches must key on the generated file.
        df["catalogue_source_fingerprint"] = catalogue_input_fingerprint(cfg)
        df["catalogue_loader_version"] = __CATALOGUE_PATCH_VERSION__
    elif "catalogue_source_fingerprint" not in df:
        df["catalogue_source_fingerprint"] = catalogue_input_fingerprint(cfg)
    if "catalogue_loader_version" not in df:
        df["catalogue_loader_version"] = __CATALOGUE_PATCH_VERSION__
    df["catalogue_source_name"] = str(c.get("source_name", "default"))
    return prepare_intrinsic_catalogue(df, cfg)
