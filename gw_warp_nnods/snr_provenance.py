"""Catalogue-cache identity, separate from the frozen SNR implementation.

Keep these input-content checks outside ``snr.py``: finalized selection data
hash that file's complete bytes, including helpers unrelated to integration.
Moving this helper does not change its columns, hashing or cache semantics.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .catalogue import SOURCE_ID_COLUMN, require_source_id

_SNR_FINGERPRINT_COLUMNS = (
    SOURCE_ID_COLUMN,
    "f_gw",
    "f_gw_dot",
    "l_deg",
    "b_deg",
    "lambda_ecl",
    "beta_ecl",
    "distance_kpc",
    "gw_amplitude",
    "h0",
    "amplitude",
    "chirp_mass_msun",
    "iota_rad",
    "psi_rad",
    "phi0_rad",
)


def snr_input_fingerprint(df):
    """Hash the physical columns that define an SNR catalogue cache."""
    require_source_id(df, "SNR input catalogue")
    columns = [name for name in _SNR_FINGERPRINT_COLUMNS if name in df.columns]
    if len(columns) < 2:
        raise KeyError("Insufficient columns to validate an SNR catalogue cache.")
    hashed = pd.util.hash_pandas_object(
        df[columns], index=False
    ).to_numpy(dtype=np.uint64)
    digest = hashlib.sha256()
    digest.update("|".join(columns).encode("utf-8"))
    digest.update(hashed.tobytes())
    return digest.hexdigest()
