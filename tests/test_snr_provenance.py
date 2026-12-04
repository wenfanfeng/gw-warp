"""Protect frozen selection compatibility without weakening SNR cache checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gw_warp_nnods.catalogue import (
    __CATALOGUE_PATCH_VERSION__,
    catalogue_input_fingerprint,
)
from gw_warp_nnods.selection import (
    SELECTION_POOL_VERSION,
    SELECTION_SEED_SCHEMA_VERSION,
    selection_full_config_fingerprint,
)
from gw_warp_nnods.selection_dataset import (
    SELECTION_DATASET_VERSION,
    SelectionDataset,
    _implementation_fingerprint,
    _selection_run_root,
)
from gw_warp_nnods.snr_provenance import (
    _SNR_FINGERPRINT_COLUMNS,
    snr_input_fingerprint,
)
from gw_warp_nnods.utils import load_config


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_SELECTION_IMPLEMENTATION = (
    "60e45b7d46111ca259ee4f1f9605c6994765a720ca95a11fe01e312b064624ad"
)
HISTORICAL_SNR_SHA256 = (
    "0c331471a58c746b069a9051f2d81c206a501bdc6fd991c8041489803c0bb118"
)
HISTORICAL_SNR_COLUMNS = (
    "source_id", "f_gw", "f_gw_dot", "l_deg", "b_deg", "lambda_ecl",
    "beta_ecl", "distance_kpc", "gw_amplitude", "h0", "amplitude",
    "chirp_mass_msun", "iota_rad", "psi_rad", "phi0_rad",
)


def _physical_frame():
    frame = pd.DataFrame({
        name: np.asarray([0.1, 0.2, 0.3], dtype=float) + index
        for index, name in enumerate(HISTORICAL_SNR_COLUMNS)
        if name != "source_id"
    })
    frame.insert(0, "source_id", np.asarray([11, 23, 47], dtype=np.int64))
    return frame


def _previous_snr_fingerprint_algorithm(frame):
    """Independent copy of the algorithm extracted from pre-fix snr.py."""
    columns = [name for name in HISTORICAL_SNR_COLUMNS if name in frame.columns]
    hashed = pd.util.hash_pandas_object(
        frame[columns], index=False
    ).to_numpy(dtype=np.uint64)
    digest = hashlib.sha256()
    digest.update("|".join(columns).encode("utf-8"))
    digest.update(hashed.tobytes())
    return digest.hexdigest()


def test_selection_implementation_matches_authoritative_frozen_native_bytes():
    package = ROOT / "gw_warp_nnods"
    digest = hashlib.sha256()
    for name in (
        "selection.py", "selection_dataset.py", "snr.py", "fisher.py",
        "quality.py", "tdi_gwspace.py", "likelihood.py",
    ):
        digest.update(name.encode("utf-8"))
        digest.update((package / name).read_bytes())
    assert digest.hexdigest() == HISTORICAL_SELECTION_IMPLEMENTATION
    assert _implementation_fingerprint() == HISTORICAL_SELECTION_IMPLEMENTATION
    snr = (package / "snr.py").read_bytes()
    assert len(snr) == 7860
    assert hashlib.sha256(snr).hexdigest() == HISTORICAL_SNR_SHA256


@pytest.mark.parametrize("partial", [False, True])
def test_moved_snr_fingerprint_preserves_previous_algorithm_without_mutation(partial):
    frame = _physical_frame()
    if partial:
        frame = frame[["source_id", "l_deg", "distance_kpc"]]
    before = frame.copy(deep=True)
    assert _SNR_FINGERPRINT_COLUMNS == HISTORICAL_SNR_COLUMNS
    assert snr_input_fingerprint(frame) == _previous_snr_fingerprint_algorithm(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_snr_fingerprint_ignores_diagnostics_column_order_and_dataframe_index():
    frame = _physical_frame()
    expected = snr_input_fingerprint(frame)
    frame["fisher_n_clipped_Network"] = [0, 1, 0]
    frame["rho_network"] = [20.0, 40.0, 60.0]
    frame["analysis_note"] = ["old", "new", "test"]
    frame.index = [101, 202, 303]
    frame = frame[list(reversed(frame.columns))]
    assert snr_input_fingerprint(frame) == expected


@pytest.mark.parametrize(
    "column", ["source_id", "l_deg", "b_deg", "distance_kpc", "f_gw"]
)
def test_snr_fingerprint_changes_with_source_identity_or_physical_inputs(column):
    frame = _physical_frame()
    changed = frame.copy()
    changed.loc[0, column] += 1
    assert snr_input_fingerprint(changed) != snr_input_fingerprint(frame)


def test_snr_fingerprint_requires_source_ids_and_a_physical_input():
    with pytest.raises(KeyError, match="source_id"):
        snr_input_fingerprint(pd.DataFrame({"f_gw": [0.001]}))
    with pytest.raises(KeyError, match="Insufficient columns"):
        snr_input_fingerprint(pd.DataFrame({"source_id": [1], "rho_network": [10.0]}))
    with pytest.raises(ValueError, match="unique"):
        snr_input_fingerprint(pd.DataFrame({"source_id": [1, 1], "f_gw": [0.001, 0.002]}))
    with pytest.raises(ValueError, match="complete"):
        snr_input_fingerprint(pd.DataFrame({"source_id": [1, None], "f_gw": [0.001, 0.002]}))


def _frozen_metadata_fixture(tmp_path):
    """A minimal manifest exercises cache admission, not detector integration."""
    cfg = load_config(ROOT / "configs/publication_cluster.yaml")
    raw = tmp_path / "parent.csv"
    pd.DataFrame({"source_id": [11, 23, 47]}).to_csv(raw, index=False)
    cfg["catalogue"] = {"format": "table_csv", "input_csv": str(raw)}
    cfg["selection"]["injection_pool_path"] = str(tmp_path / "injection_pool.parquet")
    root = _selection_run_root(cfg)
    root.mkdir(parents=True)
    manifest = {
        "dataset_version": SELECTION_DATASET_VERSION,
        "selection_pool_version": SELECTION_POOL_VERSION,
        "selection_seed_schema_version": SELECTION_SEED_SCHEMA_VERSION,
        "selection_implementation_fingerprint": HISTORICAL_SELECTION_IMPLEMENTATION,
        "selection_full_config_fingerprint": selection_full_config_fingerprint(cfg),
        "catalogue_source_fingerprint": catalogue_input_fingerprint(cfg),
        "catalogue_loader_version": __CATALOGUE_PATCH_VERSION__,
    }
    return cfg, root, manifest


def _write_metadata(root, manifest):
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (root / "_SUCCESS").write_text(hashlib.sha256(path.read_bytes()).hexdigest())


def test_selection_cache_accepts_historical_implementation_and_rejects_tampering(tmp_path):
    cfg, root, manifest = _frozen_metadata_fixture(tmp_path)
    _write_metadata(root, manifest)
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    dataset = SelectionDataset.from_config(cfg)
    assert dataset.root == root
    assert dataset.manifest["selection_implementation_fingerprint"] == HISTORICAL_SELECTION_IMPLEMENTATION
    assert {path.name: path.read_bytes() for path in root.iterdir()} == before

    # Recompute _SUCCESS as well: the implementation gate, not only the file
    # checksum, must reject incompatible numerical-generation source bytes.
    manifest["selection_implementation_fingerprint"] = "0" * 64
    _write_metadata(root, manifest)
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    with pytest.raises(ValueError, match="selection_implementation_fingerprint"):
        SelectionDataset.from_config(cfg)
    assert {path.name: path.read_bytes() for path in root.iterdir()} == before
