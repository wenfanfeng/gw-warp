import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from gw_warp_nnods.catalogue import (
    embed_catalogue,
    load_catalogue_from_config,
    load_cosmic_hdf5,
    resolve_catalogue_source,
    select_central_disk_catalogue,
)
class CatalogueSourceTests(unittest.TestCase):
    def test_named_source_resolves_paths_output_and_nested_overrides(self):
        cfg = {
            "output_dir": "/tmp/base",
            "catalogue": {
                "format": "table_csv",
                "input_csv": "/tmp/base.csv",
                "disk_selection": {"enabled": True},
                "sources": {
                    "ce": {
                        "format": "basil_cosmic_hdf5",
                        "input_hdf5": "/data/ce.hdf5",
                        "output_dir": "/tmp/ce",
                        "spatial_mode": "preserve_input",
                        "config_overrides": {
                            "selection": {
                                "injection_pool_path": "/tmp/ce/pool.parquet"
                            }
                        },
                    }
                },
            },
            "selection": {"injection_pool_path": "/tmp/base/pool.parquet"},
        }
        resolved = resolve_catalogue_source(cfg, "ce")
        self.assertEqual(resolved["output_dir"], "/tmp/ce")
        self.assertEqual(resolved["catalogue"]["format"], "basil_cosmic_hdf5")
        self.assertEqual(resolved["catalogue"]["source_name"], "ce")
        self.assertTrue(resolved["catalogue"]["disk_selection"]["enabled"])
        self.assertEqual(
            resolved["selection"]["injection_pool_path"],
            "/tmp/ce/pool.parquet",
        )
        self.assertEqual(cfg["output_dir"], "/tmp/base")
        with patch.dict("os.environ", {"GW_WARP_CATALOGUE_SOURCE": "ce"}):
            from_environment = resolve_catalogue_source(cfg)
        self.assertEqual(from_environment["catalogue"]["source_name"], "ce")

    def test_basil_cosmic_group_is_discovered_and_standardized(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "CEb60_m12i-000_LISA.hdf5"
            n = 48
            with h5py.File(path, "w") as hdf:
                group = hdf.create_group("CEb60-m12i/lisa_band")
                values = {
                    "mass_1": np.full(n, 0.6),
                    "mass_2": np.full(n, 0.4),
                    "f_gw": np.full(n, 2.0e-3),
                    "f_gw_dot": np.full(n, 1.0e-16),
                    "xGx": np.linspace(5.0, 10.0, n),
                    "yGx": np.linspace(-1.0, 1.0, n),
                    "zGx": np.linspace(-0.2, 0.2, n),
                    "inc": np.full(n, 1.0),
                    "pol": np.full(n, 0.2),
                    "ref": np.full(n, 0.3),
                    "age": np.full(n, 5.0),
                }
                for name, value in values.items():
                    group.create_dataset(name, data=value)

            raw = load_cosmic_hdf5(path)
            self.assertEqual(len(raw), n)
            self.assertEqual(set(raw["catalogue_hdf5_group"]), {"/CEb60-m12i/lisa_band"})

            cfg = {
                "random_seed": 12,
                "catalogue": {
                    "format": "basil_cosmic_hdf5",
                    "input_hdf5": str(path),
                    "hdf5_group": "wrong-name/lisa_band",
                    "spatial_mode": "preserve_input",
                    "disk_selection": {
                        "enabled": True,
                        "coordinate_scale_to_kpc": 1.0,
                        "R_min_kpc": 0.0,
                        "R_max_kpc": 20.0,
                        "abs_Z_max_kpc": 10.0,
                    },
                },
            }
            loaded = load_catalogue_from_config(cfg)
            self.assertEqual(len(loaded), n)
            self.assertIn("iota_rad", loaded)
            self.assertIn("chirp_mass_msun", loaded)
            self.assertTrue(loaded["source_id"].is_unique)

    def test_cylindrical_parent_selection_has_no_spherical_r3d_cut(self):
        frame = pd.DataFrame(
            {
                "source_id": [0, 1, 2],
                "xGx": [10.0, 10.0, 10.0],
                "yGx": [0.0, 0.0, 0.0],
                "zGx": [1.0, 20.0, 400.0],
            }
        )
        base = {
            "catalogue": {
                "disk_selection": {
                    "enabled": True,
                    "coordinate_scale_to_kpc": 1.0,
                    "R_min_kpc": 0.0,
                    "R_max_kpc": 20.0,
                    "abs_Z_max_kpc": 10.0,
                }
            }
        }
        controlled = select_central_disk_catalogue(frame, base)
        np.testing.assert_array_equal(controlled.source_id.to_numpy(), [0])

        native = {
            "catalogue": {
                "disk_selection": {
                    **base["catalogue"]["disk_selection"],
                    "abs_Z_max_kpc": None,
                }
            }
        }
        preserved = select_central_disk_catalogue(frame, native)
        np.testing.assert_array_equal(preserved.source_id.to_numpy(), [0, 1, 2])
        self.assertGreater(float(preserved.r3d_original_kpc.max()), 300.0)

    def test_preserve_input_embedding_does_not_move_sources(self):
        rng = np.random.default_rng(42)
        n = 240
        R = rng.uniform(5.0, 15.0, n)
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        Z = 0.2 * np.sin(phi) + rng.normal(0.0, 0.1, n)
        # Native preserve-input mode must not inherit the controlled
        # max_abs_Z_new_kpc validation gate.
        Z[-1] = 400.0
        frame = pd.DataFrame(
            {
                "source_id": np.arange(n),
                "xGx": R * np.cos(phi),
                "yGx": R * np.sin(phi),
                "zGx": Z,
                "mass_1": np.full(n, 0.6),
                "mass_2": np.full(n, 0.4),
                "f_gw": np.full(n, 2.0e-3),
            }
        )
        cfg = {
            "random_seed": 1,
            "catalogue": {"spatial_mode": "preserve_input"},
            "spatial_model": {
                "sun_position_kpc": [-8.178, 0.0, 0.025],
                "vertical_transform": {"closure_check": {"strict": True}},
            },
            "input_structure_analysis": {
                "radial_bins_kpc": [0, 8, 12, 20],
                "azimuth_bins": 8,
                "minimum_bin_count": 3,
            },
        }
        embedded = embed_catalogue(frame, cfg)
        np.testing.assert_allclose(embedded["X_kpc"], frame["xGx"])
        np.testing.assert_allclose(embedded["Y_kpc"], frame["yGx"])
        np.testing.assert_allclose(embedded["Z_kpc"], frame["zGx"])
        self.assertEqual(set(embedded["embedding_mode"]), {"preserve_input"})


if __name__ == "__main__":
    unittest.main()
