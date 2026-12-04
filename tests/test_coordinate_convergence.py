import tempfile
import unittest
from pathlib import Path

import pandas as pd

from gw_warp_nnods.likelihood import parameter_names
from gw_warp_nnods.coordinate_convergence import compare_M3_coordinate_posteriors


class CoordinateConvergenceTests(unittest.TestCase):
    def _write_summary(self, directory, shift):
        directory.mkdir(parents=True)
        rows = []
        for name in parameter_names("matched_static_warp_flare"):
            rows.append(
                {
                    "parameter": name,
                    "q16": -1.0,
                    "median": shift,
                    "q84": 1.0,
                }
            )
        pd.DataFrame(rows).to_csv(
            directory / "posterior_summary_matched_static_warp_flare.csv",
            index=False,
        )

    def test_equal_posteriors_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            low, high = root / "low", root / "high"
            self._write_summary(low, 0.0)
            self._write_summary(high, 0.0)
            result = compare_M3_coordinate_posteriors(
                {1024: low, 2048: high},
                root / "convergence.csv",
            )
            self.assertTrue(result["pass"].all())
            self.assertTrue((root / "convergence.json").exists())

    def test_large_shift_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            low, high = root / "low", root / "high"
            self._write_summary(low, 0.5)
            self._write_summary(high, 0.0)
            with self.assertRaises(RuntimeError):
                compare_M3_coordinate_posteriors(
                    {1024: low, 2048: high},
                    root / "convergence.csv",
                    threshold_sigma=0.2,
                )


if __name__ == "__main__":
    unittest.main()
