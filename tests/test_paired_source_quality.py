import copy
import unittest

import numpy as np
import pandas as pd

from gw_warp_nnods.plots import paired_source_selection_fractions


class PairedSourceQualityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"selection": {"information_quality": {
            "enabled": True, "detector_set": "Network",
            "fdot_significance_min": 3.0, "fractional_distance_error_max": 0.3,
            "require_unclipped_fisher": True, "require_step_convergence": True,
        }}}
        self.sources = pd.DataFrame({
            "detected_LISA": [True] * 5 + [False],
            "f_gw_dot": [10.] * 6,
            "sigma_fdot_LISA": [1., 1., 5., 1., 1., 1.],
            "sigma_fdot_Network": [1.] * 6,
            "fractional_distance_error_LISA": [.2, .4, .2, .2, np.nan, .01],
            "fractional_distance_error_Network": [.2, .2, .2, .2, 2., .01],
            "fisher_n_clipped_LISA": [0] * 6,
            "fisher_n_clipped_Network": [0, 0, 1, 0, 0, 0],
            "fisher_step_convergence_pass_LISA": [True, True, True, False, True, True],
            "fisher_step_convergence_pass_Network": [True] * 6,
        })

    def test_common_denominator_and_detector_specific_full_cuts(self):
        original = copy.deepcopy(self.cfg)
        result = paired_source_selection_fractions(self.sources, self.cfg)
        rows = result.set_index(["detector_set", "criterion"])
        self.assertTrue((result.n_sources == 5).all())
        self.assertEqual(rows.loc[("LISA", "distance_lt_0.3"), "n_pass"], 3)
        self.assertEqual(rows.loc[("Network", "distance_lt_0.3"), "n_pass"], 4)
        self.assertEqual(rows.loc[("LISA", "all_quality_cuts"), "n_pass"], 1)
        self.assertEqual(rows.loc[("Network", "all_quality_cuts"), "n_pass"], 3)
        self.assertAlmostEqual(rows.loc[("LISA", "distance_lt_0.3"), "fraction_pass"], .6)
        self.assertEqual(self.cfg, original)

    def test_missing_full_quality_inputs_cannot_be_presented_as_passes(self):
        with self.assertRaisesRegex(KeyError, "sigma_fdot_LISA"):
            paired_source_selection_fractions(self.sources.drop(columns="sigma_fdot_LISA"), self.cfg)

    def test_historical_distance_only_snapshot_has_no_full_cut_claim(self):
        sources = self.sources[["detected_LISA", "fractional_distance_error_LISA",
                                "fractional_distance_error_Network"]]
        result = paired_source_selection_fractions(sources)
        self.assertEqual(len(result), 6)
        self.assertNotIn("all_quality_cuts", result.criterion.tolist())


if __name__ == "__main__":
    unittest.main()
