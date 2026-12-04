import unittest

import pandas as pd

from gw_warp_nnods.quality import information_quality_mask


class InformationQualityTests(unittest.TestCase):
    def test_clipping_and_step_convergence_are_shared_hard_gates(self):
        cfg = {
            "selection": {
                "information_quality": {
                    "enabled": True,
                    "detector_set": "Network",
                    "fdot_significance_min": 3.0,
                    "fractional_distance_error_max": 0.3,
                    "require_unclipped_fisher": True,
                    "require_step_convergence": True,
                }
            }
        }
        catalogue = pd.DataFrame(
            {
                "f_gw_dot": [10.0, 10.0, 10.0],
                "sigma_fdot_Network": [1.0, 1.0, 1.0],
                "fractional_distance_error_Network": [0.2, 0.2, 0.2],
                "fisher_n_clipped_Network": [0, 1, 0],
                "fisher_step_convergence_pass_Network": [True, True, False],
            }
        )
        self.assertEqual(
            information_quality_mask(catalogue, cfg).tolist(),
            [True, False, False],
        )


if __name__ == "__main__":
    unittest.main()
