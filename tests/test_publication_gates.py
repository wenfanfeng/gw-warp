import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from gw_warp_nnods.likelihood import LIKELIHOOD_PAYLOAD_VERSION
from gw_warp_nnods.nested import _require_selection_validation
from gw_warp_nnods.paperfigs import _require_current_nested_products
from gw_warp_nnods.model_registry import NATIVE_RECOVERY_MODEL
from gw_warp_nnods.selection import (
    SELECTION_POOL_VERSION,
)
from gw_warp_nnods.selection_support import (
    NATIVE_POSTERIOR_SHAPE_GATE_VERSION,
    SELECTION_EVIDENCE_GATE_VERSION,
)


class PublicationGateTests(unittest.TestCase):
    def test_native_nested_requires_current_posterior_shape_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "selection").mkdir()
            cfg = {
                "output_dir": temporary,
                "publication": {"case": "native"},
                "nested_sampling": {"models": [NATIVE_RECOVERY_MODEL]},
                "selection": {"enabled": True},
            }
            status = {
                "selection_pool_version": SELECTION_POOL_VERSION,
                "selection_config_fingerprint": "current-fingerprint",
                "selection_error_gate_scope": (
                    "native_posterior_weighted_common_mode_removed_recovery_shape"
                ),
                "native_posterior_shape_gate_version": (
                    NATIVE_POSTERIOR_SHAPE_GATE_VERSION
                ),
                "native_posterior_shape_gate_pass": True,
                "absolute_precision_gate_pass": False,
                "all_selection_gates_pass": True,
                "publication_selection_gates_pass": True,
                "validated_models": [NATIVE_RECOVERY_MODEL],
            }
            path = root / "selection" / "selection_convergence.json"
            path.write_text(json.dumps(status), encoding="utf-8")
            with patch(
                "gw_warp_nnods.nested.selection_config_fingerprint",
                return_value="current-fingerprint",
            ):
                loaded = _require_selection_validation(cfg)
            self.assertTrue(loaded["native_posterior_shape_gate_pass"])
            self.assertFalse(loaded["absolute_precision_gate_pass"])

            status["native_posterior_shape_gate_version"] = "obsolete"
            path.write_text(json.dumps(status), encoding="utf-8")
            with patch(
                "gw_warp_nnods.nested.selection_config_fingerprint",
                return_value="current-fingerprint",
            ), self.assertRaisesRegex(ValueError, "posterior-shape"):
                _require_selection_validation(cfg)

    def test_legacy_gauss_hermite_nested_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            nested = Path(temporary)
            (nested / "nested_summary_matched_static_warp_flare.json").write_text(
                json.dumps(
                    {
                        "likelihood_payload_version": LIKELIHOOD_PAYLOAD_VERSION,
                        "coordinate_marginalization_method": (
                            "tensor_Gauss-Hermite_full_lnD_theta_phi_to_R_phi_Z_order=4"
                        ),
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame({"model": ["flat"]}).to_csv(nested / "evidence_table.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Legacy Gauss-Hermite"):
                _require_current_nested_products(nested, "matched_static_warp_flare")

    def test_nested_preparation_requires_selection_convergence(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = {
                "output_dir": temporary,
                "selection": {"enabled": True},
            }
            with self.assertRaisesRegex(FileNotFoundError, "selection_convergence.json"):
                _require_selection_validation(cfg)

    def test_cross_model_decision_gate_can_authorize_without_absolute_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "selection").mkdir()
            models = [
                "flat",
                "matched_flare_only",
                "matched_warp_only",
                "matched_static_warp_flare",
            ]
            cfg = {
                "output_dir": temporary,
                "publication": {"case": "controlled"},
                "nested_sampling": {"models": models},
                "selection": {"enabled": True},
            }
            status = {
                "selection_pool_version": SELECTION_POOL_VERSION,
                "selection_config_fingerprint": "current-fingerprint",
                "selection_error_gate_scope": (
                    "posterior_weighted_pairwise_log_evidence_differences"
                ),
                "selection_evidence_gate_version": (
                    SELECTION_EVIDENCE_GATE_VERSION
                ),
                "absolute_precision_gate_pass": False,
                "model_selection_decision_gate_pass": True,
                "all_selection_gates_pass": False,
                "publication_selection_gates_pass": True,
                "cross_model_evidence_authorized": True,
                "validated_models": models,
            }
            (root / "selection" / "selection_convergence.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            with patch(
                "gw_warp_nnods.nested.selection_config_fingerprint",
                return_value="current-fingerprint",
            ):
                loaded = _require_selection_validation(cfg)
            self.assertFalse(loaded["absolute_precision_gate_pass"])
            self.assertTrue(loaded["model_selection_decision_gate_pass"])

if __name__ == "__main__":
    unittest.main()
