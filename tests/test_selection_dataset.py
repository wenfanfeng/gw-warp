import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from gw_warp_nnods.likelihood import build_likelihood_payload
from gw_warp_nnods.selection import (
    SELECTION_POOL_VERSION,
    SELECTION_RQMC_METHOD,
    SELECTION_SEED_SCHEMA_VERSION,
    selection_coarse_config_fingerprint,
    selection_full_config_fingerprint,
)
from gw_warp_nnods.selection_dataset import (
    SelectionDataset,
    build_selection_dataset_shard,
    finalize_selection_dataset,
    prepare_selection_dataset,
)
from gw_warp_nnods.selection_convergence import run_selection_convergence
from gw_warp_nnods.selection_evidence_decision import (
    _compact_normalization_metadata,
)
from gw_warp_nnods.tdi_gwspace import CARRIER_PHASE_AVERAGE_METHOD


class PartitionedSelectionDatasetTests(unittest.TestCase):
    def _fixture(self, root):
        catalogue_path = root / "parents.csv"
        pd.DataFrame({"source_id": np.arange(8)}).to_csv(
            catalogue_path,
            index=False,
        )
        cfg = {
            "random_seed": 17,
            "catalogue": {
                "format": "table_csv",
                "input_csv": str(catalogue_path),
                "source_name": "selection-dataset-test",
            },
            "selection": {
                "proposal": "case_specific_prior_predictive_defensive_mixture",
                "proposal_mixture": {
                    "components": 64,
                    "defensive_components": 8,
                    "anchor_seed_offset": 424242,
                },
                "information_quality": {"enabled": False},
                "injection_pool_path": str(root / "injection_pool.parquet"),
                "integration": {
                    "method": SELECTION_RQMC_METHOD,
                    "nodes_per_parent": 8,
                    "scrambles": 4,
                },
                "pool_storage": {
                    "enabled": True,
                    "format": "partitioned_parquet_dataset",
                    "parent_shards": 4,
                    "max_concurrent_shards": 2,
                    "parents_per_part": 1,
                    "summary_only": True,
                    "audit_modulus": 5,
                    "audit_remainder": 1,
                },
                "validation": {
                    "strict": True,
                    "parameter_points": 2,
                    "max_loglike_error": 1.0e9,
                    "resolution_audits": {
                        "node_doubling": {
                            "enabled": False,
                            "deferred_nodes_per_parent": 4,
                        },
                        "time_grid": {
                            "enabled": False,
                            "deferred_time_samples": 4,
                        },
                    },
                },
            },
            "nested_sampling": {
                "models": ["matched_static_warp_flare"],
                "model_priors": {
                    "outer_warp_reference_radius_kpc": 20.0,
                    "outer_warp_amplitude_min_kpc": 0.0,
                    "outer_warp_amplitude_max_kpc": 8.0,
                }
            },
            "observing": {
                "n_time_samples": 8,
                "detection_snr_threshold": 7.0,
            },
            "fisher": {"n_time_samples": 8},
        }
        intrinsic = pd.DataFrame(
            {
                "source_id": np.arange(8),
                "age_Gyr": np.arange(1.0, 9.0),
            }
        )
        return cfg, intrinsic

    @staticmethod
    def _evaluated(cfg, parent_start, parent_stop):
        nodes = 8
        scrambles = 4
        nodes_per_scramble = 2
        parent = np.repeat(
            np.arange(parent_start, parent_stop, dtype=np.int64),
            nodes,
        )
        scramble = np.tile(
            np.repeat(np.arange(scrambles, dtype=np.int64), 2),
            parent_stop - parent_start,
        )
        node = np.tile(
            np.arange(nodes_per_scramble, dtype=np.int64),
            (parent_stop - parent_start) * scrambles,
        )
        injection_id = (
            (parent * scrambles + scramble) * nodes_per_scramble + node
        )
        mode = parent % 3
        pdet = np.where(
            mode == 0,
            0.0,
            np.where(mode == 1, 1.0, (node == 0).astype(float)),
        )
        fingerprint = selection_full_config_fingerprint(cfg)
        status = np.where(pdet.astype(bool), "PASSES_SELECTION", "BELOW_SNR")
        return pd.DataFrame(
            {
                "selection_injection_id": injection_id,
                "selection_parent_index": parent,
                "selection_rqmc_scramble": scramble,
                "selection_rqmc_node_within_scramble": node,
                "selection_nodes_per_parent": nodes,
                "selection_scramble_count": scrambles,
                "R_kpc": 6.0 + parent,
                "phi_rad": 0.1 * parent,
                "Z_kpc": np.where(node == 0, -0.2, 0.2),
                "age_Gyr": parent.astype(float) + 1.0,
                "logq_Z": np.zeros(len(parent)),
                "pdet": pdet,
                "pdet_snr": pdet,
                "information_quality_pass": np.ones(len(parent), dtype=bool),
                "selection_status": status,
                "selection_mode": "hard_network_snr_threshold",
                "selection_threshold": 7.0,
                "selection_proposal_version": SELECTION_POOL_VERSION,
                "selection_rqmc_method": SELECTION_RQMC_METHOD,
                "selection_seed_schema_version": (
                    SELECTION_SEED_SCHEMA_VERSION
                ),
                "selection_carrier_phase_average": (
                    CARRIER_PHASE_AVERAGE_METHOD
                ),
                "selection_full_config_fingerprint": fingerprint,
                "selection_time_samples_full": 8,
                "detailed_fisher_diagnostic": injection_id * 0.01,
            }
        )

    @staticmethod
    def _coarse_evaluated(table, cfg):
        out = table.copy()
        out["pdet_time_coarse"] = out["pdet"]
        out["pdet_snr_time_coarse"] = out["pdet_snr"]
        out["information_quality_pass_time_coarse"] = out[
            "information_quality_pass"
        ]
        out["selection_time_samples_coarse"] = int(
            cfg["selection"]["validation"]["coarse_time_samples"]
        )
        out["selection_coarse_config_fingerprint"] = (
            selection_coarse_config_fingerprint(cfg)
        )
        return out

    def test_partitioned_dataset_supports_enabled_resolution_audits(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg, intrinsic = self._fixture(Path(temporary))
            audits = cfg["selection"]["validation"]["resolution_audits"]
            audits["node_doubling"]["enabled"] = True
            audits["time_grid"]["enabled"] = True
            cfg["selection"]["validation"]["coarse_time_samples"] = 4
            prepare_selection_dataset(intrinsic, cfg)
            with patch(
                "gw_warp_nnods.selection_dataset."
                "make_injection_pool_parent_range",
                side_effect=lambda frame, config, start, stop: self._evaluated(
                    config,
                    start,
                    stop,
                ),
            ), patch(
                "gw_warp_nnods.selection_dataset._attach_coarse_validation",
                side_effect=self._coarse_evaluated,
            ):
                for shard in range(4):
                    build_selection_dataset_shard(intrinsic, cfg, shard)
                dataset = finalize_selection_dataset(intrinsic, cfg)

            self.assertEqual(
                dataset.manifest["pdet_columns"],
                ["pdet", "pdet_time_coarse"],
            )
            compact = dataset.compact_likelihood_frame()
            self.assertIn("pdet_time_coarse", compact)
            self.assertIn("selection_coarse_config_fingerprint", compact)
            status = run_selection_convergence(
                dataset,
                pd.DataFrame(index=np.arange(5)),
                cfg,
                Path(temporary) / "enabled_resolution_validation",
            )
            self.assertTrue(status["node_doubling_pass"])
            self.assertTrue(status["time_grid_pass"])

    def test_shards_finalize_without_monolithic_merge_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg, intrinsic = self._fixture(Path(temporary))
            prepare_selection_dataset(intrinsic, cfg)
            with patch(
                "gw_warp_nnods.selection_dataset."
                "make_injection_pool_parent_range",
                side_effect=lambda frame, config, start, stop: self._evaluated(
                    config,
                    start,
                    stop,
                ),
            ):
                for shard in (2, 0, 3, 1):
                    build_selection_dataset_shard(
                        intrinsic,
                        cfg,
                        shard,
                    )
                dataset = finalize_selection_dataset(intrinsic, cfg)

            self.assertIsInstance(dataset, SelectionDataset)
            self.assertEqual(dataset.manifest["row_count"], 64)
            self.assertEqual(len(dataset.manifest["parts"]), 8)
            self.assertFalse(
                Path(cfg["selection"]["injection_pool_path"]).exists()
            )
            self.assertTrue((dataset.root / "_SUCCESS").is_file())
            ids = []
            audit_ids = []
            for part in dataset.manifest["parts"]:
                summary = pd.read_parquet(
                    dataset.root / part["summary"]["path"]
                )
                audit = pd.read_parquet(
                    dataset.root / part["audit"]["path"]
                )
                ids.extend(summary.selection_injection_id.tolist())
                audit_ids.extend(audit.selection_injection_id.tolist())
                self.assertNotIn(
                    "detailed_fisher_diagnostic",
                    summary.columns,
                )
                self.assertIn(
                    "detailed_fisher_diagnostic",
                    audit.columns,
                )
            self.assertEqual(ids, list(range(64)))
            self.assertEqual(audit_ids, sorted(audit_ids))

            with patch(
                "gw_warp_nnods.selection_dataset."
                "make_injection_pool_parent_range",
                side_effect=AssertionError("completed shard was recomputed"),
            ):
                build_selection_dataset_shard(intrinsic, cfg, 2)

    def test_compact_frame_preserves_normalization_and_omits_age_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg, intrinsic = self._fixture(Path(temporary))
            audits = cfg["selection"]["validation"]["resolution_audits"]
            audits["node_doubling"]["enabled"] = True
            audits["time_grid"]["enabled"] = True
            cfg["selection"]["validation"]["coarse_time_samples"] = 4
            prepare_selection_dataset(intrinsic, cfg)
            with patch(
                "gw_warp_nnods.selection_dataset."
                "make_injection_pool_parent_range",
                side_effect=lambda frame, config, start, stop: self._evaluated(
                    config,
                    start,
                    stop,
                ),
            ), patch(
                "gw_warp_nnods.selection_dataset._attach_coarse_validation",
                side_effect=self._coarse_evaluated,
            ):
                for shard in range(4):
                    build_selection_dataset_shard(intrinsic, cfg, shard)
                finalize_selection_dataset(intrinsic, cfg)

            dataset = SelectionDataset.from_config(cfg)
            metadata = _compact_normalization_metadata(dataset)
            self.assertEqual(metadata["selection_n_total"], 64)
            self.assertEqual(
                metadata["selection_base_stable_sum"]["pdet"],
                24.0,
            )
            compact = dataset.compact_likelihood_frame()
            self.assertEqual(len(compact), 16)
            self.assertEqual(compact.attrs["selection_n_total"], 64)
            self.assertEqual(
                compact.attrs["selection_base_stable_sum"]["pdet"],
                24.0,
            )
            self.assertEqual(
                compact.attrs["selection_n_total_by_scramble"],
                {0: 16, 1: 16, 2: 16, 3: 16},
            )
            self.assertNotIn("selection_age_log_mu", compact.attrs)
            self.assertNotIn("selection_age_log_sigma", compact.attrs)

            detected = pd.DataFrame(
                {
                    "R_observed_kpc": [8.0, 9.0],
                    "phi_observed_rad": [0.1, 0.2],
                    "Z_observed_kpc": [0.0, 0.1],
                    "sigma_Z_kpc": [0.2, 0.2],
                    "age_Gyr": [2.0, 6.0],
                }
            )
            payload = build_likelihood_payload(detected, dataset, cfg)
            self.assertEqual(payload.n_inj_total, 64)
            self.assertEqual(len(payload.inj_pdet), 16)
            self.assertEqual(payload.inj_stable_sum, 24.0)
            self.assertFalse(hasattr(payload, "age_log_mu"))
            validation_dir = Path(temporary) / "selection_validation"
            status = run_selection_convergence(
                dataset,
                pd.DataFrame(index=np.arange(5)),
                cfg,
                validation_dir,
            )
            self.assertTrue(status["rqmc_uncertainty_pass"])
            self.assertEqual(
                status["selection_rows_in_radial_domain"],
                64,
            )
            full = pd.concat(
                [
                    pd.read_parquet(
                        dataset.root / part["summary"]["path"]
                    )
                    for part in dataset.manifest["parts"]
                ],
                ignore_index=True,
            )
            full_validation_dir = (
                Path(temporary) / "selection_validation_full"
            )
            full_status = run_selection_convergence(
                full,
                pd.DataFrame(index=np.arange(5)),
                cfg,
                full_validation_dir,
            )
            self.assertAlmostEqual(
                status["max_rqmc_95_halfwidth"],
                full_status["max_rqmc_95_halfwidth"],
                places=13,
            )
            compact_table = pd.read_csv(
                validation_dir / "selection_convergence.csv"
            )
            full_table = pd.read_csv(
                full_validation_dir / "selection_convergence.csv"
            )
            np.testing.assert_allclose(
                compact_table[
                    [
                        "selection_loglike_full",
                        "rqmc_jackknife_se",
                        "rqmc_95_halfwidth",
                    ]
                ].to_numpy(),
                full_table[
                    [
                        "selection_loglike_full",
                        "rqmc_jackknife_se",
                        "rqmc_95_halfwidth",
                    ]
                ].to_numpy(),
                rtol=0.0,
                atol=1.0e-13,
            )

    def test_manifest_records_exact_continuous_parent_ranges(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg, intrinsic = self._fixture(Path(temporary))
            plan = prepare_selection_dataset(intrinsic, cfg)
            self.assertEqual(
                [
                    (item["parent_start"], item["parent_stop"])
                    for item in plan["shards"]
                ],
                [(0, 2), (2, 4), (4, 6), (6, 8)],
            )
            root = next(
                Path(temporary).glob("injection_pool/run=*")
            )
            stored = json.loads(
                (root / "dataset_plan.json").read_text(encoding="utf-8")
            )
            self.assertEqual(stored["expected_rows"], 64)
            self.assertEqual(
                stored["selection_seed_schema_version"],
                SELECTION_SEED_SCHEMA_VERSION,
            )


if __name__ == "__main__":
    unittest.main()
