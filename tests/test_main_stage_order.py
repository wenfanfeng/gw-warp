import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from gw_warp_nnods import main


class MainStageOrderTests(unittest.TestCase):
    def test_event_only_pilot_runs_before_selection_pool_exists(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "intrinsic.parquet").touch()
            intrinsic = pd.DataFrame(
                {"source_id": [0], "R_original_kpc": [8.0]}
            )
            cfg = {
                "output_dir": str(output),
                "selection": {
                    "enabled": True,
                    "validation": {"pilot_use_selection": False},
                },
                "nested_sampling": {
                    "models": ["matched_static_warp_flare"],
                },
            }
            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(main, "load_config", return_value=cfg)
                )
                stack.enter_context(
                    patch.object(
                        main.pd,
                        "read_parquet",
                        return_value=intrinsic,
                    )
                )
                stack.enter_context(
                    patch.object(
                        main,
                        "catalogue_cache_is_current",
                        return_value=True,
                    )
                )
                stack.enter_context(
                    patch.object(
                        main,
                        "prepare_intrinsic_catalogue",
                        side_effect=lambda df, _: df,
                    )
                )
                stack.enter_context(
                    patch.object(
                        main,
                        "require_current_fisher_catalogue",
                        return_value=pd.DataFrame({"source_id": [0]}),
                    )
                )
                ensure_pool = stack.enter_context(
                    patch.object(main, "ensure_injection_pool")
                )
                run_models = stack.enter_context(
                    patch.object(main, "run_nested_models")
                )
                main.run("unused.yaml", "nested_pilot")

            ensure_pool.assert_not_called()
            self.assertIsNone(run_models.call_args.args[1])
            pd.testing.assert_frame_equal(
                run_models.call_args.kwargs["parent_population"],
                intrinsic,
            )

    def test_selection_checks_observed_fisher_before_pool(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "intrinsic.parquet").touch()
            intrinsic = pd.DataFrame({"source_id": [0], "R_original_kpc": [8.0]})
            cfg = {
                "output_dir": str(output),
                "selection": {"compute_pool_if_missing": True},
            }
            calls = []

            def require_fisher(path, received_cfg):
                calls.append("observed_fisher")
                return pd.DataFrame({"source_id": [0]})

            def ensure_pool(intrinsic, received_cfg):
                calls.append("selection_pool")
                return pd.DataFrame({"selection_injection_id": [0]})

            with ExitStack() as stack:
                stack.enter_context(patch.object(main, "load_config", return_value=cfg))
                stack.enter_context(
                    patch.object(main.pd, "read_parquet", return_value=intrinsic)
                )
                stack.enter_context(
                    patch.object(main, "catalogue_cache_is_current", return_value=True)
                )
                stack.enter_context(
                    patch.object(
                        main,
                        "prepare_intrinsic_catalogue",
                        side_effect=lambda df, _: df,
                    )
                )
                stack.enter_context(
                    patch.object(
                        main,
                        "require_current_fisher_catalogue",
                        side_effect=require_fisher,
                    )
                )
                stack.enter_context(
                    patch.object(
                        main,
                        "ensure_injection_pool",
                        side_effect=ensure_pool,
                    )
                )
                stack.enter_context(
                    patch.object(main, "run_selection_convergence")
                )
                main.run("unused.yaml", "selection")

            self.assertEqual(calls, ["observed_fisher", "selection_pool"])

    def test_missing_observed_fisher_never_starts_pool(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "intrinsic.parquet").touch()
            intrinsic = pd.DataFrame({"source_id": [0], "R_original_kpc": [8.0]})
            cfg = {
                "output_dir": str(output),
                "selection": {"compute_pool_if_missing": True},
            }

            with ExitStack() as stack:
                stack.enter_context(patch.object(main, "load_config", return_value=cfg))
                stack.enter_context(
                    patch.object(main.pd, "read_parquet", return_value=intrinsic)
                )
                stack.enter_context(
                    patch.object(main, "catalogue_cache_is_current", return_value=True)
                )
                stack.enter_context(
                    patch.object(
                        main,
                        "prepare_intrinsic_catalogue",
                        side_effect=lambda df, _: df,
                    )
                )
                stack.enter_context(
                    patch.object(
                        main,
                        "require_current_fisher_catalogue",
                        side_effect=FileNotFoundError("missing observed Fisher"),
                    )
                )
                ensure_pool = stack.enter_context(
                    patch.object(main, "ensure_injection_pool")
                )
                with self.assertRaisesRegex(FileNotFoundError, "missing observed Fisher"):
                    main.run("unused.yaml", "selection")

            ensure_pool.assert_not_called()


if __name__ == "__main__":
    unittest.main()
