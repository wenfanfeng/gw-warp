import unittest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gw_warp_nnods.catalogue import resolve_catalogue_source
from gw_warp_nnods.likelihood import (
    LikelihoodPayload,
    native_twisted_components,
    parameter_names,
    z_h_model,
)
from gw_warp_nnods.model_registry import NATIVE_RECOVERY_MODEL, requested_models
from gw_warp_nnods.native_morphology import (
    NATIVE_ANALYSIS_VERSION,
    _height_curve,
    _load_native_analysis_context,
    _native_plot_radial_contract,
    _remove_legacy_native_output_aliases,
    native_input_integrity,
    native_parent_truth,
)
from gw_warp_nnods.native_age_provenance_diagnostics import (
    NATIVE_AGE_PROVENANCE_DIAGNOSTIC_VERSION,
)
from gw_warp_nnods.native_flare_diagnostics import NATIVE_FLARE_DIAGNOSTIC_VERSION
from gw_warp_nnods.native_vertical_mixture_diagnostics import (
    NATIVE_VERTICAL_MIXTURE_DIAGNOSTIC_VERSION,
)
from gw_warp_nnods.utils import load_config


ROOT = Path(__file__).resolve().parents[1]


class NativeMorphologyTests(unittest.TestCase):
    def test_native_model_has_exact_requested_eight_parameters(self):
        self.assertEqual(
            parameter_names(NATIVE_RECOVERY_MODEL),
            ["z0", "A0", "Rw", "beta", "phi0", "k_phi", "h0", "Rf"],
        )
        theta = np.asarray([0.1, 2.0, 8.0, 1.5, 0.2, 0.05, 0.4, 8.0])
        R = np.asarray([7.0, 8.0, 12.0])
        phi = np.asarray([0.3, 0.3, 0.3])
        amplitude, phase, height = native_twisted_components(theta, R)
        self.assertEqual(amplitude[0], 0.0)
        self.assertEqual(amplitude[1], 0.0)
        self.assertGreater(amplitude[2], 0.0)
        np.testing.assert_allclose(phase, theta[4] + theta[5] * (R - 8.178))
        mu, model_height = z_h_model(theta, NATIVE_RECOVERY_MODEL, R, phi)
        np.testing.assert_allclose(mu, theta[0] + amplitude * np.sin(phi - phase))
        np.testing.assert_allclose(model_height, height)

    def test_native_source_is_separate_from_controlled_hypotheses(self):
        cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
        self.assertEqual(len(requested_models(cfg)), 4)
        native = resolve_catalogue_source(cfg, "lisa_f3_native")
        self.assertEqual(requested_models(native), [NATIVE_RECOVERY_MODEL])
        self.assertEqual(native["catalogue"]["spatial_mode"], "preserve_input")
        self.assertIsNone(native["catalogue"]["disk_selection"]["abs_Z_max_kpc"])
        self.assertNotIn("age_bins_Gyr", native["inference"]["coordinate_marginalization"]["parent_prior"])

    def test_payload_schema_contains_no_age_fields(self):
        fields = set(LikelihoodPayload.__dataclass_fields__)
        self.assertNotIn("age", fields)
        self.assertNotIn("inj_age", fields)
        self.assertNotIn("age_log_mu", fields)

    def test_native_truth_uses_original_z_and_integrity_is_exact(self):
        rng = np.random.default_rng(4)
        n = 2400
        R = rng.uniform(7.4, 16.0, n)
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        theta = np.asarray([0.02, 2.0, 8.0, 1.2, -0.1, 0.04, 0.35, 9.0])
        amplitude, phase, height = native_twisted_components(theta, R)
        z = theta[0] + amplitude * np.sin(phi - phase) + rng.logistic(0.0, height / 2.0)
        parent = pd.DataFrame(
            {
                "source_id": np.arange(n),
                "xGx": R * np.cos(phi),
                "yGx": R * np.sin(phi),
                "zGx": z,
                "R_original_kpc": R,
                "phi_rad": phi,
                "Z_original_kpc": z,
            }
        )
        embedded = parent.copy()
        embedded["Z_kpc"] = z
        cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
        native_cfg = resolve_catalogue_source(cfg, "lisa_f3_native")
        truth = native_parent_truth(parent, native_cfg)
        self.assertGreaterEqual(len(truth), 5)
        self.assertTrue((truth["warp_amplitude_kpc"] >= 0.0).all())
        self.assertTrue(native_input_integrity(parent, embedded)["original_Z_preserved_exactly"])
        embedded.loc[0, "Z_kpc"] += 1.0e-6
        self.assertFalse(native_input_integrity(parent, embedded)["original_Z_preserved_exactly"])


def test_native_analysis_context_requires_current_diagnostic_versions(tmp_path):
    flare = tmp_path / "native_flare_diagnostic"
    mixture = tmp_path / "native_vertical_mixture_diagnostic"
    age = tmp_path / "native_age_provenance_diagnostic"
    flare.mkdir()
    mixture.mkdir()
    age.mkdir()
    (flare / "native_flare_diagnostic_status.json").write_text(
        json.dumps({"version": NATIVE_FLARE_DIAGNOSTIC_VERSION}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "sample_role": ["full_parent"],
            "R_kpc": [10.0],
            "scale_height_kpc": [1.0],
        }
    ).to_csv(flare / "native_flare_population_layers.csv", index=False)
    (mixture / "native_vertical_mixture_status.json").write_text(
        json.dumps({"version": NATIVE_VERTICAL_MIXTURE_DIAGNOSTIC_VERSION}),
        encoding="utf-8",
    )
    (age / "native_age_provenance_status.json").write_text(
        json.dumps(
            {
                "version": NATIVE_AGE_PROVENANCE_DIAGNOSTIC_VERSION,
                "gw_age_measurement": False,
                "formal_likelihood_changed": False,
            }
        ),
        encoding="utf-8",
    )
    context = _load_native_analysis_context(tmp_path)
    assert context["complete"]
    assert len(context["population_layers"]) == 1
    assert NATIVE_ANALYSIS_VERSION == "native-effective-morphology-context-v8"

    status_path = age / "native_age_provenance_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["version"] = "obsolete"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    stale = _load_native_analysis_context(tmp_path)
    assert not stale["complete"]
    assert stale["version_mismatches"]


def test_native_effective_height_curve_uses_reference_radius():
    radius = np.asarray([8.178, 18.178])
    height = _height_curve(2.0, 10.0, radius)
    np.testing.assert_allclose(height, [2.0, 2.0 * np.e])


def test_native_plot_contract_uses_one_outer_display_grid_and_reports_fit_domains():
    cfg = load_config(ROOT / "configs" / "publication_cluster.yaml")
    native_cfg = resolve_catalogue_source(cfg, "lisa_f3_native")
    contract = _native_plot_radial_contract(native_cfg)
    assert contract["display_interval_kpc"] == [7.4, 16.0]
    assert contract["formal_likelihood_fit_interval_kpc"] == [0.0, 16.0]
    assert contract["all_figure_curves_share_display_grid"]
    assert not contract["fit_intervals_identical"]


def test_native_analysis_removes_only_obsolete_duplicate_aliases(tmp_path):
    canonical = tmp_path / "native_effective_morphology_comparison.pdf"
    canonical.write_bytes(b"canonical")
    aliases = [
        tmp_path / "native_parent_and_GW_recovery.pdf",
        tmp_path / "native_parameter_marginals.pdf",
        tmp_path / "native_recovery_curves.csv",
    ]
    for path in aliases:
        path.write_bytes(b"legacy duplicate")
    _remove_legacy_native_output_aliases(tmp_path)
    assert canonical.read_bytes() == b"canonical"
    assert all(not path.exists() for path in aliases)
if __name__ == "__main__":
    unittest.main()
