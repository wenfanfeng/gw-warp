import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from gw_warp_nnods import main as pipeline
from gw_warp_nnods.catalogue import (
    __CATALOGUE_PATCH_VERSION__,
    catalogue_input_fingerprint,
    embedding_config_fingerprint,
    embed_catalogue,
    resolve_catalogue_source,
)
from gw_warp_nnods.coordinates import sun_position_from_config
from gw_warp_nnods.fisher import (
    CARTESIAN_COVARIANCE_COLUMNS,
    GALACTOCENTRIC_COVARIANCE_COLUMNS,
    OBSERVATIONAL_COVARIANCE_COLUMNS,
    __FISHER_PATCH_VERSION__,
    fisher_config_fingerprint,
    require_measurement_likelihood_fisher_config,
)
from gw_warp_nnods.likelihood import LIKELIHOOD_PAYLOAD_VERSION, LikelihoodPayload, likelihood_config_fingerprint, load_likelihood_payload, save_likelihood_payload, parameter_names
from gw_warp_nnods.model_registry import NATIVE_M3_MODEL, NATIVE_RECOVERY_MODEL, requested_models
from gw_warp_nnods.native_model_comparison import make_native_model_comparison
from gw_warp_nnods.native_m3_analysis import _descriptive_curves, _population_layers, make_native_m3_analysis
from gw_warp_nnods.native_reuse import (
    _native_contract,
    bundle_footprint,
    check_m3_config,
    configure_m3,
    export_bundle,
    frozen_native_payload,
    inventory,
    native_embedding_cache_is_current,
    native_m3_submission_settings,
    require_native_input_caches,
    sha256,
    verify_bundle,
)
from gw_warp_nnods.nested import __NESTED_PATCH_VERSION__, _payload_sha256, _require_selection_validation, prepare_nested_payload, require_prepared_nested_payload
from gw_warp_nnods.selection import (
    SELECTION_POOL_VERSION,
    SELECTION_SEED_SCHEMA_VERSION,
    selection_coarse_config_fingerprint,
    selection_config_fingerprint,
    selection_full_config_fingerprint,
)
from gw_warp_nnods.selection_convergence import _native_posterior_shape_gate_metrics
from gw_warp_nnods.selection_dataset import (
    SELECTION_DATASET_VERSION,
    _implementation_fingerprint,
    _selection_run_root,
)
from gw_warp_nnods.selection_support import NATIVE_POSTERIOR_SHAPE_GATE_VERSION
from gw_warp_nnods.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def _fake_completed(directory, model, count=1):
    directory.mkdir(parents=True, exist_ok=True)
    median = ([-0.02, 1.1, 7.7, 0.9, 0.65, 0.04, 2.3, 7.1]
              if model == NATIVE_RECOVERY_MODEL else [-0.02, 0.6, 1.2, 1.0, 7.7, 0.65])
    rng = np.random.default_rng(21)
    draws = np.asarray(median) + rng.normal(0, 0.01, (100, len(median)))
    tab = pd.DataFrame(draws, columns=parameter_names(model))
    for i in range(len(median)):
        tab[f"theta{i}"] = draws[:, i]
    tab["logwt"] = 0.0
    tab["logl"] = -1.0
    tab.to_csv(directory / f"nested_samples_{model}.csv", index=False)
    pd.DataFrame({"parameter": parameter_names(model), "q50": median}).to_csv(directory / f"posterior_summary_{model}.csv", index=False)
    summary = {
        "model": model, "inference_case": "native", "scientific_valid": True,
        "selection_used_in_likelihood": True, "pilot_run": False,
        "nested_patch_version": __NESTED_PATCH_VERSION__,
        "likelihood_payload_version": LIKELIHOOD_PAYLOAD_VERSION,
        "nested_run_signature": "fixture-signature",
        "resolved_source_count_after_quality": count,
        "posterior_parameters": {name: {"q2p5": value - 0.02, "q16": value - 0.01, "q50": value, "q84": value + 0.01, "q97p5": value + 0.02} for name, value in zip(parameter_names(model), median)},
    }
    (directory / f"nested_summary_{model}.json").write_text(json.dumps(summary))
    (directory / "nested_run_manifest.json").write_text(json.dumps({
        "inference_case": "native", "models": [model],
        "model_run_signatures": {model: "fixture-signature"},
    }))


def _fixture(tmp_path, source_count=1):
    cfg = resolve_catalogue_source(load_config(ROOT / "configs/publication_cluster.yaml"), "lisa_f3_native")
    cfg["catalogue"].pop("sources", None)
    raw = tmp_path / "original_raw"
    raw.mkdir()
    # The transfer checks hash the raw bytes, never reopen HDFs to recompute
    # science. A tiny placeholder collection exercises that path independence.
    (raw / "LISA_f3_fixture_FZ_fiducial_0.hdf").write_bytes(b"raw fixture data")
    cfg["catalogue"]["input_directory"] = str(raw)
    cfg["catalogue"]["expected_segment_count"] = 1
    out = tmp_path / "original_native"
    out.mkdir()
    cfg["output_dir"] = str(out)
    cfg["selection"]["injection_pool_path"] = str(out / "selection/injection_pool.parquet")
    cfg["selection"]["validation"]["pilot_nested_dir"] = str(out / "pilot")
    source_fp = catalogue_input_fingerprint(cfg)
    rng = np.random.default_rng(18)
    radius = np.linspace(7.5, 15.8, source_count) if source_count > 1 else np.asarray([8.0])
    phi = rng.uniform(0, 2 * np.pi, source_count)
    height = 0.1 + 0.04 * np.maximum(radius - 7.7, 0)
    z = 0.04 * np.maximum(radius - 7.7, 0) ** 1.2 * np.sin(phi - 0.5) + rng.logistic(0, height / 2)
    base = pd.DataFrame({"source_id": np.arange(source_count), "R_original_kpc": radius,
                         "phi_rad": phi, "Z_original_kpc": z, "xGx": radius * np.cos(phi), "yGx": radius * np.sin(phi), "zGx": z,
                         "f_gw": 0.002, "mass_1": 0.6, "mass_2": 0.4,
                         "f_gw_dot": 1.0, "catalogue_source_fingerprint": source_fp,
                         "catalogue_loader_version": __CATALOGUE_PATCH_VERSION__})
    base.to_parquet(out / "intrinsic.parquet", index=False)
    # Exercise the real producer: native embedding writes native labels into
    # its fingerprint, not the configured controlled-injection defaults.
    embedded = embed_catalogue(base, cfg)
    embedded.to_parquet(out / "embedded.parquet", index=False)
    fisher = embedded.copy()
    columns = {*GALACTOCENTRIC_COVARIANCE_COLUMNS, *CARTESIAN_COVARIANCE_COLUMNS, *OBSERVATIONAL_COVARIANCE_COLUMNS,
               "R_true_kpc", "phi_true_rad", "Z_true_kpc", "R_observed_kpc", "phi_observed_rad", "Z_observed_kpc", "ln_distance_observed", "theta_observed_rad", "phi_ecl_observed_rad"}
    fisher = pd.concat([fisher, pd.DataFrame({name: np.full(source_count, 0.01) for name in columns if name not in fisher})], axis=1)
    fisher["R_true_kpc"] = radius
    fisher["phi_true_rad"] = phi
    fisher["Z_true_kpc"] = z
    fisher["fisher_parameters"] = ",".join(cfg["fisher"]["parameters"])
    fisher["fisher_config_fingerprint"] = fisher_config_fingerprint(cfg)
    fisher["fisher_schema_version"] = __FISHER_PATCH_VERSION__
    fisher["position_covariance_valid"] = True
    for name in ("galactocentric_covariance_valid", "cartesian_covariance_valid", "observational_covariance_valid"):
        fisher[name] = True
    contract = require_measurement_likelihood_fisher_config(cfg)
    additions = {}
    numeric = ("sigma_fdot", "fractional_chirp_mass_error", "fractional_distance_error", "formal_fisher_distance_uncertainty", "delta_omega_sr", "delta_omega_deg2", "cov_lnD_lnD", "cov_lnD_theta", "cov_lnD_phi", "cov_theta_theta", "cov_theta_phi", "cov_phi_phi")
    flags = ("chirp_mass_measurement_informative", "distance_measurement_informative", "fisher_gamma_c_identity_pass", "fisher_step_convergence_pass", "distance_inference_valid", "distance_relation_consistent")
    for detector in cfg["fisher"]["detectors_to_compute"]:
        additions.update({f"{name}_{detector}": [0.01] for name in numeric})
        additions.update({f"{name}_{detector}": [True] for name in flags})
        additions.update({f"fisher_n_clipped_{detector}": [0], f"distance_uncertainty_regime_{detector}": ["informative"],
                          f"fisher_prior_precision_scale_{detector}": [0.0], f"fisher_covariance_semantics_{detector}": ["measurement_likelihood"],
                          f"fisher_information_source_{detector}": [contract["information_source"]]})
    for name, value in zip(("sun_X_kpc", "sun_Y_kpc", "sun_Z_kpc"), sun_position_from_config(cfg)):
        additions[name] = [value]
    fisher = pd.concat([fisher, pd.DataFrame({name: value * source_count for name, value in additions.items()})], axis=1)
    fisher.to_parquet(out / "detected_with_errors.parquet", index=False)
    dataset = _selection_run_root(cfg)
    shard = dataset / "shard=000"
    shard.mkdir(parents=True)
    records = {}
    for kind in ("summary", "audit"):
        path = shard / f"part-000.{kind}.parquet"
        pd.DataFrame({"selection_injection_id": [0], "pdet": [1.0]}).to_parquet(path, index=False)
        records[kind] = {"path": path.relative_to(dataset).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
    manifest = {
        "dataset_version": SELECTION_DATASET_VERSION,
        "selection_pool_version": SELECTION_POOL_VERSION,
        "selection_seed_schema_version": SELECTION_SEED_SCHEMA_VERSION,
        "selection_implementation_fingerprint": _implementation_fingerprint(),
        "selection_full_config_fingerprint": selection_full_config_fingerprint(cfg),
        "selection_coarse_config_fingerprint": selection_coarse_config_fingerprint(cfg),
        "catalogue_source_fingerprint": source_fp,
        "catalogue_loader_version": __CATALOGUE_PATCH_VERSION__,
        "root": str(dataset), "parts": [records],
    }
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    (dataset / "_SUCCESS").write_text(sha256(dataset / "manifest.json") + "\n")
    (dataset / "dataset_plan.json").write_text(json.dumps({"old_path_is_provenance": str(dataset)}))
    pilot = out / "pilot"
    pilot.mkdir()
    (pilot / f"selection_support_{NATIVE_RECOVERY_MODEL}.csv").write_text("theta0\n0\n")
    (pilot / f"selection_support_{NATIVE_RECOVERY_MODEL}.json").write_text("{}")
    status = _shape_status(cfg, NATIVE_RECOVERY_MODEL)
    (out / "selection/selection_convergence.json").write_text(json.dumps(status))
    _fake_completed(out / "nested", NATIVE_RECOVERY_MODEL, count=source_count)
    payload = LikelihoodPayload(
        R=radius, phi=phi, Z=z, sigma_Z=np.full(source_count, 0.01),
        coordinate_R_samples=np.column_stack((radius, radius + 0.01)), coordinate_phi_samples=np.column_stack((phi, phi + 0.01)),
        coordinate_Z_samples=np.column_stack((z, z + 0.01)), coordinate_log_weights=np.log(np.asarray([0.5, 0.5])),
        inj_R=np.full(4, 8.0), inj_phi=np.zeros(4), inj_Z=np.zeros(4), inj_logq_Z=np.zeros(4), inj_pdet=np.asarray([1., 0., 1., 0.]),
        inj_parent_index=np.zeros(4, dtype=np.int64), inj_scramble_index=np.asarray([0, 0, 1, 1]), n_inj_total=4,
        coordinate_covariance_semantics="measurement_likelihood", config_fingerprint=likelihood_config_fingerprint(cfg),
    )
    save_likelihood_payload(payload, out / "nested/likelihood_payload.npz")
    nested_manifest_path = out / "nested/nested_run_manifest.json"
    nested_manifest = json.loads(nested_manifest_path.read_text())
    nested_manifest.update(payload_sha256=_payload_sha256(payload), likelihood_config_fingerprint=payload.config_fingerprint)
    nested_manifest_path.write_text(json.dumps(nested_manifest))
    return cfg


def _shape_status(cfg, model):
    return {"selection_pool_version": SELECTION_POOL_VERSION,
            "selection_config_fingerprint": selection_config_fingerprint(cfg),
            "selection_error_gate_scope": "native_posterior_weighted_common_mode_removed_recovery_shape",
            "native_posterior_shape_gate_version": NATIVE_POSTERIOR_SHAPE_GATE_VERSION,
            "native_posterior_shape_gate_pass": True, "all_selection_gates_pass": True,
            "publication_selection_gates_pass": True, "validated_models": [model]}


def test_bundle_footprint_reads_sizes_only_without_loading_arrays_or_granting_gates(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    before = {path: sha256(path) for path in bundle.rglob("*") if path.is_file()}
    with patch("pandas.read_parquet", side_effect=AssertionError("No data-frame loading")), patch("numpy.load", side_effect=AssertionError("No array loading")):
        result = bundle_footprint(bundle)
    assert result["logical_bytes"] == sum(path.stat().st_size for path in before)
    assert result["file_count"] == len(before)
    assert result["payload_npz_uncompressed_member_bytes"] > 0
    assert "raw_catalogue" in result["group_bytes"]
    assert "selection_dataset" in result["group_bytes"]
    assert not result["numerical_arrays_loaded"]
    assert not result["checksums_verified"]
    assert not result["scientific_authorization_granted"]
    assert not result["peak_RAM_estimated"]
    assert {path: sha256(path) for path in before} == before


def test_bundle_footprint_rejects_unindexed_payload(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    receipt_path = bundle / "transfer_manifest.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["files"] = [row for row in receipt["files"] if row["path"] != "products/native8/nested/likelihood_payload.npz"]
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="omits the likelihood payload"):
        bundle_footprint(bundle)


def test_native_registry_keeps_8d_default_and_isolates_m3():
    cfg = load_config(ROOT / "configs/publication_cluster.yaml")
    eight = resolve_catalogue_source(cfg, "lisa_f3_native")
    six = resolve_catalogue_source(cfg, "lisa_f3_native_m3")
    assert requested_models(eight) == [NATIVE_RECOVERY_MODEL]
    assert requested_models(six) == [NATIVE_M3_MODEL]
    assert eight["output_dir"] != six["output_dir"]
    assert eight["selection"]["injection_pool_path"] == six["selection"]["injection_pool_path"]
    assert six["catalogue"]["disk_selection"]["abs_Z_max_kpc"] is None
    assert six["selection"]["validation"]["pilot_use_selection"]
    assert not six["selection"]["compute_pool_if_missing"]
    six["nested_sampling"]["models"] = [NATIVE_RECOVERY_MODEL, NATIVE_M3_MODEL]
    with pytest.raises(ValueError, match="separate directories"):
        requested_models(six)


def test_real_native_embedding_fingerprint_is_verified_without_restamping(tmp_path):
    cfg = _fixture(tmp_path, source_count=240)
    root = Path(cfg["output_dir"])
    intrinsic_path, embedded_path = root / "intrinsic.parquet", root / "embedded.parquet"
    before = {path: sha256(path) for path in (intrinsic_path, embedded_path)}
    intrinsic, embedded = pd.read_parquet(intrinsic_path), pd.read_parquet(embedded_path)
    expected = embedding_config_fingerprint(
        cfg, "native_input_nonparametric_midplane", "native_input_nonparametric_scale"
    )
    assert expected != embedding_config_fingerprint(cfg)
    assert set(embedded.embedding_config_fingerprint) == {expected}
    assert native_embedding_cache_is_current(embedded, cfg)
    require_native_input_caches(intrinsic, embedded, cfg)
    np.testing.assert_array_equal(embedded.Z_kpc, intrinsic.zGx)
    assert {path: sha256(path) for path in before} == before


def test_native_cache_fix_still_rejects_stale_or_controlled_fingerprints(tmp_path):
    cfg = _fixture(tmp_path)
    root = Path(cfg["output_dir"])
    intrinsic = pd.read_parquet(root / "intrinsic.parquet")
    embedded = pd.read_parquet(root / "embedded.parquet")
    wrong = embedded.copy()
    wrong["embedding_config_fingerprint"] = embedding_config_fingerprint(cfg)
    assert not native_embedding_cache_is_current(wrong, cfg)
    with pytest.raises(ValueError, match='"embedded_cache_current": false'):
        require_native_input_caches(intrinsic, wrong, cfg)
    wrong = intrinsic.copy()
    wrong["catalogue_source_fingerprint"] = "stale-raw-catalogue"
    with pytest.raises(ValueError, match='"intrinsic_cache_current": false'):
        require_native_input_caches(wrong, embedded, cfg)
    wrong = embedded.drop(columns="embedding_schema_version")
    assert not native_embedding_cache_is_current(wrong, cfg)
    changed = copy.deepcopy(cfg)
    changed["spatial_model"]["sun_position_kpc"][0] += 0.1
    assert not native_embedding_cache_is_current(embedded, changed)
    changed = copy.deepcopy(cfg)
    changed["catalogue"]["spatial_mode"] = "vertical_transform"
    assert not native_embedding_cache_is_current(embedded, changed)


def test_failed_native_inventory_never_creates_a_bundle_or_rewrites_inputs(tmp_path):
    cfg = _fixture(tmp_path)
    root = Path(cfg["output_dir"])
    path = root / "embedded.parquet"
    embedded = pd.read_parquet(path)
    embedded["embedding_config_fingerprint"] = "not-a-valid-embedding"
    embedded.to_parquet(path, index=False)
    before = {path: sha256(path) for path in root.rglob("*") if path.is_file()}
    bundle = tmp_path / "must_not_be_created"
    with pytest.raises(ValueError, match="provenance mismatch"):
        export_bundle(cfg, bundle)
    assert not bundle.exists()
    assert {path: sha256(path) for path in before} == before


def test_export_relocate_configure_and_compare_without_recomputation(tmp_path):
    cfg = _fixture(tmp_path)
    original = Path(cfg["output_dir"])
    before = {path: sha256(path) for path in original.rglob("*") if path.is_file()}
    pairs, _ = inventory(cfg)
    assert not any(path.suffix == ".save" for path, _ in pairs)
    bundle = tmp_path / "bundle_on_old_machine"
    receipt = export_bundle(cfg, bundle)
    assert not receipt["checkpoints_included"]
    target = tmp_path / "new_cluster/bundle"
    target.parent.mkdir()
    shutil.move(str(bundle), target)
    original_raw = Path(cfg["catalogue"]["input_directory"])
    # Remove the old raw location so relocation cannot silently read it.
    original_raw.rename(tmp_path / "raw_no_longer_at_original_path")
    new_cfg = configure_m3(target, tmp_path / "new_cluster/m3.yaml", tmp_path / "new_cluster/output", workers=16)
    assert check_m3_config(new_cfg, full=True)["reuse_preflight_pass"]
    assert new_cfg["nested_sampling"]["parallel"]["workers"] == 16
    assert new_cfg["nested_sampling"]["nlive"] == 800
    assert new_cfg["nested_sampling"]["dlogz"] == 0.2
    assert new_cfg["selection"]["validation"]["pilot_sampler"]["maxbatch"] == 0
    assert _native_contract(new_cfg) == receipt["native_contract"]
    frozen, payload_receipt = frozen_native_payload(new_cfg)
    previous = load_likelihood_payload(target / "products/native8/nested/likelihood_payload.npz")
    assert frozen.config_fingerprint == likelihood_config_fingerprint(new_cfg)
    assert frozen.config_fingerprint != previous.config_fingerprint
    np.testing.assert_array_equal(frozen.coordinate_R_samples, previous.coordinate_R_samples)
    np.testing.assert_array_equal(frozen.coordinate_log_weights, previous.coordinate_log_weights)
    np.testing.assert_array_equal(frozen.inj_logq_Z, previous.inj_logq_Z)
    assert payload_receipt["all_numerical_arrays_reused_without_changes"]
    assert {path: sha256(path) for path in before} == before
    with pytest.raises(FileExistsError):
        configure_m3(target, tmp_path / "new_cluster/m3.yaml", tmp_path / "new_cluster/output")
    output = Path(new_cfg["output_dir"])
    _fake_completed(output / "nested", NATIVE_M3_MODEL)
    new_manifest_path = output / "nested/nested_run_manifest.json"
    new_manifest = json.loads(new_manifest_path.read_text())
    new_manifest["native_frozen_payload_reuse"] = payload_receipt
    new_manifest_path.write_text(json.dumps(new_manifest))
    (output / "selection").mkdir()
    (output / "selection/selection_convergence.json").write_text(json.dumps(_shape_status(new_cfg, NATIVE_M3_MODEL)))
    result = make_native_model_comparison(new_cfg)
    assert not result["bayes_factors_reported"]
    assert not result["native8_reference_recomputed"]
    assert result["same_native_catalogue"]
    products = output / "native_M3_comparison"
    assert (products / "native_M3_vs_8D_morphology.pdf").stat().st_size > 1000
    assert (products / "native_M3_posterior_marginals.pdf").stat().st_size > 1000
    curves = pd.read_csv(products / "native_M3_vs_8D_curves.csv")
    assert np.ptp(curves.native_M3_phase_median) < 1e-12
    assert np.ptp(curves.native8_phase_median) > 0.01
    assert not list(output.rglob("*bayes*"))


def test_changed_science_missing_parts_and_corruption_fail_closed(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    new_cfg = configure_m3(bundle, tmp_path / "m3.yaml", tmp_path / "output")
    changed = copy.deepcopy(new_cfg)
    changed["selection"]["information_quality"]["fractional_distance_error_max"] = 0.5
    with pytest.raises(ValueError, match="science settings"):
        check_m3_config(changed)
    changed = copy.deepcopy(new_cfg)
    changed["observing"]["n_time_samples"] = 2048
    with pytest.raises(ValueError, match="science settings"):
        check_m3_config(changed)
    part = next(bundle.rglob("*.summary.parquet"))
    data = part.read_bytes()
    part.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        verify_bundle(bundle, full=True)
    part.write_bytes(data)
    part.unlink()
    with pytest.raises(ValueError, match="Missing"):
        verify_bundle(bundle)


def test_standalone_m3_repeats_native_products_without_8d_posterior_or_bayes_factors(tmp_path):
    cfg = _fixture(tmp_path, source_count=1800)
    original_root = Path(cfg["output_dir"])
    old_hashes = {path: sha256(path) for path in original_root.rglob("*") if path.is_file()}
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    config_path = tmp_path / "m3.yaml"
    new_cfg = configure_m3(bundle, config_path, tmp_path / "m3_output")
    root = Path(new_cfg["output_dir"])
    _fake_completed(root / "nested", NATIVE_M3_MODEL, count=1800)
    _, receipt = frozen_native_payload(new_cfg)
    manifest_path = root / "nested/nested_run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["native_frozen_payload_reuse"] = receipt
    manifest_path.write_text(json.dumps(manifest))
    (root / "selection").mkdir()
    (root / "selection/selection_convergence.json").write_text(json.dumps(_shape_status(new_cfg, NATIVE_M3_MODEL)))
    # Default CLI stage must dispatch directly to standalone 6D analysis,
    # without any upstream/cache writing or the old comparison-figure job.
    with patch.object(pipeline, "load_catalogue_from_config") as raw, \
         patch("gw_warp_nnods.native_model_comparison.make_native_model_comparison") as compare:
        result = pipeline.run(config_path, "native_analysis")
        raw.assert_not_called()
        compare.assert_not_called()
    assert result["model_dimension"] == 6
    assert result["standalone_model_analysis"]
    assert result["native_input_integrity_pass"]
    assert result["counts"]["quality_selected_in_formal_domain"] == 1800
    assert not result["native8_posterior_used_in_figures"]
    assert not result["native8_model_dependent_flare_reference_reused"]
    assert result["effective_vertical_reference"] is None
    assert not result["evidence_comparison_performed"]
    output = root / "native_analysis"
    for name in ("native_effective_morphology_comparison.pdf", "native_effective_parameter_marginals.pdf"):
        assert (output / name).stat().st_size > 1000
    parameters = pd.read_csv(output / "native_posterior_parameter_summary.csv")
    assert parameters.parameter.tolist() == parameter_names(NATIVE_M3_MODEL)
    assert not any(name in parameters.parameter.tolist() for name in ("k_phi", "h0", "Rf"))
    curves = pd.read_csv(output / "native_effective_morphology_curves.csv")
    assert np.ptp(curves.posterior_phase_median) < 1e-12
    assert curves.R_kpc.min() == 7.4
    assert curves.R_kpc.max() < 16
    assert (curves.posterior_height_q2p5 <= curves.posterior_height_median).all()
    assert (curves.posterior_height_median <= curves.posterior_height_q97p5).all()
    layers = pd.read_csv(output / "native_population_layers.csv")
    assert set(layers.sample_role) == {"full_parent", "snr_detected_truth", "quality_selected_truth"}
    assert not (root / "native_M3_comparison").exists()
    assert not list(root.rglob("*bayes*"))
    assert {path: sha256(path) for path in old_hashes} == old_hashes
    with patch("gw_warp_nnods.native_m3_analysis._require_selection_validation", side_effect=ValueError("M3 gate fails")):
        with pytest.raises(ValueError, match="M3 gate fails"):
            make_native_m3_analysis(new_cfg)


def test_native_m3_descriptive_layers_use_original_positions_and_exact_quality_mask(tmp_path):
    cfg = _fixture(tmp_path, source_count=1800)
    root = Path(cfg["output_dir"])
    parent = pd.read_parquet(root / "intrinsic.parquet")
    detected = pd.read_parquet(root / "detected_with_errors.parquet")
    detected.loc[::2, "fractional_distance_error_Network"] = 0.5
    detected["Z_observed_kpc"] = 99.0
    layers, counts = _population_layers(parent, detected, cfg)
    assert counts["quality_selected_in_formal_domain"] == 900
    assert counts["snr_detected_in_formal_domain"] == 1800
    assert layers.scale_height_kpc.max() < 2.0
    parent_bins = layers.loc[layers.sample_role == "full_parent"]
    descriptive = _descriptive_curves(parent_bins, np.asarray([7.4, 10., 15.99]), 0.5)
    assert np.isnan(descriptive["amplitude"][[0, 2]]).all()
    assert np.isfinite(descriptive["amplitude"][1])
    detected.loc[0, "source_id"] = -1
    with pytest.raises(ValueError, match="match every"):
        _population_layers(parent, detected, cfg)


def test_payload_reuse_is_array_identical_but_requires_new_m3_authorization(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    new_cfg = configure_m3(bundle, tmp_path / "m3.yaml", tmp_path / "output")
    root = Path(new_cfg["output_dir"])
    # A copied native8 status is deliberately not supplied. Formal prepare
    # must fail before entering the frozen-payload loader.
    with patch("gw_warp_nnods.native_reuse.frozen_native_payload") as frozen:
        with pytest.raises(FileNotFoundError, match="selection_convergence"):
            prepare_nested_payload(None, None, new_cfg, root / "nested")
        frozen.assert_not_called()
    pilot = root / "nested_pilot_selection_aware"
    with patch("gw_warp_nnods.nested.build_or_load_likelihood_payload") as rebuild:
        prepare_nested_payload(None, None, new_cfg, pilot, pilot=True)
        rebuild.assert_not_called()
    assert require_prepared_nested_payload(new_cfg, pilot, pilot=True).has_selection
    (root / "selection").mkdir()
    (root / "selection/selection_convergence.json").write_text(json.dumps(_shape_status(new_cfg, NATIVE_M3_MODEL)))
    with patch("gw_warp_nnods.nested.build_or_load_likelihood_payload") as rebuild:
        prepare_nested_payload(None, None, new_cfg, root / "nested")
        rebuild.assert_not_called()
    payload = require_prepared_nested_payload(new_cfg, root / "nested")
    original = load_likelihood_payload(bundle / "products/native8/nested/likelihood_payload.npz")
    for name in ("coordinate_R_samples", "coordinate_phi_samples", "coordinate_Z_samples", "coordinate_log_weights", "inj_R", "inj_phi", "inj_Z", "inj_logq_Z", "inj_pdet"):
        np.testing.assert_array_equal(getattr(payload, name), getattr(original, name))
    manifest = json.loads((root / "nested/nested_run_manifest.json").read_text())
    assert manifest["native_frozen_payload_reuse"]["all_numerical_arrays_reused_without_changes"]
    assert not manifest["native_frozen_payload_reuse"]["m3_selection_gate_inherited"]
    assert "outer_warp_reference_radius_kpc" in manifest["model_prior_contract"]
    assert not (root / "nested/strict_2x2_closure_audit.json").exists()


def test_m3_cannot_inherit_native8_selection_gate(tmp_path):
    cfg = _fixture(tmp_path)
    cfg["nested_sampling"]["models"] = [NATIVE_M3_MODEL]
    # Force the fingerprint to match: model identity must still prevent reuse.
    status = _shape_status(cfg, NATIVE_RECOVERY_MODEL)
    (Path(cfg["output_dir"]) / "selection/selection_convergence.json").write_text(json.dumps(status))
    with pytest.raises(ValueError, match="cannot authorize"):
        _require_selection_validation(cfg)
    status["validated_models"] = [NATIVE_M3_MODEL]
    (Path(cfg["output_dir"]) / "selection/selection_convergence.json").write_text(json.dumps(status))
    assert _require_selection_validation(cfg)["native_posterior_shape_gate_pass"]
    status["native_posterior_shape_gate_pass"] = False
    (Path(cfg["output_dir"]) / "selection/selection_convergence.json").write_text(json.dumps(status))
    with pytest.raises(ValueError, match="posterior-shape"):
        _require_selection_validation(cfg)


def test_six_dimensional_shape_gate_retains_the_same_numeric_thresholds():
    table = pd.DataFrame({"model": [NATIVE_M3_MODEL] * 4, "point_index": range(4), "support_role": ["evidence_quadrature"] * 4,
                          "quadrature_mass": [0.25] * 4, "pilot_selection_used_in_likelihood": [True] * 4,
                          "selection_loglike_full": [0.0] * 4, "selection_loglike_low": [8.0, 8.0, 8.0, 8.0],
                          "selection_loglike_high": [6.0] * 4, "selection_loglike_time_coarse": [9.0, 9.0, 9.0, 9.5]})
    result = _native_posterior_shape_gate_metrics(table, np.zeros((4, 24)), 2.0, resolution_tolerance=0.2, time_grid_tolerance=0.25, rqmc_tolerance=0.23)
    assert result["node_doubling_pass"]
    assert result["rqmc_uncertainty_pass"]
    assert not result["time_grid_pass"]  # The 0.375 shape error is not waived.


def test_reuse_only_main_forbids_expensive_stages_before_reading_inputs():
    cfg = {"publication": {"case": "native"}, "native_comparison": {"reuse_only": True}}
    for stage in ("embed", "snr", "fisher", "selection_prepare", "selection_shard", "selection_finalize", "selection"):
        with patch.object(pipeline, "load_config", return_value=cfg), patch.object(pipeline, "load_catalogue_from_config") as raw:
            with pytest.raises(ValueError, match="forbids"):
                pipeline.run("unused.yaml", stage)
            raw.assert_not_called()


def test_main_never_rewrites_an_immutable_linked_native_cache(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    path = tmp_path / "m3.yaml"
    new_cfg = configure_m3(bundle, path, tmp_path / "output")
    intrinsic = Path(new_cfg["output_dir"]) / "intrinsic.parquet"
    original_hash = sha256(intrinsic)
    with patch.object(pipeline, "prepare_intrinsic_catalogue", side_effect=lambda frame, _: frame.iloc[:0].copy()), \
         patch.object(pipeline, "load_catalogue_from_config") as raw, \
         patch.object(pd.DataFrame, "to_parquet") as writer:
        with pytest.raises(ValueError, match="cache rewriting"):
            pipeline.run(path, "nested_prepare")
        writer.assert_not_called()
        raw.assert_not_called()
    assert sha256(intrinsic) == original_hash


def test_new_launchers_are_site_neutral_and_never_submit_shards():
    for name in ("submit_native_m3_comparison.sh", "slurm_native_m3_comparison.sbatch"):
        path = ROOT / "cluster" / name
        subprocess.run(["bash", "-n", str(path)], check=True)
        content = path.read_text()
        assert "anaconda3/2024" not in content
        assert "/path/to/pku-workspace" not in content
        assert "slurm_publication_selection_shard.sbatch" not in content
        assert "slurm_publication_upstream.sbatch" not in content
    worker = (ROOT / "cluster/slurm_native_m3_comparison.sbatch").read_text()
    assert "--stage native_analysis" in worker
    assert "-m gw_warp_nnods.native_model_comparison" not in worker


def test_source_export_job_has_no_disabled_memory_option_or_inference_stage():
    path = ROOT / "cluster/slurm_native_reuse_export.sbatch"
    subprocess.run(["bash", "-n", str(path)], check=True)
    content = path.read_text()
    assert "-m gw_warp_nnods.native_reuse export" in content
    assert "#SBATCH --cpus-per-task=1" in content
    assert "--mem" not in content
    assert "--stage" not in content
    assert "scancel" not in content


def _fake_slurm(tmp_path):
    binary = tmp_path / "fake_slurm"
    binary.mkdir()
    calls = tmp_path / "sbatch_calls.jsonl"
    environments = tmp_path / "sbatch_environment.jsonl"
    queue = tmp_path / "queue.txt"
    cancelled = tmp_path / "cancelled.txt"
    captured_keys = ("GW_WARP_MEM", "GW_WARP_ANALYSIS_MEM", "SBATCH_MEM_PER_NODE", "SBATCH_MEM_PER_CPU", "SBATCH_MEM_PER_GPU",
                     "GW_WARP_PROJECT_DIR", "GW_WARP_PYTHON")
    scripts = {
        "sbatch": f"import json,sys,pathlib,os\np=pathlib.Path({str(calls)!r})\nn=len(p.read_text().splitlines()) if p.exists() else 0\nwith p.open('a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\nwith pathlib.Path({str(environments)!r}).open('a') as f: f.write(json.dumps({{key: os.environ.get(key) for key in {captured_keys!r}}})+'\\n')\nprint(1001+n)\n",
        "squeue": f"import pathlib\np=pathlib.Path({str(queue)!r})\nprint(p.read_text() if p.exists() else '',end='')\n",
        "scancel": f"import pathlib,sys\npathlib.Path({str(cancelled)!r}).write_text(' '.join(sys.argv[1:]))\n",
    }
    for name, body in scripts.items():
        path = binary / name
        path.write_text(f"#!{sys.executable}\n" + body)
        path.chmod(0o755)
    for name in ("python", "python3"):
        (binary / name).symlink_to(sys.executable)
    env = {name: value for name, value in os.environ.items()
           if not name.startswith("GW_WARP_") and not name.startswith("SBATCH_MEM_")}
    env["PATH"] = str(binary) + os.pathsep + os.environ["PATH"]
    return calls, environments, queue, cancelled, env


def _submission_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _assert_no_memory_requests(records, environments):
    for row in records:
        assert not any(arg.startswith(("--mem", "--mem-per-cpu", "--mem-per-gpu")) for arg in row)
    for environment in _submission_records(environments):
        for key in ("GW_WARP_MEM", "GW_WARP_ANALYSIS_MEM", "SBATCH_MEM_PER_NODE", "SBATCH_MEM_PER_CPU", "SBATCH_MEM_PER_GPU"):
            assert environment[key] is None


def test_launcher_dependencies_duplicate_guard_and_checkpoint_continuation(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    config_path = tmp_path / "m3.yaml"
    output = tmp_path / "new_m3"
    configure_m3(bundle, config_path, output, workers=2)
    calls, environments, queue, cancelled, env = _fake_slurm(tmp_path)
    env = {**env,
           "GW_WARP_PYTHON": sys.executable, "GW_WARP_PROJECT_DIR": str(ROOT),
           "GW_WARP_MEM": "1000G", "GW_WARP_ANALYSIS_MEM": "8G", "GW_WARP_PARTITION": "new_highmem", "GW_WARP_ACCOUNT": "new_account",
           "SBATCH_MEM_PER_NODE": "1024000", "SBATCH_MEM_PER_CPU": "16000", "SBATCH_MEM_PER_GPU": "64000"}
    command = ["bash", str(ROOT / "cluster/submit_native_m3_comparison.sh"), str(config_path)]
    first = subprocess.run(command, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    records = _submission_records(calls)
    assert len(records) == 5
    assert [row[-1] for row in records] == ["pilot", "validate", "prepare", "nested", "analysis"]
    assert "--partition=new_highmem" in records[0]
    assert "--account=new_account" in records[0]
    assert "--cpus-per-task=2" in records[0]
    for i, row in enumerate(records[1:]):
        assert f"--dependency=afterok:{1001+i}" in row
    assert "--cpus-per-task=1" in records[-1]
    _assert_no_memory_requests(records, environments)
    queue.write_text("1001 RUNNING None\n")
    duplicate = subprocess.run(command, env=env, capture_output=True, text=True)
    assert duplicate.returncode != 0
    assert "already has an active job" in duplicate.stderr
    assert len(calls.read_text().splitlines()) == 5
    (output / "nested").mkdir()
    (output / "nested/likelihood_payload.npz").write_bytes(b"fixture: worker validates the real payload")
    (output / "nested/nested_run_manifest.json").write_text("{}")
    queue.write_text("1005 PENDING DependencyNeverSatisfied\n")
    resumed = subprocess.run(command + ["nested"], env={**env, "GW_WARP_CANCEL_STALE_DEPENDENCIES": "1"}, capture_output=True, text=True)
    assert resumed.returncode == 0, resumed.stderr
    assert cancelled.read_text() == "1005"
    records = _submission_records(calls)
    assert [row[-1] for row in records[5:]] == ["nested", "analysis"]
    assert "--dependency=afterok:1006" in records[-1]
    _assert_no_memory_requests(records, environments)


def test_native_m3_submission_settings_are_site_only_and_reject_memory_options(tmp_path):
    defaults = {"python": None, "partition": None, "account": None, "qos": None,
                "time": "5-00:00:00", "analysis_time": "02:00:00"}
    assert native_m3_submission_settings({}) == defaults
    assert native_m3_submission_settings({"slurm": None}) == defaults
    assert native_m3_submission_settings({"slurm": {"partition": " highmem ", "account": "", "qos": None}}) == {
        **defaults, "partition": "highmem"}
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    path = tmp_path / "m3.yaml"
    generated = configure_m3(bundle, path, tmp_path / "output", workers=2,
                             partition="highmem", account="project", qos="normal", time_limit="4-00:00:00")
    assert generated["slurm"] == {**defaults, "python": sys.executable, "partition": "highmem",
                                  "account": "project", "qos": "normal", "time": "4-00:00:00"}
    assert load_config(path)["slurm"] == generated["slurm"]
    science_fingerprints = lambda c: (_native_contract(c), fisher_config_fingerprint(c),
                                     selection_config_fingerprint(c), selection_full_config_fingerprint(c),
                                     likelihood_config_fingerprint(c))
    before = science_fingerprints(generated)
    changed = copy.deepcopy(generated)
    changed["slurm"] = {**defaults, "python": "/another/env/bin/python", "partition": "other",
                        "account": "another_project", "qos": "long", "time": "3-00:00:00"}
    assert science_fingerprints(changed) == before
    assert check_m3_config(changed)["reuse_preflight_pass"]


@pytest.mark.parametrize("settings", [
    [], "partition=highmem", {"mem": "1000G"}, {"mem_per_cpu": "4G"}, {"partiton": "highmem"},
    {"python": 123}, {"partition": False}, {"partition": "highmem\n--mem=0"},
    {"account": "project\rname"}, {"time": None}, {"analysis_time": " "},
])
def test_native_m3_submission_settings_reject_malformed_mapping(settings):
    with pytest.raises(ValueError, match="slurm"):
        native_m3_submission_settings({"slurm": settings})


def test_minimal_launcher_uses_saved_site_settings_without_exports(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    config_path = tmp_path / "m3.yaml"
    configure_m3(bundle, config_path, tmp_path / "output", workers=2,
                 partition="saved_partition", account="saved_account", qos="saved_qos", time_limit="4-00:00:00")
    calls, environments, _, _, env = _fake_slurm(tmp_path)
    assert not any(name.startswith("GW_WARP_") for name in env)
    command = ["bash", str(ROOT / "cluster/submit_native_m3_comparison.sh"), str(config_path)]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    records = _submission_records(calls)
    assert [row[-1] for row in records] == ["pilot", "validate", "prepare", "nested", "analysis"]
    for row in records:
        assert "--partition=saved_partition" in row
        assert "--account=saved_account" in row
        assert "--qos=saved_qos" in row
        assert f"--chdir={ROOT}" in row
    for row in records[:-1]:
        assert "--cpus-per-task=2" in row
        assert "--time=4-00:00:00" in row
    assert "--cpus-per-task=1" in records[-1]
    assert "--time=02:00:00" in records[-1]
    for environment in _submission_records(environments):
        assert environment["GW_WARP_PROJECT_DIR"] == str(ROOT)
        assert environment["GW_WARP_PYTHON"] == sys.executable
    _assert_no_memory_requests(records, environments)


def test_older_config_without_slurm_uses_site_defaults_and_minimal_command(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    config_path = tmp_path / "m3.yaml"
    generated = configure_m3(bundle, config_path, tmp_path / "output", workers=2)
    generated.pop("slurm")
    config_path.write_text(yaml.safe_dump(generated, sort_keys=False))
    calls, environments, _, _, env = _fake_slurm(tmp_path)
    result = subprocess.run(["bash", str(ROOT / "cluster/submit_native_m3_comparison.sh"), str(config_path)],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    records = _submission_records(calls)
    assert len(records) == 5
    for row in records:
        assert not any(arg.startswith(("--partition", "--account", "--qos")) for arg in row)
    for row in records[:-1]:
        assert "--time=5-00:00:00" in row
        assert "--cpus-per-task=2" in row
    assert "--time=02:00:00" in records[-1]
    assert "--cpus-per-task=1" in records[-1]
    _assert_no_memory_requests(records, environments)


def test_launcher_rejects_worker_count_override_before_submission(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    config_path = tmp_path / "m3.yaml"
    configure_m3(bundle, config_path, tmp_path / "output", workers=2)
    calls, _, _, _, env = _fake_slurm(tmp_path)
    env["GW_WARP_CPUS"] = "4"
    result = subprocess.run(["bash", str(ROOT / "cluster/submit_native_m3_comparison.sh"), str(config_path)],
                            env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "must match configured nested workers=2" in result.stderr
    assert not calls.exists()


def test_launcher_environment_overrides_site_settings_but_not_science(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    config_path = tmp_path / "m3.yaml"
    configure_m3(bundle, config_path, tmp_path / "output", workers=2,
                 partition="saved_partition", account="saved_account", qos="saved_qos", time_limit="4-00:00:00")
    calls, environments, _, _, env = _fake_slurm(tmp_path)
    # A broken saved interpreter must not override an explicitly selected one.
    generated = load_config(config_path)
    generated["slurm"]["python"] = "/missing/saved/python"
    config_path.write_text(yaml.safe_dump(generated, sort_keys=False))
    before = sha256(config_path)
    env.update(GW_WARP_PYTHON=sys.executable, GW_WARP_PARTITION="override_partition", GW_WARP_ACCOUNT="override_account",
               GW_WARP_QOS="override_qos", GW_WARP_TIME="3-00:00:00", GW_WARP_ANALYSIS_TIME="01:00:00")
    result = subprocess.run(["bash", str(ROOT / "cluster/submit_native_m3_comparison.sh"), str(config_path)],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    records = _submission_records(calls)
    for row in records:
        assert "--partition=override_partition" in row
        assert "--account=override_account" in row
        assert "--qos=override_qos" in row
        assert not any("saved_" in arg for arg in row)
    for row in records[:-1]:
        assert "--time=3-00:00:00" in row
    assert "--time=01:00:00" in records[-1]
    assert sha256(config_path) == before
    _assert_no_memory_requests(records, environments)


def test_launcher_malformed_site_settings_abort_before_any_submission(tmp_path):
    cfg = _fixture(tmp_path)
    bundle = tmp_path / "bundle"
    export_bundle(cfg, bundle)
    config_path = tmp_path / "m3.yaml"
    generated = configure_m3(bundle, config_path, tmp_path / "output", workers=2)
    calls, _, _, _, env = _fake_slurm(tmp_path)
    for invalid in ([], {"mem": "1000G"}, {"partition": "highmem\nother"}, {"analysis_time": False}):
        generated["slurm"] = invalid
        config_path.write_text(yaml.safe_dump(generated, sort_keys=False))
        result = subprocess.run(["bash", str(ROOT / "cluster/submit_native_m3_comparison.sh"), str(config_path)],
                                env=env, capture_output=True, text=True)
        assert result.returncode != 0
        assert "slurm" in result.stderr
        assert not calls.exists()


def test_bundle_rejects_path_traversal(tmp_path):
    from gw_warp_nnods.native_reuse import _safe_member
    for name in ("../outside", "/absolute", "a/../../outside", "a\\outside"):
        with pytest.raises(ValueError):
            _safe_member(tmp_path, name)
