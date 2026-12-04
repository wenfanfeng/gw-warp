import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
import yaml

from gw_warp_nnods.coordinates import cyl_to_cart, galactic_to_ecliptic, galactocentric_to_heliocentric
from gw_warp_nnods.likelihood import (LikelihoodPayload, _fixed_coordinate_samples, crossfit_parent_detection_control,
    log_alpha, loglike_resolved, log_population_density_Z)
from gw_warp_nnods.selection_dataset import _implementation_fingerprint
from gw_warp_nnods.native_p0 import core, event_audit, runner, shared, slurm
from gw_warp_nnods.native_p0.report import analyze, summarize_curves, thickness_factor


THETA = np.array([-.02, 1.1, 7.5, 1.2, .3, .03, .4, 8.])


@pytest.mark.parametrize("epsilon,kappa", [(0., 3.), (.2, 1.), (.1, 4.), (.9, 15.), (1., 2.)])
def test_mixture_normalization_and_nested_limits(epsilon, kappa):
    t = np.r_[THETA, epsilon, kappa]
    integral = quad(lambda z: np.exp(core.density_at(t, "double", z, .4, .7)), -np.inf, np.inf)[0]
    assert integral == pytest.approx(1, abs=2e-9)
    if epsilon == 0 or kappa == 1:
        z = np.linspace(-10, 10, 101)
        np.testing.assert_allclose(core.density_at(t, "double", z, .4, .7),
                                   core.density_at(THETA, "single", z, .4, .7), atol=1e-13)


def test_native_density_and_prior_contract():
    R, phi, z = np.array([0, 10, 14, 1000.]), np.array([.2, 1, 2, 3]), np.array([0, .1, 2, 3])
    np.testing.assert_allclose(core.density(THETA, "single", R, phi, z),
                              log_population_density_Z(THETA, "native_twisted_warp_flare", R, phi, z))
    u = np.linspace(.1, .9, 10)
    theta = core.transform(u, "double", core.DEFAULT_PRIORS)
    np.testing.assert_allclose(core.inverse(theta, "double", core.DEFAULT_PRIORS), u)
    mid = core.transform(np.full(10, .5), "double", core.DEFAULT_PRIORS)
    assert mid[6] == pytest.approx(np.sqrt(.03*5))
    assert mid[9] == pytest.approx(np.sqrt(1.01*20))


def test_grouped_crossfit_matches_frozen_with_extreme_weights():
    rng = np.random.default_rng(43)
    lw = rng.normal(-2, 5, (5, 5, 12))
    d = rng.random(lw.shape) > .5
    d[0] = False
    d[1] = True
    for nodes in (slice(None), slice(0, 6), slice(6, None)):
        l, det = lw[:, :, nodes], d[:, :, nodes]
        parent = np.broadcast_to(np.arange(5)[:, None, None], l.shape).ravel()
        scramble = np.broadcast_to(np.arange(5)[None, :, None], l.shape).ravel()
        c = crossfit_parent_detection_control(parent, scramble, det.ravel(), l.ravel())
        expected = np.sum(c+(det.ravel()-c)*np.exp(l.ravel()))
        assert core.control_sum(l, det) == pytest.approx(expected, rel=1e-11, abs=1e-8)


@pytest.fixture
def tiny(tmp_path):
    rng = np.random.default_rng(51)
    data_dir, out = tmp_path/"shared", tmp_path/"run"
    data_dir.mkdir()
    baseline = data_dir/"baseline"
    baseline.mkdir()
    points = THETA + rng.normal(0, .003, (120, 8))
    table = pd.DataFrame(points, columns=core.NAMES8)
    table["logwt"] = 0.
    table.to_csv(baseline/"nested_samples_native_twisted_warp_flare.csv", index=False)
    manifest = {"schema": shared.SCHEMA, "selection_implementation_fingerprint": _implementation_fingerprint(),
                "internal_files": [], "external_files": [], "selected_count": 6, "parent_count": 5}
    p = baseline/"nested_samples_native_twisted_warp_flare.csv"
    manifest["internal_files"].append({"path": p.relative_to(data_dir).as_posix(), "bytes": p.stat().st_size, "sha256": shared.digest(p)})
    shared.atomic_json(data_dir/"data_manifest.json", manifest)
    priors = copy.deepcopy(core.DEFAULT_PRIORS)
    # Narrow synthetic priors and loose audit limits are fixture-only. Actual
    # configure defaults are deliberately never relaxed by the workflow.
    for i, name in enumerate(core.NAMES8):
        width = .01 if name in {"phi0", "k_phi", "z0"} else .03
        priors[name] = [float(THETA[i] - width), float(THETA[i] + width)]
    priors["epsilon"], priors["kappa"] = [.1, .2], [1.5, 2.]
    cfg = {"schema": "native-p0-v1", "data_dir": str(data_dir), "native_base": None,
           "output_dir": str(out), "data_manifest_sha256": shared.digest(data_dir/"data_manifest.json"),
           "implementation_sha256": core.implementation_hash(), "random_seed": 45,
           "reference_radius_kpc": 8.178, "priors": priors,
           "parallel": {"workers": 1, "selection_parent_chunk": 2},
           "optimizer": {"starts": 3, "maxfev": 10000, "xtol": 1e-6, "ftol": 1e-10,
                         "minimum_converged": 2, "repeat_loglike_tolerance": .2},
           "pilot": {"nlive": 24, "dlogz": 2., "maxbatch": 0},
           "nested": {"nlive": 24, "dlogz": 2., "maxbatch": None, "n_effective": 50,
                      "checkpoint_every": .01, "sample": "rwalk", "bound": "multi"},
           "audit": {"points": 8, "node_tolerance": 1e6, "time_tolerance": 1e6, "rqmc_tolerance": 1e6, "event_tolerance": 1e6},
           "analysis": {"radii_kpc": [10., 12., 14.], "predictive_draws": 3, "tail_thresholds_kpc": [.5, 2.]},
           "with_truth_posterior": False, "with_mixture_reference": True,
           "slurm": {"python": "python", "partition": "test", "account": "", "qos": "",
                     **{key+"_time": "01:00:00" for key in ("prepare", "reference", "pilot", "audit", "nested", "analysis")}}}
    root = out/"prepared"
    root.mkdir(parents=True)
    P, S, K, E = 5, 4, 8, 6
    parentR, parentphi = np.linspace(9, 15, P), np.linspace(0, 2*np.pi, P)
    selZ = np.arctanh(2*rng.uniform(.01, .99, (3, S, K))-1)*2
    logq = core.density_at(THETA, "single", selZ, 0, 2)
    det = abs(selZ) < 2
    truthR, truthphi = np.linspace(9, 15, E), np.linspace(.2, 5., E)
    truthZ = rng.normal(0, .3, (E, 8))[:, 0]
    distance, longitude, latitude = galactocentric_to_heliocentric(*cyl_to_cart(truthR, truthphi, truthZ))
    theta, phi = galactic_to_ecliptic(longitude, latitude)
    source_ids = [str(i) for i in range(E)]
    selected = pd.DataFrame({"source_id": source_ids, "ln_distance_observed": np.log(distance),
        "theta_observed_rad": theta, "phi_ecl_observed_rad": phi,
        "R_observed_kpc": truthR, "phi_observed_rad": truthphi, "Z_observed_kpc": truthZ,
        "cov_lnD_lnD": .001, "cov_lnD_theta_ecl_rad": 0., "cov_lnD_phi_ecl_rad": 0.,
        "cov_theta_ecl_theta_ecl_rad2": .0001, "cov_theta_ecl_phi_ecl_rad2": 0.,
        "cov_phi_ecl_phi_ecl_rad2": .0002})
    parent = pd.DataFrame({"R_kpc": parentR, "phi_rad": parentphi})
    event_design = {"scrambles": 2, "nodes_per_scramble": 4}
    source_cfg = {"random_seed": 51, "spatial_model": {}, "inference": {"coordinate_marginalization":
                  {"scrambled_sobol": event_design, "parent_prior": {"enabled": False}}}}
    manifest.update(event_design=event_design, payload_config_fingerprint="fixture",
                    source_id_order_sha256=hashlib.sha256("\n".join(source_ids).encode()).hexdigest())
    event_audit.export_inputs(data_dir / "event_audit", selected, parent, source_cfg, manifest)
    for path in (data_dir / "event_audit").iterdir():
        manifest["internal_files"].append({"path": path.relative_to(data_dir).as_posix(),
                                          "bytes": path.stat().st_size, "sha256": shared.digest(path)})
    shared.atomic_json(data_dir / "data_manifest.json", manifest)
    cfg["data_manifest_sha256"] = shared.digest(data_dir / "data_manifest.json")
    eventR, eventphi, eventZ, event_weights, *_ = _fixed_coordinate_samples(selected, parent, truthR, truthphi, truthZ, source_cfg)
    arrays = {"event_R": eventR, "event_phi": eventphi, "event_Z": eventZ,
              "event_logw": event_weights,
              "truth_R": truthR, "truth_phi": truthphi, "truth_Z": truthZ,
              "parent_R": parentR, "parent_phi": parentphi, "parent_Z": rng.normal(0, .3, P),
              "active_parent": np.arange(3), "selection_R": parentR[:3], "selection_phi": parentphi[:3],
              "selection_Z": selZ, "selection_logq": logq, "selection_full": det,
              "selection_coarse": det.copy(), "stable_full": np.array([False, False, False, True, False]),
              "stable_coarse": np.array([False, False, False, True, False])}
    meta = {"complete": True, "contract": shared.contract(cfg), "arrays": {}, "event_design": event_design,
            "selected_count": E, "selection_parent_count": P, "reference_radius_kpc": 8.178}
    for name, array in arrays.items():
        p = root/(name+".npy")
        np.save(p, array, allow_pickle=False)
        meta["arrays"][name] = {"path": p.name, "bytes": p.stat().st_size}
    shared.atomic_json(root/"prepared.json", meta)
    return cfg, core.Prepared.load(root, chunk=2)


def frozen(data, *, half=None, delete=None, coarse=False):
    Z, logq = data.selection_Z, data.selection_logq
    d = data.selection_coarse if coarse else data.selection_full
    S, K = Z.shape[1:]
    if half is not None:
        sl = slice(0, K//2) if half == 0 else slice(K//2, K)
        Z, logq, d = Z[:, :, sl], logq[:, :, sl], d[:, :, sl]
    if delete is not None:
        keep = np.arange(S) != delete
        Z, logq, d = Z[:, keep], logq[:, keep], d[:, keep]
    shape = Z.shape
    R = np.broadcast_to(data.selection_R[:, None, None], shape).ravel()
    phi = np.broadcast_to(data.selection_phi[:, None, None], shape).ravel()
    parents = np.broadcast_to(np.arange(shape[0])[:, None, None], shape).ravel()
    scrambles = np.broadcast_to(np.arange(shape[1])[None, :, None], shape).ravel()
    stable = np.count_nonzero(data.stable_coarse if coarse else data.stable_full)*shape[1]*shape[2]
    return LikelihoodPayload(data.truth_R, data.truth_phi, data.truth_Z, np.zeros(data.n),
        coordinate_R_samples=data.event_R, coordinate_phi_samples=data.event_phi,
        coordinate_Z_samples=data.event_Z, coordinate_log_weights=data.event_logw,
        inj_R=R, inj_phi=phi, inj_Z=Z.ravel(), inj_logq_Z=logq.ravel(), inj_pdet=d.ravel(),
        inj_parent_index=parents, inj_scramble_index=scrambles, inj_stable_sum=stable,
        n_inj_total=len(data.parent_R)*shape[1]*shape[2])


def test_complete_likelihood_and_all_audits_match_frozen(tiny):
    cfg, data = tiny
    p = frozen(data)
    assert data.loglike(THETA, "single", "gw") == pytest.approx(loglike_resolved(THETA, "native_twisted_warp_flare", p), abs=1e-11)
    values = data.alpha(THETA, "single", audit=True)
    for key, payload in (("full", p), ("low", frozen(data, half=0)), ("high", frozen(data, half=1)), ("coarse", frozen(data, coarse=True))):
        assert values[key] == pytest.approx(log_alpha(THETA, "native_twisted_warp_flare", payload), abs=1e-11)
    for k in range(4):
        assert values["delete_one"][k] == pytest.approx(log_alpha(THETA, "native_twisted_warp_flare", frozen(data, delete=k)), abs=1e-11)
    for i in range(8):
        shifted = THETA.copy()
        shifted[i] += .005
        assert data.loglike(shifted, "single", "truth") != pytest.approx(data.loglike(THETA, "single", "truth"), abs=1e-10)


def test_shared_paths_tampering_and_preparation_size(tiny):
    cfg, data = tiny
    with pytest.raises(ValueError):
        shared.safe_join(cfg["data_dir"], "../escape")
    for name in ("/etc/passwd", "C:/escape", "foo\\bar"):
        with pytest.raises(ValueError):
            shared.safe_join(cfg["data_dir"], name)
    shared.data_paths(cfg["data_dir"], deep=True)
    p = Path(cfg["data_dir"])/"baseline/nested_samples_native_twisted_warp_flare.csv"
    raw = p.read_bytes()
    p.write_bytes(raw.replace(b".", b"x", 1))
    with pytest.raises(ValueError, match="checksum"):
        shared.data_paths(cfg["data_dir"], deep=True)
    meta = copy.deepcopy(data.metadata)
    meta["arrays"]["truth_Z"]["bytes"] += 1
    shared.atomic_json(data.root/"prepared.json", meta)
    with pytest.raises(ValueError, match="Truncated"):
        core.Prepared.load(data.root)


def test_audit_failure_prevents_formal_and_cannot_authorize_evidence(tiny):
    cfg, data = tiny
    cfg["audit"]["node_tolerance"] = 0.
    meta = data.metadata.copy()
    meta["contract"] = shared.contract(cfg)
    shared.atomic_json(data.root/"prepared.json", meta)
    points = np.array([THETA + np.eye(8)[i]*.01 for i in range(8)])
    output = Path(cfg["output_dir"])/"truth/validation"
    with pytest.raises(RuntimeError, match="audit failed"):
        runner.audit_points(cfg, "truth", points, np.full(8, .125), np.ones(8, bool), output, source_role="test")
    status = json.loads((output/"audit_status.json").read_text())
    assert not status["pass"] and not status["cross_model_evidence_authorized"]
    with pytest.raises(ValueError, match="OWN pilot"):
        runner.sample(cfg, "truth")


def test_joint_optimizer_frees_eight_parameters_and_resumes(tiny):
    cfg, data = tiny
    mode = runner.optimize(cfg, "reference")
    assert len(mode["theta"]) == 8
    assert not mode["has_credible_intervals"]
    assert not mode["scientific_valid"]
    assert runner.optimize(cfg, "reference") == mode
    mode = runner.validate_mode(cfg, "reference")
    assert mode["scientific_valid"]


def test_dynesty_end_to_end_with_direct_postcheck_and_report(tiny):
    cfg, data = tiny
    pilot = runner.sample(cfg, "tail", pilot=True)
    assert not pilot["scientific_valid"]
    audit_path = Path(cfg["output_dir"]) / "tail/validation/audit_status.json"
    old_half_audit = {"contract": shared.contract(cfg), "case": "tail", "source_role": "selection_aware_pilot",
                      "pass": True, "maxima": {"event": .19}}
    shared.atomic_json(audit_path, old_half_audit)
    with pytest.raises(ValueError, match="complete event integrals"):
        runner.sample(cfg, "tail")
    audit = runner.run_audit(cfg, "tail")
    assert audit["event_audit_method"] == event_audit.METHOD
    assert audit["event_reference"]["node_counts"] == [8, 16, 32, 32]
    assert len(audit["event_comparisons"]) == 6
    assert audit["maxima"]["event"] == max(audit["event_comparisons"].values())
    assert json.loads((audit_path.parent / "previous_event_audit/audit_status.json").read_text()) == old_half_audit
    table = pd.read_csv(audit_path.with_name("audit_points.csv"))
    for row in table.loc[table.binding].itertuples(index=False):
        theta = np.array([getattr(row, name) for name in core.names("double")])
        assert row.event_8 == pytest.approx(data.event(theta, "double"), abs=1e-11)
    formal = runner.sample(cfg, "tail")
    assert formal["scientific_status"] == "formal_pending_direct_postcheck"
    runner.run_audit(cfg, "tail", final=True)
    for case, theta in (("parent", THETA), ("reference", THETA), ("tail_reference", np.r_[THETA, .15, 1.7])):
        shared.atomic_json(Path(cfg["output_dir"])/case/"mode.json", {"contract": shared.contract(cfg), "theta": theta.tolist(), "scientific_valid": True})
    result = analyze(cfg)
    assert result["scientific_valid"] and not result["cross_model_evidence_authorized"]
    table = pd.read_csv(Path(cfg["output_dir"])/"analysis/comparison_R10_R12_R14.csv")
    assert set(table.R_kpc) == {10., 12., 14.}
    mode_rows = table[table.is_joint_mode]
    assert mode_rows.q16.isna().all() and mode_rows.q84.isna().all()
    old = runner.sample(cfg, "tail")
    assert old["scientific_valid"]
    changed = copy.deepcopy(cfg)
    changed["parallel"]["workers"] = 2
    with pytest.raises(ValueError, match="environment"):
        runner.sample(changed, "tail")


def test_legacy_p0_configuration_keeps_sampling_contract(tiny):
    cfg, _ = tiny
    cfg["implementation_sha256"] = shared.COMPATIBLE_LEGACY_IMPLEMENTATION
    signature = shared.contract(cfg)
    path = Path(cfg["output_dir"]) / "legacy.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert shared.contract(shared.load_config(path)) == signature
    assert shared.implementation_hash() != cfg["implementation_sha256"]
    cfg["implementation_sha256"] = "0" * 64
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="code contract"):
        shared.load_config(path)


def test_large_complete_event_difference_fails_even_with_matching_halves(tiny, monkeypatch):
    cfg, data = tiny
    points = np.tile(np.r_[THETA, .15, 1.7], (4, 1))
    values = np.zeros((4, 6))
    values[0, 3] = 2e6
    monkeypatch.setattr(event_audit, "evaluate", lambda *_: (("8", "16", "32", "32_independent"), values, {}))
    output = Path(cfg["output_dir"]) / "tail/postcheck"
    with pytest.raises(RuntimeError, match="audit failed"):
        runner.audit_points(cfg, "tail", points, np.full(4, .25), np.ones(4, bool), output,
                            source_role="formal_posterior")
    status = json.loads((output / "audit_status.json").read_text())
    assert status["event_half_nodes_max"] == 0.
    assert status["maxima"]["event"] == 1.5e6
    assert not status["pass"]


def test_circular_phase_and_common_thickness():
    draws = np.array([THETA, THETA])
    draws[:, 4] = [np.pi-.01, -np.pi+.01]
    draws[:, 5] = 0
    rows = summarize_curves("test", draws, np.array([.5, .5]), np.array([12.]), 8.178)
    phase = next(r for r in rows if r["quantity"] == "phase_rad")
    assert phase["q84"]-phase["q16"] < .03
    assert thickness_factor(THETA, .5) == pytest.approx(np.arctanh(.5))
    assert thickness_factor(np.r_[THETA, .4, 5.], .5) > thickness_factor(THETA, .5)


def test_dynesty_checkpoint_restores_after_interruption(tiny, monkeypatch):
    import dynesty
    cfg, data = tiny
    original = dynesty.DynamicNestedSampler.save
    calls = []
    def interrupt_after_save(sampler, *args, **kwargs):
        original(sampler, *args, **kwargs)
        calls.append(True)
        raise KeyboardInterrupt("synthetic interruption after a real checkpoint")
    monkeypatch.setattr(dynesty.DynamicNestedSampler, "save", interrupt_after_save)
    with pytest.raises(KeyboardInterrupt):
        runner.sample(cfg, "tail", pilot=True)
    assert calls
    assert not (Path(cfg["output_dir"])/"tail/pilot/summary.json").exists()
    monkeypatch.setattr(dynesty.DynamicNestedSampler, "save", original)
    result = runner.sample(cfg, "tail", pilot=True)
    assert result["checkpoint_resumed"] and result["sampling_complete"]


def test_slurm_dependencies_memory_environment_and_active_protection(tiny, monkeypatch):
    cfg, data = tiny
    commands = []
    def call(args, **kwargs):
        assert not any(k.startswith("SBATCH_MEM") for k in kwargs["env"])
        commands.append(args)
        return "" if args[0] == "squeue" else f"{len(commands)+100};cluster\n"
    monkeypatch.setenv("SBATCH_MEM_PER_NODE", "8G")
    monkeypatch.setattr(slurm.subprocess, "check_output", call)
    jobs = slurm.submit(cfg, "fake.yaml", first="tail_nested")
    assert [x["stage"] for x in jobs] == slurm.stages(cfg)[5:]
    sbatch = [c for c in commands if c[0] == "sbatch"]
    assert not any("--mem" in x for c in sbatch for x in c)
    assert not any(x.startswith("--dependency") for x in sbatch[0])
    assert any(x.startswith("--dependency=afterok:") for x in sbatch[1])
    assert sbatch[0][-1] == str(Path(__file__).resolve().parents[1])
    monkeypatch.setattr(slurm.subprocess, "check_output", lambda *a, **kw: f"{jobs[0]['job_id']} RUNNING None\n")
    with pytest.raises(RuntimeError, match="active job"):
        slurm.submit(cfg, "fake.yaml")
    assert not (Path(cfg["output_dir"])/".native_p0_submit_lock").exists()
