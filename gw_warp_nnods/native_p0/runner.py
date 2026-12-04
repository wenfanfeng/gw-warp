from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.stats import t as student_t

from .core import (Prepared, components, inverse, names, normalized_weights,
                   implementation_hash, transform, weighted_quantile)
from . import event_audit
from .shared import atomic_json, contract, data_paths, digest


STATE = {}
CASES = {"tail": ("double", "gw"), "truth": ("single", "truth"),
         "reference": ("single", "truth"), "tail_reference": ("double", "truth"),
         "parent": ("single", "parent")}


def initialize(cfg, case):
    profile, kind = CASES[case]
    data = Prepared.load(Path(cfg["output_dir"]) / "prepared",
                         chunk=int(cfg["parallel"]["selection_parent_chunk"]))
    if data.metadata["contract"] != contract(cfg):
        raise ValueError("Prepared inputs belong to a different run contract")
    STATE.clear()
    STATE.update(cfg=cfg, case=case, data=data, profile=profile, kind=kind)


def _loglike(theta):
    return STATE["data"].loglike(theta, STATE["profile"], STATE["kind"])


def _prior(u):
    return transform(u, STATE["profile"], STATE["cfg"]["priors"])


def make_pool(cfg, case, maximum=None):
    workers = int(cfg["parallel"]["workers"])
    if maximum:
        workers = min(workers, int(maximum))
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if workers < 1 or (allocated and workers > int(allocated)):
        raise ValueError("P0 workers exceed allocation or are invalid")
    initialize(cfg, case)
    if workers == 1:
        return None
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    return mp.get_context(method).Pool(workers, initializer=initialize, initargs=(cfg, case))


def close_pool(pool):
    if pool is not None:
        pool.close()
        pool.join()


def _draw_table(path, profile):
    table = pd.read_csv(path)
    columns = [f"theta{i}" for i in range(len(names(profile)))]
    if not set(columns).issubset(table):
        columns = list(names(profile))
    points = table[columns].to_numpy(dtype=float)
    weights = normalized_weights(table.logwt)
    return points, weights


def support(points, weights, count):
    if count < 4 or len(points) < 4:
        raise ValueError("Need at least four support points")
    indices = np.searchsorted(np.cumsum(weights), (np.arange(count) + .5) / count)
    indices = np.minimum(indices, len(points) - 1)
    unique, frequencies = np.unique(indices, return_counts=True)
    rows = [(int(i), float(n / count), True) for i, n in zip(unique, frequencies)]
    for column in range(points.shape[1]):
        order = np.argsort(points[:, column])
        cdf = np.cumsum(weights[order])
        for q in (.005, .995):
            i = int(order[min(np.searchsorted(cdf, q), len(order) - 1)])
            if i not in {row[0] for row in rows}:
                rows.append((i, 0., False))
    if sum(row[2] for row in rows) < 4:
        raise ValueError("Pilot support is concentrated on fewer than four samples")
    return (np.asarray([points[i] for i, _, _ in rows]),
            np.asarray([w for _, w, _ in rows]), np.asarray([b for _, _, b in rows]))


def _audit_one(theta):
    data, profile = STATE["data"], STATE["profile"]
    values = data.alpha(theta, profile, audit=True)
    N = data.n
    out = {key: -N * float(values[key]) for key in ("full", "low", "high", "coarse")}
    out["delete_one"] = -N * values["delete_one"]
    out["max_log_importance_weight"] = values["max_log_importance_weight"]
    return out


def audit_points(cfg, case, points, weights, binding, output, *, source_role, samples_sha256=None):
    """Fresh target-specific posterior-shape audit; never a Bayes-factor gate."""
    profile, kind = CASES[case]
    out = Path(output)
    status_path = out / "audit_status.json"
    status = {"contract": contract(cfg), "case": case, "source_role": source_role, "pass": False,
              "event_audit_method": event_audit.METHOD if kind == "gw" else "known_coordinates",
              "audit_implementation_sha256": implementation_hash(), "samples_sha256": samples_sha256}
    if kind == "gw" and status_path.is_file():
        old = json.loads(status_path.read_text(encoding="utf-8"))
        if old.get("event_audit_method") != event_audit.METHOD:
            archive = out / "previous_event_audit"
            archive.mkdir(exist_ok=True)
            for name in ("audit_status.json", "audit_points.csv", "audit_replicates.npz"):
                source = out / name
                if source.is_file():
                    shutil.copy2(source, archive / name)
    atomic_json(status_path, {**status, "state": "running"})
    pool = make_pool(cfg, case)
    try:
        iterator = pool.imap(_audit_one, points, chunksize=1) if pool else map(_audit_one, points)
        results = []
        for i, value in enumerate(iterator):
            results.append(value)
            if i % 4 == 0:
                print(f"[P0 audit] {case}: {i+1}/{len(points)}", flush=True)
    finally:
        close_pool(pool)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    full = np.asarray([r["full"] for r in results])
    delete = np.asarray([r["delete_one"] for r in results])
    if not np.all(np.isfinite(full)) or not np.all(np.isfinite(delete)):
        raise FloatingPointError("Nonfinite selection audit")

    def centre(values):
        return values - np.sum(weights * values)

    low = centre(np.asarray([r["low"] for r in results]) - full)
    high = centre(np.asarray([r["high"] for r in results]) - full)
    coarse = centre(np.asarray([r["coarse"] for r in results]) - full)
    centred = delete - weights @ delete
    S = delete.shape[1]
    rqmc = student_t.ppf(.975, S - 1) * np.sqrt((S - 1) / S * np.sum(
        (centred - centred.mean(axis=1, keepdims=True)) ** 2, axis=1))
    node = np.maximum(abs(low), abs(high))
    metrics = {"node": float(np.max(node[binding])),
               "time": float(np.max(abs(coarse[binding]))),
               "rqmc": float(np.max(rqmc[binding])), "event": 0.}
    table = pd.DataFrame(points, columns=names(profile))
    table["binding"] = binding
    table["quadrature_mass"] = weights
    for key, values in (("node_low", low), ("node_high", high), ("time", coarse),
                        ("rqmc95", rqmc)):
        table[key] = values
    table["maximum_log_importance_weight"] = [r["max_log_importance_weight"] for r in results]
    table["event_low"] = table["event_high"] = 0.
    if kind == "gw":
        manifest, _ = data_paths(cfg["data_dir"], cfg.get("native_base"))
        labels, event, provenance = event_audit.evaluate(cfg, STATE["data"], manifest, points[binding], profile)
        mass = weights[binding]
        mass = mass / mass.sum()
        halves = event[:, 4:] - event[:, :1]
        halves = halves - mass @ halves
        for i, name in enumerate((*labels, "low", "high")):
            column = "event_" + name
            table[column] = np.nan
            table.loc[binding, column] = event[:, i] if i < len(labels) else halves[:, i - len(labels)]
        comparisons = {}
        for fine, coarse in ((1, 0), (2, 1), (2, 0), (3, 2), (3, 1), (3, 0)):
            label = f"{labels[fine]}_minus_{labels[coarse]}"
            delta = event[:, fine] - event[:, coarse]
            centred_delta = delta - mass @ delta
            table["event_" + label] = np.nan
            table.loc[binding, "event_" + label] = centred_delta
            comparisons[label] = float(np.max(np.abs(centred_delta)))
        metrics["event"] = max(comparisons.values())
        finite_halves = np.abs(halves[np.isfinite(halves)])
        status.update(event_comparisons=comparisons, event_reference=provenance,
                      event_half_nodes_max=float(np.max(finite_halves)) if finite_halves.size else None)
    limits = {key: float(cfg["audit"][key + "_tolerance"]) for key in metrics}
    passed = all(metrics[key] <= limits[key] for key in metrics)
    table.to_csv(out / "audit_points.csv", index=False)
    np.savez_compressed(out / "audit_replicates.npz", delete_one=delete,
                         centred_delete_one=centred, weights=weights, binding=binding)
    status["pass"] = passed
    status.update(maxima=metrics, limits=limits, binding_points=int(binding.sum()),
                  scrambles=S, scope="parameter posterior shape after target-specific common-mode removal",
                  cross_model_evidence_authorized=False,
                  support_envelope={name: [float(points[:, i].min()), float(points[:, i].max())]
                                    for i, name in enumerate(names(profile))})
    atomic_json(status_path, status)
    if not passed:
        raise RuntimeError(f"P0 audit failed for {case}: {metrics}; limits {limits}. No gate is relaxed.")
    print(f"[P0 audit] {case} passed: {metrics}", flush=True)
    return status


def run_audit(cfg, case, *, final=False):
    directory = Path(cfg["output_dir"]) / case
    phase = "posterior" if final else "pilot"
    summary_path = directory / phase / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["contract"] != contract(cfg) or not summary.get("sampling_complete"):
        raise ValueError("Audit requires completed matching samples")
    profile = CASES[case][0]
    samples = directory / phase / "samples.csv"
    points, weights = _draw_table(samples, profile)
    selected, mass, binding = support(points, weights, int(cfg["audit"]["points"]))
    if final and case == "tail":
        summary.update(scientific_valid=False, scientific_status="formal_pending_direct_postcheck")
        summary.pop("postcheck", None)
        atomic_json(summary_path, summary)
    status = audit_points(cfg, case, selected, mass, binding,
                          directory / ("postcheck" if final else "validation"),
                          source_role="formal_posterior" if final else "selection_aware_pilot",
                          samples_sha256=digest(samples))
    if final:
        summary["scientific_valid"] = True
        summary["scientific_status"] = "formal_posterior_direct_shape_audit_passed"
        summary["postcheck"] = status
        atomic_json(summary_path, summary)
    return status


def sample(cfg, case, *, pilot=False):
    import dynesty

    if case not in {"tail", "truth"}:
        raise ValueError(case)
    base = Path(cfg["output_dir"]) / case
    if not pilot:
        gate = json.loads((base / "validation/audit_status.json").read_text())
        if (gate["contract"] != contract(cfg) or not gate["pass"] or gate.get("case") != case
                or gate.get("source_role") != "selection_aware_pilot"):
            raise ValueError("Formal sampling requires its OWN pilot/selection audit")
        if case == "tail" and (gate.get("event_audit_method") != event_audit.METHOD
                or gate.get("audit_implementation_sha256") != implementation_hash()
                or gate.get("samples_sha256") != digest(base / "pilot/samples.csv")):
            raise ValueError("Run tail_validate with the complete event integrals before tail_nested")
    phase = "pilot" if pilot else "posterior"
    directory = base / phase
    directory.mkdir(parents=True, exist_ok=True)
    settings = cfg["pilot"] if pilot else cfg["nested"]
    if not pilot and (settings.get("maxbatch") is not None or settings.get("maxcall") is not None):
        raise ValueError("Do not truncate formal posterior with maxcall/maxbatch; resume checkpoints")
    runtime = {"python": platform.python_version(), "numpy": np.__version__,
               "scipy": scipy.__version__, "dynesty": dynesty.__version__,
               "workers": cfg["parallel"]["workers"]}
    run_signature = hashlib.sha256(json.dumps({"contract": contract(cfg), "case": case,
        "phase": phase, "runtime": runtime}, sort_keys=True).encode()).hexdigest()
    run_file = directory / "run.json"
    if run_file.exists() and json.loads(run_file.read_text())["signature"] != run_signature:
        raise ValueError("Checkpoint environment or contract changed; do not reuse incompatible checkpoint")
    complete = directory / "summary.json"
    if complete.exists():
        old = json.loads(complete.read_text())
        if old["signature"] != run_signature:
            raise ValueError("Existing posterior has another signature")
        return old
    atomic_json(run_file, {"signature": run_signature, "contract": contract(cfg), "runtime": runtime})
    checkpoint = directory / "sampler.save"
    pool = make_pool(cfg, case)
    profile = CASES[case][0]
    seed = int.from_bytes(hashlib.sha256((run_signature + str(cfg["random_seed"])).encode()).digest()[:4], "little")
    started = time.monotonic()
    try:
        resumed = checkpoint.is_file()
        if resumed:
            sampler = dynesty.DynamicNestedSampler.restore(str(checkpoint), pool=pool)
        else:
            sampler = dynesty.DynamicNestedSampler(_loglike, _prior, len(names(profile)),
                nlive=int(settings["nlive"]), sample=cfg["nested"]["sample"],
                bound=cfg["nested"]["bound"], pool=pool,
                queue_size=int(cfg["parallel"]["workers"]) if pool else 1,
                rstate=np.random.default_rng(seed))
        kwargs = {"nlive_init": int(settings["nlive"]), "dlogz_init": float(settings["dlogz"]),
                  "checkpoint_file": str(checkpoint),
                  "checkpoint_every": float(cfg["nested"]["checkpoint_every"]),
                  "resume": resumed, "print_progress": True}
        for key in ("maxbatch", "maxcall", "n_effective"):
            if settings.get(key) is not None:
                kwargs[key] = settings[key]
        sampler.run_nested(**kwargs)
        result = sampler.results
    finally:
        close_pool(pool)
    table = pd.DataFrame(result.samples, columns=names(profile))
    for i in range(len(names(profile))):
        table[f"theta{i}"] = result.samples[:, i]
    table["logwt"], table["logl"] = result.logwt, result.logl
    table.to_csv(directory / "samples.csv", index=False)
    weights = normalized_weights(result.logwt)
    posterior = {}
    for i, name in enumerate(names(profile)):
        q = weighted_quantile(result.samples[:, i], weights, [.025, .16, .5, .84, .975])
        posterior[name] = dict(zip(("q2p5", "q16", "median", "q84", "q97p5"), map(float, q)))
    summary = {"signature": run_signature, "contract": contract(cfg), "case": case,
               "profile": profile, "coordinates": CASES[case][1],
               "sampling_complete": True, "scientific_valid": False,
               "scientific_status": "pilot_only" if pilot else "formal_pending_direct_postcheck",
               "selection_used_in_likelihood": True,
               "cross_model_evidence_authorized": False,
               "runtime": runtime, "this_allocation_seconds": time.monotonic() - started,
               "checkpoint_resumed": resumed, "ncall": int(np.sum(result.ncall)),
               "samples": len(table), "posterior_ess": float(1 / np.sum(weights**2)),
               "internal_logz": float(result.logz[-1]), "internal_logzerr": float(result.logzerr[-1]),
               "posterior_parameters": posterior}
    atomic_json(complete, summary)
    return summary


def _optimize_one(task):
    index, initial = task
    cfg, profile, data = STATE["cfg"], STATE["profile"], STATE["data"]
    N = len(data.parent_R) if STATE["kind"] == "parent" else data.n
    settings = cfg["optimizer"]

    def objective(u):
        value = _loglike(transform(np.clip(u, 0., 1.), profile, cfg["priors"]))
        return -value / N if np.isfinite(value) else 1e100

    result = minimize(objective, inverse(initial, profile, cfg["priors"]), method="Powell",
        bounds=[(1e-8, 1 - 1e-8)] * len(names(profile)),
        options={"maxfev": int(settings["maxfev"]), "xtol": float(settings["xtol"]),
                 "ftol": float(settings["ftol"])})
    theta = transform(result.x, profile, cfg["priors"])
    return {"start": int(index), "theta": theta.tolist(), "loglike": float(_loglike(theta)),
            "success": bool(result.success), "message": str(result.message),
            "nfev": int(result.nfev)}


def optimize(cfg, case):
    if case not in {"reference", "tail_reference", "parent"}:
        raise ValueError(case)
    directory = Path(cfg["output_dir"]) / case
    directory.mkdir(parents=True, exist_ok=True)
    signature = contract(cfg)
    summary_path = directory / "mode.json"
    if summary_path.exists():
        status = json.loads(summary_path.read_text())
        if status["contract"] != signature:
            raise ValueError("Existing reference has another contract")
        return status
    profile = CASES[case][0]
    manifest, files = data_paths(cfg["data_dir"], cfg.get("native_base"))
    source = (Path(cfg["output_dir"]) / "tail/posterior/samples.csv" if profile == "double"
              else files["baseline/nested_samples_native_twisted_warp_flare.csv"])
    points, weight = _draw_table(source, profile)
    count = int(cfg["optimizer"]["starts"])
    cdf = np.cumsum(weight)
    selected = np.minimum(np.searchsorted(cdf, (np.arange(count) + .5) / count), len(points)-1)
    initials = points[selected].copy()
    # Spread duplicate seeds in the prior cube. This does not fix any warp
    # parameter and the objective remains likelihood-only, not a MAP fit.
    rng = np.random.default_rng(cfg["random_seed"] + len(names(profile)))
    for i in range(1, count):
        u = inverse(initials[i], profile, cfg["priors"])
        initials[i] = transform(np.clip(u + rng.normal(0, .015, len(u)), 1e-7, 1-1e-7),
                                profile, cfg["priors"])
    done = []
    pending = []
    for i, initial in enumerate(initials):
        path = directory / f"start_{i:03d}.json"
        if path.exists():
            item = json.loads(path.read_text())
            if item["contract"] != signature:
                raise ValueError("Reference checkpoint contract changed")
            done.append(item)
        else:
            pending.append((i, initial))
    pool = make_pool(cfg, case, maximum=count)
    try:
        iterator = pool.imap_unordered(_optimize_one, pending) if pool else map(_optimize_one, pending)
        for item in iterator:
            item["contract"] = signature
            atomic_json(directory / f"start_{item['start']:03d}.json", item)
            done.append(item)
            print(f"[P0 mode] {case} start={item['start']} logL={item['loglike']:.8g} success={item['success']}", flush=True)
    finally:
        close_pool(pool)
    converged = sorted((x for x in done if x["success"] and np.isfinite(x["loglike"])),
                       key=lambda x: x["loglike"], reverse=True)
    minimum = int(cfg["optimizer"]["minimum_converged"])
    if len(converged) < minimum:
        raise RuntimeError("Too few reference starts converged; inspect start checkpoints")
    best = converged[0]
    repeats = sum(best["loglike"] - x["loglike"] <= cfg["optimizer"]["repeat_loglike_tolerance"]
                  for x in converged)
    if repeats < minimum:
        raise RuntimeError("Reference maxima disagree across starts; increase convergence effort in a new run")
    status = {"contract": signature, "case": case, "profile": profile,
              "coordinates": CASES[case][1], "theta": best["theta"],
              "loglike": best["loglike"], "converged_starts": len(converged),
              "repeated_best_starts": int(repeats), "all_starts": done,
              "semantic_role": "parent_model_projection_not_injected_truth" if case == "parent"
                               else "all_parameters_joint_true_coordinate_likelihood_mode",
              "scientific_valid": case == "parent", "has_credible_intervals": False}
    atomic_json(summary_path, status)
    return status


def validate_mode(cfg, case):
    directory = Path(cfg["output_dir"]) / case
    mode = json.loads((directory / "mode.json").read_text())
    if mode["contract"] != contract(cfg):
        raise ValueError("Reference contract differs")
    profile = CASES[case][0]
    best = np.asarray(mode["theta"])
    centre = inverse(best, profile, cfg["priors"])
    count = int(cfg["audit"]["points"])
    rng = np.random.default_rng(cfg["random_seed"] + 17)
    points = [best] + [np.asarray(x["theta"]) for x in mode["all_starts"] if x["success"]]
    for offset in rng.normal(0, .002, (count, len(best))):
        points.append(transform(np.clip(centre + offset, 1e-7, 1-1e-7), profile, cfg["priors"]))
    points = np.asarray(points[:count])
    weights = np.full(len(points), 1 / len(points))
    status = audit_points(cfg, case, points, weights, np.ones(len(points), dtype=bool),
                          directory / "validation", source_role="joint_mode_local_and_multistart_support_not_posterior")
    mode["scientific_valid"] = True
    mode["validation"] = status
    atomic_json(directory / "mode.json", mode)
    return mode
