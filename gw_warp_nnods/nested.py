from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from .fisher import require_measurement_likelihood_fisher_config
from .likelihood import (
    BOUNDS,
    LIKELIHOOD_PAYLOAD_VERSION,
    LikelihoodPayload,
    audit_strict_2x2_closure,
    build_or_load_likelihood_payload,
    likelihood_config_fingerprint,
    load_likelihood_payload,
    loglike_resolved,
    model_family,
    model_label,
    model_prior_contract,
    parameter_names,
    prior_transform,
    save_likelihood_payload,
)
from .model_registry import (
    NATIVE_M3_MODEL,
    inference_case,
    requested_models,
)
from .selection import SELECTION_POOL_VERSION, selection_config_fingerprint
from .selection_support import (
    PILOT_PARAMETER_DESIGN,
    NATIVE_POSTERIOR_SHAPE_GATE_VERSION,
    SELECTION_EVIDENCE_GATE_VERSION,
    load_pilot_support_points,
    write_pilot_support_points,
)

__NESTED_PATCH_VERSION__ = (
    "measurement-likelihood-controlled4-native8-r17-selection-v25"
)

NESTED_PAYLOAD_NAME = "likelihood_payload.npz"
NESTED_MANIFEST_NAME = "nested_run_manifest.json"
DEFAULT_NLIVE = 1000
DEFAULT_DLOGZ = 0.1


def _run_prior_contract(cfg):
    contract = model_prior_contract(cfg)
    if inference_case(cfg) == "native" and requested_models(cfg) == [NATIVE_M3_MODEL]:
        # Native M3 uses the existing controlled M3 parameterization/prior,
        # but the original native data. Check both contracts explicitly.
        matched = copy.deepcopy(cfg)
        matched["publication"] = {"case": "controlled"}
        contract = {**contract, **model_prior_contract(matched)}
    return contract


def _require_selection_validation(cfg, *, allow_pilot_bypass=False):
    if not bool((cfg.get("selection", {}) or {}).get("enabled", True)):
        return {}
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    design = str(validation.get("parameter_design", "")).lower()
    if allow_pilot_bypass:
        if design != PILOT_PARAMETER_DESIGN:
            raise ValueError(
                "A selection-gate bypass is allowed only for the isolated "
                f"{PILOT_PARAMETER_DESIGN!r} pilot workflow."
            )
        return {
            "pilot_bypass": True,
            "parameter_design": design,
            "scientific_status": "not_validated_not_for_publication",
        }
    path = Path(cfg["output_dir"]) / "selection" / "selection_convergence.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run --stage selection and pass the RQMC convergence gate "
            "before preparing any posterior or evidence run."
        )
    status = json.loads(path.read_text(encoding="utf-8"))
    expected = selection_config_fingerprint(cfg)
    if (
        status.get("selection_pool_version") != SELECTION_POOL_VERSION
        or status.get("selection_config_fingerprint") != expected
    ):
        raise ValueError(
            f"Selection convergence is stale or failed; inspect {path} and do not use "
            "posterior/evidence products until it passes."
        )
    configured_models = set(requested_models(cfg))
    cross_model = len(configured_models) > 1
    absolute_precision_pass = bool(
        status.get(
            "absolute_precision_gate_pass",
            status.get("all_selection_gates_pass", False),
        )
    )
    decision_pass = bool(
        status.get("model_selection_decision_gate_pass", False)
    )
    if cross_model:
        if not (absolute_precision_pass or decision_pass):
            raise ValueError(
                f"Neither the absolute-precision nor the model-selection "
                f"decision gate passed in {path}; H0--H3 evidence is blocked."
            )
    elif not bool(status.get("all_selection_gates_pass", False)):
        raise ValueError(
            f"An enabled selection gate failed; inspect {path} and do not use "
            "posterior/evidence products until it passes."
        )
    publication_pass = bool(
        status.get(
            "publication_selection_gates_pass",
            status.get("all_selection_gates_pass", False),
        )
    )
    if not publication_pass:
        raise ValueError(
            f"Selection resolution convergence is incomplete; inspect {path}. "
            "Formal nested inference requires all configured selection gates."
        )
    validated_models = set(status.get("validated_models", []))
    if configured_models and not configured_models.issubset(validated_models):
        missing = sorted(configured_models.difference(validated_models))
        raise ValueError(
            f"Selection convergence in {path} validates only "
            f"{sorted(validated_models)}; it cannot authorize models {missing}. "
            "Run model-specific selection validation before preparing their "
            "posterior or evidence jobs."
        )
    if len(configured_models) > 1:
        expected_scope = "posterior_weighted_pairwise_log_evidence_differences"
        if (
            status.get("selection_error_gate_scope") != expected_scope
            or status.get("selection_evidence_gate_version")
            != SELECTION_EVIDENCE_GATE_VERSION
            or not bool(status.get("cross_model_evidence_authorized", False))
            or not (absolute_precision_pass or decision_pass)
        ):
            raise ValueError(
                f"Selection validation in {path} does not authorize H0--H3 "
                "Bayes factors. Obtain either the absolute-precision gate or "
                "the predeclared all-pair decision-stability gate before "
                "preparing formal models."
            )
    elif inference_case(cfg) == "native":
        if (
            status.get("selection_error_gate_scope")
            != "native_posterior_weighted_common_mode_removed_recovery_shape"
            or status.get("native_posterior_shape_gate_version")
            != NATIVE_POSTERIOR_SHAPE_GATE_VERSION
            or not bool(status.get("native_posterior_shape_gate_pass", False))
        ):
            raise ValueError(
                f"Selection validation in {path} does not contain the current "
                "native posterior-shape authorization. Rerun only native "
                "selection_validate before preparing formal inference."
            )
    return status


def _selection_posterior_domain_audit(cfg, model, posterior):
    """Confirm that the reported 95% posterior stays inside the validated box."""
    status = _require_selection_validation(cfg)
    if not status or model not in set(status.get("validated_models", [])):
        return {
            "required": False,
            "all_95pct_inside": True,
            "reason": "selection disabled or no local validation scope",
        }
    scope = status.get("validation_scope")
    if scope in {
        "configured_models_evidence_posterior_support",
        "configured_models_posterior_weighted_log_evidence",
    }:
        points = load_pilot_support_points(cfg, model)
        rows = {}
        for index, name in enumerate(parameter_names(model)):
            lower = float(np.min(points[:, index]))
            upper = float(np.max(points[:, index]))
            q2p5 = float(posterior[name]["q2p5"])
            q97p5 = float(posterior[name]["q97p5"])
            rows[name] = {
                "validated_lower": lower,
                "validated_upper": upper,
                "posterior_q2p5": q2p5,
                "posterior_q97p5": q97p5,
                "inside": bool(q2p5 >= lower and q97p5 <= upper),
            }
        return {
            "required": True,
            "all_95pct_inside": bool(
                all(row["inside"] for row in rows.values())
            ),
            "reason": (
                "formal posterior must remain inside the pilot "
                "evidence-support envelope"
            ),
            "parameters": rows,
        }
    return {
        "required": False,
        "all_95pct_inside": True,
        "reason": "selection validation is not an evidence-support gate",
    }


def _payload_from_input(det, inj, cfg, outdir) -> LikelihoodPayload:
    if isinstance(det, LikelihoodPayload):
        return det
    if isinstance(det, (str, Path)):
        return load_likelihood_payload(det)
    return build_or_load_likelihood_payload(det, inj, cfg, outdir=outdir)


def _loglike(theta, model, payload, use_selection):
    return loglike_resolved(theta, model, payload, use_selection=use_selection)


def _prior_transform(u, model):
    return prior_transform(u, model)


def _run_sampler(sampler, ns, checkpoint_file, resume):
    run_kwargs = dict(
        dlogz_init=float(ns.get("dlogz", DEFAULT_DLOGZ)),
        nlive_init=int(ns.get("nlive", DEFAULT_NLIVE)),
        maxcall=ns.get("maxcall"),
        print_progress=True,
        checkpoint_file=str(checkpoint_file),
        checkpoint_every=float(ns.get("checkpoint_every_seconds", 600.0)),
        resume=bool(resume),
    )
    for name in ("maxbatch", "n_effective"):
        if ns.get(name) is not None:
            run_kwargs[name] = ns[name]
    sampler.run_nested(**run_kwargs)


def _weighted_quantile(values, weights, quantiles):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    m = np.isfinite(values) & np.isfinite(weights) & (weights >= 0)
    values, weights = values[m], weights[m]
    if values.size == 0 or np.sum(weights) <= 0:
        return np.full(len(quantiles), np.nan)
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cdf = (np.cumsum(weights) - 0.5 * weights) / np.sum(weights)
    return np.interp(quantiles, cdf, values, left=values[0], right=values[-1])


def _posterior_parameter_summary(samples: pd.DataFrame, model: str) -> dict:
    logw = samples["logwt"].to_numpy(dtype=float)
    w = np.exp(logw - np.max(logw))
    w /= np.sum(w)
    names = parameter_names(model)
    out = {}
    for i, name in enumerate(names):
        q = _weighted_quantile(samples[f"theta{i}"].to_numpy(dtype=float), w, [0.025, 0.16, 0.5, 0.84, 0.975])
        out[name] = {
            "q2p5": float(q[0]),
            "q16": float(q[1]),
            "median": float(q[2]),
            "q84": float(q[3]),
            "q97p5": float(q[4]),
        }
    return out


def _nested_sampler_settings(cfg, *, pilot=False):
    settings = copy.deepcopy(cfg.get("nested_sampling", {}) or {})
    if pilot:
        validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
        override = validation.get("pilot_sampler", {}) or {}
        allowed = {
            "nlive",
            "dlogz",
            "maxcall",
            "maxbatch",
            "n_effective",
            "sample",
            "bound",
        }
        unknown = sorted(set(override).difference(allowed))
        if unknown:
            raise ValueError(f"Unknown selection.validation.pilot_sampler keys: {unknown}.")
        settings.update(copy.deepcopy(override))
    return settings


def _use_selection_for_run(cfg, *, pilot=False) -> bool:
    enabled = bool((cfg.get("selection", {}) or {}).get("enabled", True))
    if not enabled or not pilot:
        return enabled
    validation = ((cfg.get("selection", {}) or {}).get("validation", {}) or {})
    return bool(validation.get("pilot_use_selection", False))


def model_random_seed(cfg, model: str) -> int:
    """Return an ordering-independent, reproducible seed for one model job."""
    if model not in BOUNDS:
        raise ValueError(f"Unknown nested model {model!r}.")
    base = int(cfg.get("random_seed", 1234))
    token = f"{base}:{model}:{LIKELIHOOD_PAYLOAD_VERSION}:{__NESTED_PATCH_VERSION__}"
    return int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "little") % (2**32 - 1)


def _model_output_paths(outdir, model: str) -> dict[str, Path]:
    outdir = Path(outdir)
    return {
        "samples": outdir / f"nested_samples_{model}.csv",
        "summary": outdir / f"nested_summary_{model}.json",
        "posterior": outdir / f"posterior_summary_{model}.csv",
    }


def _completed_model_summary(
    outdir,
    model: str,
    expected_signature: str | None = None,
    *,
    pilot=False,
) -> dict | None:
    """Return a valid completed result, or None for a partial/stale result."""
    paths = _model_output_paths(outdir, model)
    if not all(paths[name].is_file() and paths[name].stat().st_size > 0 for name in ("samples", "summary", "posterior")):
        return None
    try:
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if summary.get("model") != model:
        return None
    if summary.get("likelihood_payload_version") != LIKELIHOOD_PAYLOAD_VERSION:
        return None
    if summary.get("nested_patch_version") != __NESTED_PATCH_VERSION__:
        return None
    if bool(summary.get("pilot_run", False)) != bool(pilot):
        return None
    if pilot and not all(
        (Path(outdir) / name).is_file()
        for name in (
            f"selection_support_{model}.csv",
            f"selection_support_{model}.json",
        )
    ):
        return None
    if expected_signature is not None and summary.get("nested_run_signature") != expected_signature:
        return None
    return summary


def _payload_sha256(payload: LikelihoodPayload) -> str:
    digest = hashlib.sha256()
    fields = (
        "R", "phi", "Z", "sigma_Z", "coordinate_R_samples", "coordinate_phi_samples",
        "coordinate_Z_samples", "coordinate_log_weights", "inj_R", "inj_phi",
        "inj_Z", "inj_logq_Z", "inj_pdet", "inj_parent_index",
        "inj_scramble_index",
    )
    for name in fields:
        value = getattr(payload, name)
        digest.update(name.encode("utf-8"))
        if value is None:
            digest.update(b"<none>")
            continue
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(memoryview(array).cast("B"))
    digest.update(str(payload.coordinate_marginalization_method).encode("utf-8"))
    digest.update(str(payload.coordinate_covariance_semantics).encode("utf-8"))
    digest.update(str(payload.parent_prior_method).encode("utf-8"))
    digest.update(str(payload.config_fingerprint).encode("utf-8"))
    digest.update(
        np.asarray(
            [
                payload.inj_stable_sum,
            ],
            dtype=np.float64,
        ).tobytes()
    )
    digest.update(
        np.asarray(
            [
                payload.n_inj_total,
                payload.alpha_chunk_size,
                payload.coordinate_source_chunk_size,
                payload.n_resolved_before_quality,
                payload.n_resolved_after_quality,
            ],
            dtype=np.int64,
        ).tobytes()
    )
    return digest.hexdigest()


def _model_run_signature(cfg, model: str, payload_sha256: str, *, pilot=False) -> str:
    ns = _nested_sampler_settings(cfg, pilot=pilot)
    par = ns.get("parallel", {}) or {}
    settings = {
        "nested_patch_version": __NESTED_PATCH_VERSION__,
        "likelihood_payload_version": LIKELIHOOD_PAYLOAD_VERSION,
        "payload_sha256": payload_sha256,
        "model": model,
        "seed": model_random_seed(cfg, model),
        "nlive": int(ns.get("nlive", DEFAULT_NLIVE)),
        "dlogz": float(ns.get("dlogz", DEFAULT_DLOGZ)),
        "maxcall": ns.get("maxcall"),
        "bound": ns.get("bound", "multi"),
        "sample": ns.get("sample", "rwalk"),
        "model_priors": _run_prior_contract(cfg),
        "workers": int(par.get("workers", 1)),
        "queue_size": int(par.get("queue_size", par.get("workers", 1))),
        "selection_enabled": _use_selection_for_run(cfg, pilot=pilot),
        "multiprocessing_start_method": (cfg.get("parallel", {}) or {}).get("start_method"),
        "run_mode": "pilot_not_for_publication" if pilot else "formal",
    }
    # Preserve existing formal run signatures when these optional dynamic-run
    # controls are absent, while still isolating a deliberately short pilot.
    for name in ("maxbatch", "n_effective"):
        if ns.get(name) is not None:
            settings[name] = ns[name]
    serial = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serial.encode("utf-8")).hexdigest()


def _nested_manifest(outdir) -> dict:
    path = Path(outdir) / NESTED_MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run --stage nested_prepare first.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Nested manifest {path} is not valid JSON; rerun nested_prepare.") from exc


def prepare_nested_payload(
    det,
    inj,
    cfg,
    outdir,
    *,
    pilot=False,
    parent_population=None,
) -> Path:
    """Build the immutable likelihood payload once before model-array jobs."""
    prior_contract = _run_prior_contract(cfg)
    selection_validation = _require_selection_validation(
        cfg,
        allow_pilot_bypass=pilot,
    )
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    frozen_reuse = None
    if (cfg.get("native_comparison", {}) or {}).get("reuse_only", False):
        from .native_reuse import frozen_native_payload
        payload, frozen_reuse = frozen_native_payload(cfg)
    else:
        payload = build_or_load_likelihood_payload(
            det,
            inj,
            cfg,
            outdir=outdir,
            parent_population=parent_population,
        )
    payload_path = outdir / NESTED_PAYLOAD_NAME
    # Always materialize the canonical shared path even if a user supplied a
    # separate likelihood_cache.path in the configuration.
    save_likelihood_payload(payload, payload_path)
    # Round-trip validation catches truncated shared files before 11 jobs start.
    validated = load_likelihood_payload(payload_path)
    models = requested_models(cfg)
    payload_sha256 = _payload_sha256(validated)
    role = inference_case(cfg)
    closure = audit_strict_2x2_closure() if role == "controlled" else {
        "all_closed": True,
        "status": "not_applicable_to_native_recovery",
    }
    if role == "controlled":
        (outdir / "strict_2x2_closure_audit.json").write_text(
            json.dumps(closure, indent=2), encoding="utf-8"
        )
    manifest = {
        "nested_patch_version": __NESTED_PATCH_VERSION__,
        "likelihood_payload_version": LIKELIHOOD_PAYLOAD_VERSION,
        "payload_path": str(payload_path),
        "resolved_source_count": int(len(validated.R)),
        "selection_injection_count": int(validated.n_inj_total),
        "payload_sha256": payload_sha256,
        "coordinate_marginalization_method": validated.coordinate_marginalization_method,
        "coordinate_covariance_semantics": validated.coordinate_covariance_semantics,
        "parent_prior_method": validated.parent_prior_method,
        "likelihood_config_fingerprint": validated.config_fingerprint,
        "resolved_source_count_before_quality": int(validated.n_resolved_before_quality),
        "resolved_source_count_after_quality": int(validated.n_resolved_after_quality),
        "models": models,
        "inference_case": role,
        "model_count": len(models),
        "model_seeds": {model: model_random_seed(cfg, model) for model in models},
        "model_run_signatures": {
            model: _model_run_signature(
                cfg,
                model,
                payload_sha256,
                pilot=pilot,
            )
            for model in models
        },
        "strict_2x2_closure": closure,
        "model_prior_contract": prior_contract,
        "selection_convergence": selection_validation,
        "selection_used_in_likelihood": _use_selection_for_run(
            cfg,
            pilot=pilot,
        ),
        "pilot_run": bool(pilot),
        "scientific_status": (
            "pilot_only_not_for_publication"
            if pilot
            else "formal_selection_validated"
        ),
    }
    if frozen_reuse is not None:
        manifest["native_frozen_payload_reuse"] = frozen_reuse
    (outdir / NESTED_MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[nested:prepare] validated {payload_path} for {len(models)} model jobs")
    return payload_path


def require_prepared_nested_payload(cfg, outdir, *, pilot=False) -> LikelihoodPayload:
    outdir = Path(outdir)
    payload_path = outdir / NESTED_PAYLOAD_NAME
    manifest_path = outdir / NESTED_MANIFEST_NAME
    if not payload_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing prepared nested payload or manifest in {outdir}. "
            "Run --stage nested_prepare first."
        )
    payload = load_likelihood_payload(payload_path)
    covariance_contract = require_measurement_likelihood_fisher_config(cfg)
    _require_selection_validation(cfg, allow_pilot_bypass=pilot)
    manifest = _nested_manifest(outdir)
    if bool(manifest.get("pilot_run", False)) != bool(pilot):
        raise ValueError("Nested manifest pilot/formal mode mismatch; rerun payload preparation.")
    expected_models = requested_models(cfg)
    if manifest.get("nested_patch_version") != __NESTED_PATCH_VERSION__:
        raise ValueError("Nested manifest was made by an incompatible code version; rerun nested_prepare.")
    if manifest.get("likelihood_payload_version") != LIKELIHOOD_PAYLOAD_VERSION:
        raise ValueError("Nested manifest has an incompatible likelihood version; rerun nested_prepare.")
    if (
        payload.coordinate_covariance_semantics
        != covariance_contract["covariance_semantics"]
        or manifest.get("coordinate_covariance_semantics")
        != payload.coordinate_covariance_semantics
    ):
        raise ValueError(
            "Nested payload is not based on measurement-likelihood Fisher "
            "covariance; rerun Fisher and nested_prepare."
        )
    if (
        payload.config_fingerprint != likelihood_config_fingerprint(cfg)
        or manifest.get("likelihood_config_fingerprint") != payload.config_fingerprint
    ):
        raise ValueError(
            "Likelihood or numerical-integration settings changed after payload preparation; "
            "rerun nested_prepare."
        )
    if manifest.get("models") != expected_models:
        raise ValueError(
            "Nested model list changed after payload preparation; rerun nested_prepare before model jobs."
        )
    if int(manifest.get("resolved_source_count", -1)) != len(payload.R):
        raise ValueError("Nested payload/manifest source counts disagree; rerun nested_prepare.")
    payload_sha256 = _payload_sha256(payload)
    if manifest.get("payload_sha256") != payload_sha256:
        raise ValueError("Nested payload content differs from its manifest; rerun nested_prepare.")
    signatures = manifest.get("model_run_signatures", {})
    if set(signatures) != set(expected_models):
        raise ValueError("Nested manifest lacks model run signatures; rerun nested_prepare.")
    expected_signatures = {
        model: _model_run_signature(
            cfg,
            model,
            payload_sha256,
            pilot=pilot,
        )
        for model in expected_models
    }
    if signatures != expected_signatures:
        raise ValueError(
            "Nested sampler settings or random seed changed after payload preparation; rerun nested_prepare."
        )
    return payload


def run_nested_for_model(det, inj, cfg, model, outdir, *, pilot=False):
    import dynesty
    from dynesty.pool import Pool as DynestyPool

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if model not in requested_models(cfg):
        raise ValueError(f"Model {model!r} is not enabled in nested_sampling.models.")
    paths = _model_output_paths(outdir, model)
    ns = _nested_sampler_settings(cfg, pilot=pilot)
    manifest = _nested_manifest(outdir)
    if bool(manifest.get("pilot_run", False)) != bool(pilot):
        raise ValueError("Nested model run does not match the prepared pilot/formal mode.")
    expected_signature = (manifest.get("model_run_signatures") or {}).get(model)
    if not expected_signature:
        raise ValueError(f"Nested manifest does not contain a run signature for {model}; rerun nested_prepare.")
    # A checkpoint belongs to one exact payload/sampler configuration. Keeping
    # the run signature in its name prevents a changed configuration from
    # accidentally restoring an otherwise valid but scientifically stale run.
    paths["checkpoint"] = outdir / f"nested_checkpoint_{model}_{expected_signature[:12]}.save"
    if bool(ns.get("skip_completed_models", True)):
        completed = _completed_model_summary(
            outdir,
            model,
            expected_signature,
            pilot=pilot,
        )
        if completed is not None:
            print(f"[nested] {model}: complete compatible outputs already exist; skipping")
            return completed
    payload = _payload_from_input(det, inj, cfg, outdir)
    par = ns.get("parallel", {})
    workers = int(par.get("workers", 1))
    queue_size = int(par.get("queue_size", workers))
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated is not None and workers > int(allocated):
        raise RuntimeError(
            f"nested_sampling.parallel.workers={workers} exceeds SLURM_CPUS_PER_TASK={allocated}."
        )
    use_selection = _use_selection_for_run(cfg, pilot=pilot)
    ndim = len(BOUNDS[model])

    requested_start = (cfg.get("parallel", {}) or {}).get("start_method")
    current_start = mp.get_start_method(allow_none=True)
    if requested_start and current_start is None:
        if requested_start not in mp.get_all_start_methods():
            raise ValueError(f"Unsupported multiprocessing start method {requested_start!r} on this platform.")
        mp.set_start_method(requested_start)
        current_start = requested_start
    elif requested_start and current_start != requested_start:
        print(
            f"[nested] warning: multiprocessing already uses {current_start!r}; "
            f"configured {requested_start!r} could not be applied"
        )

    seed = model_random_seed(cfg, model)
    checkpoint = paths["checkpoint"]
    resume = bool(ns.get("resume_from_checkpoint", True)) and checkpoint.is_file()
    print(
        f"[nested] {model}: {workers} worker(s), seed={seed}, "
        f"checkpoint={'resume' if resume else 'new'}"
    )
    with DynestyPool(
        workers,
        _loglike,
        _prior_transform,
        logl_args=(model, payload, use_selection),
        ptform_args=(model,),
    ) as pool:
        if resume:
            try:
                sampler = dynesty.DynamicNestedSampler.restore(str(checkpoint), pool=pool)
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot restore checkpoint {checkpoint}. Keep it for diagnosis, or move it aside "
                    "and resubmit this model to start a new run."
                ) from exc
        else:
            sampler = dynesty.DynamicNestedSampler(
                pool.loglike,
                pool.prior_transform,
                ndim,
                nlive=int(ns.get("nlive", DEFAULT_NLIVE)),
                bound=ns.get("bound", "multi"),
                sample=ns.get("sample", "rwalk"),
                pool=pool,
                queue_size=queue_size,
                rstate=np.random.default_rng(seed),
            )
        _run_sampler(sampler, ns, checkpoint, resume)
        res = sampler.results

    names = parameter_names(model)
    samples = pd.DataFrame(res.samples, columns=[f"theta{i}" for i in range(ndim)])
    for i, name in enumerate(names):
        samples[name] = samples[f"theta{i}"]
    samples["logwt"] = res.logwt
    samples["logl"] = res.logl
    samples.to_csv(paths["samples"], index=False)

    posterior = _posterior_parameter_summary(samples, model)
    selection_domain_audit = (
        {
            "required": True,
            "all_95pct_inside": False,
            "reason": "pilot run is never a publication-valid posterior",
        }
        if pilot
        else _selection_posterior_domain_audit(cfg, model, posterior)
    )
    manifest_scientific_status = str(
        manifest.get("scientific_status", "unknown")
    )
    summary = {
        "model": model,
        "model_label": (
            "native M3 comparison: fixed-phase warp + polynomial flare"
            if inference_case(cfg) == "native" and model == NATIVE_M3_MODEL
            else model_label(model)
        ),
        "model_family": model_family(model),
        "evidence_channel": (
            "resolved_parent_prior_logdistance_Fisher_pilot_without_selection"
            if pilot and not use_selection
            else "resolved_selection_corrected_parent_prior_logdistance_Fisher"
        ),
        "logz": float(res.logz[-1]),
        "logzerr": float(res.logzerr[-1]),
        "niter": int(getattr(res, "niter", len(res.logl))),
        "nlive": int(ns.get("nlive", DEFAULT_NLIVE)),
        "dlogz": float(ns.get("dlogz", DEFAULT_DLOGZ)),
        "maxbatch": ns.get("maxbatch"),
        "n_effective_target": ns.get("n_effective"),
        "parallel_workers": workers,
        "multiprocessing_start_method": current_start,
        "random_seed": seed,
        "checkpoint_resumed": resume,
        "checkpoint_file": paths["checkpoint"].name,
        "checkpoint_every_seconds": float(ns.get("checkpoint_every_seconds", 600.0)),
        "nested_patch_version": __NESTED_PATCH_VERSION__,
        "nested_run_signature": expected_signature,
        "dynesty_version": str(getattr(dynesty, "__version__", "unknown")),
        "inference_case": inference_case(cfg),
        "coordinate_marginalization_method": payload.coordinate_marginalization_method,
        "coordinate_covariance_semantics": payload.coordinate_covariance_semantics,
        "parent_prior_method": payload.parent_prior_method,
        "likelihood_config_fingerprint": payload.config_fingerprint,
        "resolved_source_count_before_quality": int(payload.n_resolved_before_quality),
        "resolved_source_count_after_quality": int(payload.n_resolved_after_quality),
        "coordinate_integration_nodes": int(payload.coordinate_R_samples.shape[1]) if payload.has_coordinate_samples else 0,
        "likelihood_payload_version": LIKELIHOOD_PAYLOAD_VERSION,
        "model_prior_contract": _run_prior_contract(cfg),
        "posterior_parameters": posterior,
        "selection_validation_domain_audit": selection_domain_audit,
        "selection_used_in_likelihood": use_selection,
        "pilot_run": bool(pilot),
        "scientific_valid": bool(
            not pilot
            and manifest_scientific_status == "formal_selection_validated"
            and selection_domain_audit["all_95pct_inside"]
        ),
        "scientific_status": (
            "pilot_only_not_for_publication"
            if pilot
            else manifest_scientific_status
        ),
    }
    # The summary is deliberately written after both data tables. Its presence
    # is therefore the completion marker used by safe array-job resubmission.

    rows = []
    for name, q in posterior.items():
        rows.append({"model": model, "parameter": name, **q})
    pd.DataFrame(rows).to_csv(paths["posterior"], index=False)
    if pilot:
        write_pilot_support_points(
            samples,
            model,
            cfg,
            outdir,
            nested_run_signature=expected_signature,
            likelihood_payload_version=LIKELIHOOD_PAYLOAD_VERSION,
            nested_patch_version=__NESTED_PATCH_VERSION__,
            selection_used_in_likelihood=use_selection,
        )
    # The summary is the completion marker and is written only after the
    # samples, posterior table, and (for pilot runs) selection-support files.
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_nested_models(
    det,
    inj,
    cfg,
    models,
    outdir,
    *,
    pilot=False,
    parent_population=None,
):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    payload_path = prepare_nested_payload(
        det,
        inj,
        cfg,
        outdir,
        pilot=pilot,
        parent_population=parent_population,
    )
    payload = load_likelihood_payload(payload_path)

    summaries = []
    for model in models:
        summaries.append(
            run_nested_for_model(
                payload,
                None,
                cfg,
                model,
                outdir,
                pilot=pilot,
            )
        )
    return summaries


def combine_evidence(outdir, models, strict=True):
    rows = []
    failures = []
    manifest = _nested_manifest(outdir)
    signatures = manifest.get("model_run_signatures", {})
    if strict and set(signatures) != set(models):
        raise ValueError("Nested manifest model signatures do not match the requested evidence table.")
    for model in models:
        summary = _completed_model_summary(outdir, model, signatures.get(model))
        if summary is None:
            failures.append(model)
        else:
            if not bool(summary.get("scientific_valid", True)):
                failures.append(f"{model} (posterior outside selection-validation domain)")
            else:
                rows.append(summary)
    if failures and strict:
        raise FileNotFoundError(
            "Cannot combine nested evidence: missing, partial, or incompatible outputs for "
            + ", ".join(failures)
            + ". Resubmit only the failed SLURM array tasks, then rerun nested_combine."
        )
    tab = pd.DataFrame(rows)
    if len(tab) == 0:
        return tab

    tab["delta_logZ"] = tab["logz"] - tab["logz"].max()
    best_err = float(tab.loc[tab["logz"].idxmax(), "logzerr"])
    tab["delta_logZ_err"] = np.sqrt(tab["logzerr"].to_numpy(float) ** 2 + best_err**2)
    tab = tab.sort_values("logz", ascending=False).reset_index(drop=True)
    tab.to_csv(Path(outdir) / "evidence_table.csv", index=False)

    pairs = []
    for _, a in tab.iterrows():
        for _, b in tab.iterrows():
            same = a["model"] == b["model"]
            pairs.append({
                "model_i": a["model"],
                "model_j": b["model"],
                "model_i_label": a["model_label"],
                "model_j_label": b["model_label"],
                "lnB_ij": 0.0 if same else a["logz"] - b["logz"],
                # A model relative to itself is an identity, not the difference
                # of two independent numerical integrations.
                "lnB_ij_err": 0.0 if same else float(np.sqrt(a["logzerr"] ** 2 + b["logzerr"] ** 2)),
            })
    pd.DataFrame(pairs).to_csv(Path(outdir) / "bayes_factors_pairwise.csv", index=False)
    return tab


def combine_native_recovery(outdir, model, strict=True):
    """Validate one native recovery without creating an evidence forest."""
    outdir = Path(outdir)
    manifest = _nested_manifest(outdir)
    if manifest.get("inference_case") != "native":
        raise ValueError("Native recovery combine received a controlled manifest.")
    signature = (manifest.get("model_run_signatures") or {}).get(model)
    summary = _completed_model_summary(outdir, model, signature)
    if summary is None or not bool(summary.get("scientific_valid", False)):
        if strict:
            raise FileNotFoundError(
                "Native recovery is missing, incomplete, incompatible, or outside "
                "the validated selection domain; resubmit its single nested job."
            )
        return {}
    status = {
        "inference_case": "native",
        "model": model,
        "model_dimension": len(parameter_names(model)),
        "scientific_valid": True,
        "evidence_comparison_performed": False,
        "summary_file": f"nested_summary_{model}.json",
        "samples_file": f"nested_samples_{model}.csv",
        "posterior_file": f"posterior_summary_{model}.csv",
    }
    (outdir / "native_recovery_nested_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status
