from __future__ import annotations
import argparse
import copy
from pathlib import Path
import numpy as np
import pandas as pd
from .utils import load_config, ensure_dir, write_json
from .catalogue import (
    available_catalogue_sources,
    catalogue_cache_is_current,
    embedding_cache_is_current,
    load_catalogue_from_config,
    prepare_intrinsic_catalogue,
    resolve_catalogue_source,
    embed_catalogue,
    make_flat_counterpart,
)
from .snr import compute_snr_catalogue, snr_cache_is_current
from .snr_provenance import snr_input_fingerprint
from .fisher import (
    CARTESIAN_COVARIANCE_COLUMNS,
    GALACTOCENTRIC_COVARIANCE_COLUMNS,
    OBSERVATIONAL_COVARIANCE_COLUMNS,
    __FISHER_PATCH_VERSION__,
    compute_fisher,
    configured_fisher_covariance_semantics,
    configured_fisher_prior_scale,
    fisher_config_fingerprint,
    require_measurement_likelihood_fisher_config,
)
from .coordinates import sun_position_from_config
from .selection import ensure_injection_pool
from .selection_dataset import (
    build_selection_dataset_shard,
    finalize_selection_dataset,
    prepare_selection_dataset,
    selection_dataset_config,
)
from .selection_convergence import run_selection_convergence
from .selection_support import (
    PILOT_PARAMETER_DESIGN,
    pilot_nested_dir,
    rebuild_pilot_support_from_existing,
)
from .nested import (
    combine_native_recovery,
    combine_evidence,
    prepare_nested_payload,
    require_prepared_nested_payload,
    run_nested_for_model,
    run_nested_models,
)
from .model_registry import inference_case, requested_models
from .paperfigs import make_paper_figures
from .native_morphology import make_native_recovery_analysis
from .native_flare_diagnostics import make_native_flare_diagnostic
from .native_flare_tail_diagnostics import make_native_flare_tail_diagnostic
from .native_vertical_mixture_diagnostics import (
    make_native_vertical_mixture_diagnostic,
)
from .native_age_provenance_diagnostics import (
    make_native_age_provenance_diagnostic,
)

def require_current_fisher_catalogue(path, cfg):
    contract = require_measurement_likelihood_fisher_config(cfg)
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run --stage fisher before nested inference or paper figures.")
    det = pd.read_parquet(path)
    if not catalogue_cache_is_current(det, cfg):
        raise ValueError(
            f"Fisher catalogue {path} was derived from a different raw DWD collection. "
            "Rerun embed, SNR and Fisher stages."
        )
    required = {
        *GALACTOCENTRIC_COVARIANCE_COLUMNS,
        *CARTESIAN_COVARIANCE_COLUMNS,
        *OBSERVATIONAL_COVARIANCE_COLUMNS,
        "R_true_kpc",
        "phi_true_rad",
        "Z_true_kpc",
        "R_observed_kpc",
        "phi_observed_rad",
        "Z_observed_kpc",
        "ln_distance_observed",
        "theta_observed_rad",
        "phi_ecl_observed_rad",
        "fisher_parameters",
        "fisher_config_fingerprint",
        "galactocentric_covariance_valid",
        "cartesian_covariance_valid",
        "observational_covariance_valid",
    }
    expected_parameters = list(cfg.get("fisher", {}).get("parameters", []))
    if "fdot" not in expected_parameters:
        raise ValueError("The publication configuration must include fdot in fisher.parameters.")
    for name in cfg.get("fisher", {}).get("detectors_to_compute", []):
        required.update(
            {
                f"sigma_fdot_{name}",
                f"fractional_chirp_mass_error_{name}",
                f"fractional_distance_error_{name}",
                f"chirp_mass_measurement_informative_{name}",
                f"distance_measurement_informative_{name}",
                f"formal_fisher_distance_uncertainty_{name}",
                f"distance_uncertainty_regime_{name}",
                f"delta_omega_sr_{name}",
                f"delta_omega_deg2_{name}",
                f"cov_lnD_lnD_{name}",
                f"cov_lnD_theta_{name}",
                f"cov_lnD_phi_{name}",
                f"cov_theta_theta_{name}",
                f"cov_theta_phi_{name}",
                f"cov_phi_phi_{name}",
                f"fisher_n_clipped_{name}",
                f"fisher_gamma_c_identity_pass_{name}",
                f"fisher_step_convergence_pass_{name}",
                f"distance_inference_valid_{name}",
                f"distance_relation_consistent_{name}",
                f"fisher_prior_precision_scale_{name}",
                f"fisher_covariance_semantics_{name}",
                f"fisher_information_source_{name}",
            }
        )
    missing = sorted(required.difference(det.columns))
    versions = set(det.get("fisher_schema_version", pd.Series(dtype=str)).astype(str))
    if missing or versions != {__FISHER_PATCH_VERSION__}:
        raise ValueError(
            f"Fisher catalogue {path} is incompatible with the full-coordinate likelihood. "
            f"Missing columns={missing}; schema versions={sorted(versions)}. Rerun --stage fisher."
        )
    stored_parameters = set(det["fisher_parameters"].dropna().astype(str).unique())
    expected_parameter_string = ",".join(map(str, expected_parameters))
    if stored_parameters != {expected_parameter_string}:
        raise ValueError(
            f"Fisher catalogue {path} used parameters={sorted(stored_parameters)}, "
            f"expected {expected_parameter_string!r}. Rerun --stage fisher."
        )
    stored_fingerprints = set(det["fisher_config_fingerprint"].dropna().astype(str).unique())
    if stored_fingerprints != {fisher_config_fingerprint(cfg)}:
        raise ValueError(
            f"Fisher catalogue {path} used a different observing/Fisher configuration. Rerun --stage fisher."
        )
    if "position_covariance_valid" not in det or not det.position_covariance_valid.astype(bool).all():
        raise ValueError(f"Fisher catalogue {path} contains invalid Network position covariances.")
    for name in cfg.get("fisher", {}).get("detectors_to_compute", []):
        if not det[f"fisher_gamma_c_identity_pass_{name}"].astype(bool).all():
            raise ValueError(f"Fisher catalogue {path} failed the dimensionless Gamma*C identity check for {name}.")
        if not det[f"distance_inference_valid_{name}"].astype(bool).all():
            raise ValueError(f"Fisher catalogue {path} contains invalid f/fdot/A distance inferences for {name}.")
        if not det[f"distance_relation_consistent_{name}"].astype(bool).all():
            raise ValueError(f"Fisher catalogue {path} violates the circular-GR A/f/fdot distance closure for {name}.")
        scale_column = f"fisher_prior_precision_scale_{name}"
        expected_scale = configured_fisher_prior_scale(cfg)
        stored_scale = det[scale_column].to_numpy(dtype=float)
        if not np.allclose(stored_scale, expected_scale, rtol=0.0, atol=0.0):
            raise ValueError(
                f"Fisher catalogue {path} used a different prior precision "
                f"scale for {name}. Rerun --stage fisher."
            )
        semantics = set(
            det[f"fisher_covariance_semantics_{name}"].dropna().astype(str)
        )
        if semantics != {configured_fisher_covariance_semantics(cfg)}:
            raise ValueError(
                f"Fisher catalogue {path} is not a measurement-likelihood "
                f"covariance for {name}. Rerun --stage fisher."
            )
        sources = set(
            det[f"fisher_information_source_{name}"].dropna().astype(str)
        )
        if sources != {contract["information_source"]}:
            raise ValueError(
                f"Fisher catalogue {path} does not use Gamma_data alone for "
                f"{name}. Rerun --stage fisher."
            )
    expected_sun = sun_position_from_config(cfg)
    sun_columns = ("sun_X_kpc", "sun_Y_kpc", "sun_Z_kpc")
    if not all(name in det for name in sun_columns):
        raise ValueError(f"Fisher catalogue {path} does not record the adopted solar position.")
    stored_sun = det[list(sun_columns)].to_numpy(dtype=float)
    if not np.allclose(stored_sun, expected_sun[None, :], rtol=0.0, atol=1.0e-12):
        raise ValueError(
            f"Fisher catalogue {path} was computed for a different solar position. Rerun --stage fisher."
        )
    return det


def run(
    config,
    stage,
    model=None,
    catalogue_source=None,
    shard_id=None,
):
    base_cfg=load_config(config)
    cfg=resolve_catalogue_source(base_cfg, catalogue_source)
    case=inference_case(cfg)
    if stage == 'native_analysis' and case == 'native' and requested_models(cfg) == ['matched_static_warp_flare']:
        # The 6D presentation has its own parameterization and must not call
        # the historical 8D-only diagnostics or rewrite immutable input links.
        from .native_m3_analysis import make_native_m3_analysis
        return make_native_m3_analysis(cfg)
    reuse_only=bool((cfg.get('native_comparison', {}) or {}).get('reuse_only', False))
    if reuse_only:
        if stage not in {'nested_pilot', 'selection_validate', 'nested_prepare', 'nested_model', 'nested_combine'}:
            raise ValueError(
                'Reuse-only native M3 forbids upstream/shard recomputation. '
                'Use its dedicated M3 launcher and native_analysis stage.'
            )
        from .native_reuse import check_m3_config
        check_m3_config(cfg)
    od=ensure_dir(cfg['output_dir'])
    intrinsic_path=od/'intrinsic.parquet'; embedded_path=od/'embedded.parquet'; snr_path=od/'snr_catalogue.parquet'; fisher_path=od/'detected_with_errors.parquet'
    if stage == 'paperfigs':
        # Figure assembly is read-only with respect to scientific inputs.
        # Never enter the generic cache-repair/embedding path for this stage.
        if not embedded_path.is_file():
            raise FileNotFoundError(f'Missing completed embedded cache: {embedded_path}. Restore it before drawing figures.')
        emb = pd.read_parquet(embedded_path)
        if not embedding_cache_is_current(emb, cfg):
            raise ValueError('Embedded cache is stale. Figure assembly will not rebuild scientific inputs.')
        det = require_current_fisher_catalogue(fisher_path, cfg)
        return make_paper_figures(det, None, emb, cfg, od/'paper_figures')
    if stage in ['embed','snr','fisher','selection_pool','selection_prepare','selection_shard','selection_finalize','selection','selection_validate','nested','nested_prepare','nested_pilot','paperfigs','native_analysis','native_flare_diagnostic','native_flare_tail_diagnostic','native_vertical_mixture_diagnostic','native_age_provenance_diagnostic']:
        if intrinsic_path.exists():
            intrinsic_cached = pd.read_parquet(intrinsic_path)
            if catalogue_cache_is_current(intrinsic_cached, cfg):
                intrinsic = prepare_intrinsic_catalogue(intrinsic_cached, cfg)
                cache_changed = (
                    len(intrinsic) != len(intrinsic_cached)
                    or 'source_id' not in intrinsic_cached.columns
                    or 'R_original_kpc' not in intrinsic_cached.columns
                )
            else:
                if reuse_only:
                    raise ValueError('Frozen native intrinsic cache is stale; automatic rebuilding is forbidden.')
                print('[catalogue] Raw-input fingerprint or loader version changed; rebuilding intrinsic cache.')
                intrinsic = load_catalogue_from_config(cfg)
                cache_changed = True
            if cache_changed:
                if reuse_only:
                    raise ValueError(
                        'Frozen native inputs would need cache rewriting; '
                        'refusing to modify the immutable reuse bundle.'
                    )
                print('[catalogue] Writing the validated intrinsic cache.')
                intrinsic.to_parquet(intrinsic_path, index=False)
        else:
            if reuse_only:
                raise FileNotFoundError('Frozen native intrinsic cache is missing; automatic loading/rebuilding is forbidden.')
            intrinsic=load_catalogue_from_config(cfg)
            intrinsic.to_parquet(intrinsic_path,index=False)
    if stage == 'embed':
        emb=embed_catalogue(intrinsic,cfg,seed=cfg.get('random_seed',1234)); emb.to_parquet(embedded_path,index=False); emb.to_csv(embedded_path.with_suffix('.csv'),index=False)
    if stage in ['snr','fisher','paperfigs','native_analysis']:
        reuse_embedded = False
        if embedded_path.exists():
            emb_candidate = pd.read_parquet(embedded_path)
            reuse_embedded = embedding_cache_is_current(emb_candidate, cfg)
        if reuse_embedded:
            emb = emb_candidate
        elif not reuse_embedded:
            if embedded_path.exists():
                print('[catalogue] Embedded cache belongs to an older raw input; rebuilding it.')
            emb=embed_catalogue(intrinsic,cfg,seed=cfg.get('random_seed',1234))
            emb.to_parquet(embedded_path,index=False)
            emb.to_csv(embedded_path.with_suffix('.csv'),index=False)
    if stage == 'snr':
        snr=compute_snr_catalogue(emb,cfg,snr_path); snr.to_csv(snr_path.with_suffix('.csv'),index=False)
    if stage == 'fisher':
        reuse_snr = False
        if snr_path.exists():
            snr_candidate = pd.read_parquet(snr_path)
            reuse_snr = (
                catalogue_cache_is_current(snr_candidate, cfg)
                and snr_cache_is_current(snr_candidate, cfg)
                and snr_input_fingerprint(emb) == snr_input_fingerprint(snr_candidate)
            )
        if reuse_snr:
            snr = snr_candidate
        elif not reuse_snr:
            if snr_path.exists():
                print('[catalogue] SNR cache belongs to an older raw input; recomputing it.')
            snr=compute_snr_catalogue(emb,cfg,snr_path)
        det=compute_fisher(snr,cfg,fisher_path)
    if stage == 'selection_pool':
        if selection_dataset_config(cfg)['enabled']:
            prepare_selection_dataset(intrinsic,cfg)
        else:
            ensure_injection_pool(intrinsic,cfg)
    if stage == 'selection_prepare':
        prepare_selection_dataset(intrinsic,cfg)
    if stage == 'selection_shard':
        build_selection_dataset_shard(intrinsic,cfg,shard_id)
    if stage == 'selection_finalize':
        finalize_selection_dataset(intrinsic,cfg)
    if stage in ['selection','selection_validate']:
        if stage == 'selection_validate':
            cfg = copy.deepcopy(cfg)
            cfg.setdefault('selection', {})['compute_pool_if_missing'] = False
        # Validate the much smaller observed-source Fisher catalogue before
        # loading or constructing the multi-million-row selection pool.  This
        # Fail fast before loading the multi-million-row selection pool.
        if 'det' not in locals():
            det = require_current_fisher_catalogue(fisher_path,cfg)
        inj = ensure_injection_pool(intrinsic,cfg)
        parameter_design = str(
            (((cfg.get('selection', {}) or {}).get('validation', {}) or {}).get(
                'parameter_design', ''
            ))
        ).lower()
        if parameter_design == PILOT_PARAMETER_DESIGN:
            # Validation consumes the separately submitted support pilot.  It
            # never starts an expensive nested job implicitly.
            rebuild_pilot_support_from_existing(cfg)
        run_selection_convergence(inj, det, cfg, od/'selection')
    if stage in ['nested','nested_prepare']:
        det=require_current_fisher_catalogue(fisher_path,cfg)
        inj=ensure_injection_pool(intrinsic,cfg) if cfg.get('selection',{}).get('enabled',True) else None
        nout=ensure_dir(od/'nested')
        models=requested_models(cfg)
        if stage == 'nested_prepare':
            prepare_nested_payload(
                det,
                inj,
                cfg,
                nout,
                parent_population=intrinsic,
            )
        else:
            run_nested_models(
                det,
                inj,
                cfg,
                models,
                nout,
                parent_population=intrinsic,
            )
            if case == 'native':
                combine_native_recovery(nout,models[0],strict=True)
            else:
                combine_evidence(nout,models,strict=True)
    if stage == 'nested_pilot':
        det=require_current_fisher_catalogue(fisher_path,cfg)
        validation=(
            ((cfg.get('selection',{}) or {}).get('validation',{}) or {})
        )
        pilot_uses_selection=(
            bool((cfg.get('selection',{}) or {}).get('enabled',True))
            and bool(validation.get('pilot_use_selection',False))
        )
        # Event-only pilot runs do not require the formal selection pool.
        inj=ensure_injection_pool(intrinsic,cfg) if pilot_uses_selection else None
        pout=ensure_dir(pilot_nested_dir(cfg))
        run_nested_models(
            det,
            inj,
            cfg,
            requested_models(cfg),
            pout,
            pilot=True,
            parent_population=intrinsic,
        )
    if stage == 'nested_model':
        nout=ensure_dir(od/'nested')
        payload=require_prepared_nested_payload(cfg,nout)
        run_nested_for_model(payload,None,cfg,model,nout)
    if stage == 'nested_combine':
        nout=ensure_dir(od/'nested')
        require_prepared_nested_payload(cfg,nout)
        models=requested_models(cfg)
        if case == 'native':
            combine_native_recovery(nout,models[0],strict=True)
        else:
            combine_evidence(nout,models,strict=True)
    if stage == 'native_analysis':
        if case != 'native':
            raise ValueError('native_analysis requires publication.case: native.')
        det=require_current_fisher_catalogue(fisher_path,cfg)
        make_native_recovery_analysis(
            intrinsic,
            emb,
            det,
            cfg,
            od/'native_analysis',
            od/'nested',
        )
    if stage == 'native_flare_diagnostic':
        if case != 'native':
            raise ValueError('native_flare_diagnostic requires publication.case: native.')
        det=require_current_fisher_catalogue(fisher_path,cfg)
        payload=require_prepared_nested_payload(cfg,od/'nested')
        make_native_flare_diagnostic(
            intrinsic,
            det,
            payload,
            cfg,
            od/'native_flare_diagnostic',
            od/'nested',
        )
    if stage == 'native_flare_tail_diagnostic':
        if case != 'native':
            raise ValueError('native_flare_tail_diagnostic requires publication.case: native.')
        det=require_current_fisher_catalogue(fisher_path,cfg)
        make_native_flare_tail_diagnostic(
            intrinsic,
            det,
            cfg,
            od/'native_flare_diagnostic',
        )
    if stage == 'native_vertical_mixture_diagnostic':
        if case != 'native':
            raise ValueError('native_vertical_mixture_diagnostic requires publication.case: native.')
        det=require_current_fisher_catalogue(fisher_path,cfg)
        make_native_vertical_mixture_diagnostic(
            intrinsic,
            det,
            cfg,
            od/'native_flare_diagnostic',
            od/'native_vertical_mixture_diagnostic',
        )
    if stage == 'native_age_provenance_diagnostic':
        if case != 'native':
            raise ValueError('native_age_provenance_diagnostic requires publication.case: native.')
        det=require_current_fisher_catalogue(fisher_path,cfg)
        make_native_age_provenance_diagnostic(
            intrinsic,
            det,
            cfg,
            od/'native_flare_diagnostic',
            od/'native_vertical_mixture_diagnostic',
            od/'native_age_provenance_diagnostic',
        )
    summary_name = (
        f'run_{stage}_{model}_summary.json'
        if stage == 'nested_model'
        else f'run_{stage}_summary.json'
    )
    write_json(
        {
            'finished_stage':stage,
            'model':model,
            'catalogue_source':(cfg.get('catalogue',{}) or {}).get('source_name','default'),
            'output_dir':str(od),
        },
        od/summary_name,
    )


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True)
    ap.add_argument('--stage',choices=['embed','snr','fisher','selection_pool','selection_prepare','selection_shard','selection_finalize','selection','selection_validate','nested','nested_prepare','nested_pilot','nested_model','nested_combine','native_analysis','native_flare_diagnostic','native_flare_tail_diagnostic','native_vertical_mixture_diagnostic','native_age_provenance_diagnostic','paperfigs'])
    ap.add_argument('--model',help='One configured model; required for nested_model.')
    ap.add_argument(
        '--shard-id',
        type=int,
        help='Zero-based deterministic parent-shard ID for selection_shard.',
    )
    ap.add_argument('--catalogue-source',help='Named catalogue under catalogue.sources.')
    ap.add_argument('--list-catalogue-sources',action='store_true',help='Print configured catalogue aliases and exit.')
    ap.add_argument('--list-nested-models',action='store_true',help='Print configured nested models in array-index order and exit.')
    args=ap.parse_args()
    if args.list_catalogue_sources:
        for name in available_catalogue_sources(load_config(args.config)):
            print(name)
        return
    if args.list_nested_models:
        for name in requested_models(
            resolve_catalogue_source(load_config(args.config), args.catalogue_source)
        ):
            print(name)
        return
    if args.stage is None:
        ap.error('--stage is required unless --list-nested-models is used.')
    if args.stage == 'nested_model' and not args.model:
        ap.error('--model is required for model-specific stages.')
    if args.model and args.stage != 'nested_model':
        ap.error('--model is only valid with nested_model.')
    if args.stage == 'selection_shard' and args.shard_id is None:
        ap.error('--shard-id is required with selection_shard.')
    if args.shard_id is not None and args.stage != 'selection_shard':
        ap.error('--shard-id is only valid with selection_shard.')
    run(
        args.config,
        args.stage,
        args.model,
        args.catalogue_source,
        args.shard_id,
    )

if __name__=='__main__': main()
