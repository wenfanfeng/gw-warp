from __future__ import annotations

import argparse
from pathlib import Path

import yaml


CONTROLLED_HYPOTHESIS_MODELS = (
    "flat",
    "matched_flare_only",
    "matched_warp_only",
    "matched_static_warp_flare",
)
NATIVE_RECOVERY_MODEL = "native_twisted_warp_flare"
NATIVE_M3_MODEL = "matched_static_warp_flare"
NATIVE_RECOVERY_MODELS = (NATIVE_RECOVERY_MODEL, NATIVE_M3_MODEL)


def inference_case(cfg) -> str:
    """Return the statistical role of the resolved catalogue.

    Controlled catalogues are compared only with the H0--H3 factorial family.
    A native catalogue is a separate data-generating case. Its eight-parameter
    recovery and optional six-parameter M3 comparison run in isolated output
    directories with independent posterior-shape audits, never as an H4.
    """
    publication = cfg.get("publication", {}) or {}
    role = str(publication.get("case", "controlled")).strip().lower()
    if role not in {"controlled", "native"}:
        raise ValueError("publication.case must be 'controlled' or 'native'.")
    return role


def hypothesis_models(cfg) -> list[str]:
    if inference_case(cfg) != "controlled":
        return []
    configured = requested_models(cfg)
    return [name for name in configured if name in CONTROLLED_HYPOTHESIS_MODELS]


def recovery_models(cfg) -> list[str]:
    if inference_case(cfg) != "native":
        return []
    configured = requested_models(cfg)
    return [name for name in configured if name in NATIVE_RECOVERY_MODELS]


def requested_models(cfg) -> list[str]:
    """Return and validate configured models in stable SLURM-array order."""
    ns = cfg.get("nested_sampling", {}) or {}
    if ns.get("run_prior_sensitivity", False):
        raise ValueError(
            "Prior-sensitivity nested variants are not part of the minimal "
            "Nature Astronomy model set."
        )
    models = list(dict.fromkeys(ns.get("models", [])))
    role = inference_case(cfg)
    if role == "controlled":
        unknown = [name for name in models if name not in CONTROLLED_HYPOTHESIS_MODELS]
        expected_order = [name for name in CONTROLLED_HYPOTHESIS_MODELS if name in models]
        if not models or unknown or models != expected_order:
            raise ValueError(
                "Controlled jobs may contain only an ordered non-empty subset of "
                "H0--H3; the former controlled flexible model is removed."
            )
    elif len(models) != 1 or models[0] not in NATIVE_RECOVERY_MODELS:
        raise ValueError(
            "A native run must contain exactly one of "
            f"{NATIVE_RECOVERY_MODELS!r}. Run native 8D and native M3 in "
            "separate directories with separate selection-shape audits; "
            "this does not authorize a native Bayes factor."
        )
    return models


def main():
    parser = argparse.ArgumentParser(description="Print configured nested models in array-index order.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--catalogue-source")
    args = parser.parse_args()
    with Path(args.config).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    from .catalogue import resolve_catalogue_source

    cfg = resolve_catalogue_source(cfg, args.catalogue_source)
    for model in requested_models(cfg):
        print(model)


if __name__ == "__main__":
    main()
