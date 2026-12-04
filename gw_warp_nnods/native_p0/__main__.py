from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback

from .shared import (atomic_json, configure, contract, data_paths, export_shared,
                     load_config, prepare)


def run_stage(cfg, stage):
    from .runner import optimize, sample, run_audit, validate_mode
    if stage == "prepare":
        return prepare(cfg)
    if stage == "reference":
        optimize(cfg, "parent")
        return optimize(cfg, "reference")
    if stage == "reference_check":
        return validate_mode(cfg, "reference")
    if stage == "tail_reference":
        return optimize(cfg, "tail_reference")
    if stage == "tail_reference_check":
        return validate_mode(cfg, "tail_reference")
    if stage == "analysis":
        from .report import analyze
        return analyze(cfg)
    case, operation = stage.split("_", 1)
    if case not in {"tail", "truth"}:
        raise ValueError(stage)
    if case == "truth" and not cfg["with_truth_posterior"]:
        raise ValueError("Optional truth posterior was not enabled during configuration")
    if operation in {"pilot", "nested"}:
        return sample(cfg, case, pilot=operation == "pilot")
    if operation in {"validate", "postcheck"}:
        return run_audit(cfg, case, final=operation == "postcheck")
    raise ValueError(stage)


def main(argv=None):
    p = argparse.ArgumentParser(description="Formal native P0 inference with preserved native8 inputs")
    subs = p.add_subparsers(dest="command", required=True)
    s = subs.add_parser("export")
    for key in ("source", "source-config", "destination"):
        s.add_argument("--"+key, required=True)
    s.add_argument("--delta-zip")
    s.add_argument("--full-zip")
    s = subs.add_parser("configure")
    for key in ("data-dir", "output-root", "config"):
        s.add_argument("--"+key, required=True)
    s.add_argument("--native-base")
    s.add_argument("--workers", type=int, default=64)
    for key in ("partition", "account", "qos"):
        s.add_argument("--"+key, default="")
    s.add_argument("--python")
    s.add_argument("--with-truth-posterior", action="store_true")
    for command in ("check", "run", "submit", "status"):
        s = subs.add_parser(command)
        s.add_argument("--config", required=True)
        if command == "check":
            s.add_argument("--deep", action="store_true")
        if command == "run":
            s.add_argument("--stage", required=True)
        if command == "submit":
            s.add_argument("--from", dest="first", default="prepare")
    args = p.parse_args(argv)
    if args.command == "export":
        result = export_shared(args.source, args.source_config, args.destination,
                               delta_zip=args.delta_zip, full_zip=args.full_zip)
        print(json.dumps({"schema": result["schema"], "selected_count": result["selected_count"],
                          "parent_count": result["parent_count"], "external_files": len(result["external_files"])}))
        return
    if args.command == "configure":
        configure(args.data_dir, args.output_root, args.config, native_base=args.native_base,
                  workers=args.workers, partition=args.partition, account=args.account, qos=args.qos,
                  python=args.python, with_truth_posterior=args.with_truth_posterior)
        print(f"Configured new run: {args.config}")
        return
    cfg = load_config(args.config)
    if args.command == "check":
        from .event_audit import METHOD, input_paths
        manifest, files = data_paths(cfg["data_dir"], cfg.get("native_base"), deep=args.deep)
        input_paths(cfg, manifest)
        print(json.dumps({"pass": True, "deep": args.deep, "files": len(files), "contract": contract(cfg),
                          "selected": manifest["selected_count"], "parents": manifest["parent_count"],
                          "event_audit_method": METHOD}))
    elif args.command == "status":
        root = Path(cfg["output_dir"])
        for path in sorted(root.glob("stage_status/*.json")):
            value = json.loads(path.read_text())
            print(f"{path.stem}: {value['state']} {value.get('error', '')}")
    elif args.command == "submit":
        from .event_audit import input_paths
        from .slurm import submit
        manifest, _ = data_paths(cfg["data_dir"], cfg.get("native_base"))
        input_paths(cfg, manifest)
        submit(cfg, args.config, first=args.first)
    else:
        from .slurm import stages
        if args.stage not in stages(cfg):
            raise ValueError(f"Unknown/disabled stage {args.stage}")
        status = {"stage": args.stage, "contract": contract(cfg), "state": "running",
                  "started_utc": datetime.now(timezone.utc).isoformat()}
        path = Path(cfg["output_dir"])/"stage_status"/(args.stage+".json")
        atomic_json(path, status)
        try:
            run_stage(cfg, args.stage)
        except BaseException as error:
            status.update(state="failed_or_interrupted", error=f"{type(error).__name__}: {error}",
                          traceback=traceback.format_exc())
            atomic_json(path, status)
            raise
        status.update(state="complete", finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(path, status)


if __name__ == "__main__":
    main()
