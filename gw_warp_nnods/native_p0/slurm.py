from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess

from .shared import atomic_json, contract


def stages(cfg):
    result = ["prepare", "reference", "reference_check", "tail_pilot", "tail_validate",
              "tail_nested", "tail_postcheck"]
    if cfg["with_mixture_reference"]:
        result += ["tail_reference", "tail_reference_check"]
    if cfg["with_truth_posterior"]:
        result += ["truth_pilot", "truth_validate", "truth_nested", "truth_postcheck"]
    return result + ["analysis"]


def duration(cfg, stage):
    key = ("prepare" if stage == "prepare" else "analysis" if stage == "analysis" else
           "audit" if stage.endswith(("check", "validate")) else
           "pilot" if stage.endswith("pilot") else "nested" if stage.endswith("nested") else "reference")
    return cfg["slurm"][key+"_time"]


def clean_environment():
    return {k: v for k, v in os.environ.items() if not k.startswith("SBATCH_MEM")
            and k not in {"GW_WARP_MEM", "GW_WARP_ANALYSIS_MEM", "GW_WARP_CATALOGUE_SOURCE"}}


def submit(cfg, config_path, *, first="prepare"):
    ordered = stages(cfg)
    if first not in ordered:
        raise ValueError(f"Unknown/disabled stage {first}; choose {ordered}")
    root = Path(cfg["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    lock = root/".native_p0_submit_lock"
    lock.mkdir()  # Deliberately fail on a concurrent/stale submission lock.
    env = clean_environment()
    log = root/"native_p0_jobs.tsv"
    project = Path(__file__).resolve().parents[2]
    try:
        queue = subprocess.check_output(["squeue", "--noheader", "--user", os.environ.get("USER", ""),
                                         "--format=%A %T %r"], text=True, env=env)
        active = {row.split()[0]: row for row in queue.splitlines() if row.strip()}
        if log.exists():
            for line in log.read_text().splitlines():
                fields = line.split("\t")
                if len(fields) < 2 or not fields[1].isdigit() or fields[1] not in active:
                    continue
                row = active[fields[1]]
                if ("PENDING DependencyNeverSatisfied" in row and
                        os.environ.get("GW_WARP_CANCEL_STALE_DEPENDENCIES") == "1"):
                    subprocess.run(["scancel", fields[1]], check=True, env=env)
                else:
                    raise RuntimeError(f"This run already has an active job: {row}. Only its stale DependencyNeverSatisfied jobs may be cancelled with GW_WARP_CANCEL_STALE_DEPENDENCIES=1.")
        (root/"logs").mkdir(exist_ok=True)
        previous, submitted = None, []
        for stage in ordered[ordered.index(first):]:
            command = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1",
                       f"--cpus-per-task={cfg['parallel']['workers']}", f"--time={duration(cfg, stage)}",
                       f"--chdir={project}", "--export=ALL", f"--job-name=p0_{stage}",
                       f"--output={root/'logs'/(stage+'_%j.out')}",
                       f"--error={root/'logs'/(stage+'_%j.err')}"]
            for key in ("partition", "account", "qos"):
                if cfg["slurm"].get(key):
                    command.append(f"--{key}={cfg['slurm'][key]}")
            if previous:
                command.append(f"--dependency=afterok:{previous}")
            command += [str(project/"cluster/slurm_native_p0.sbatch"),
                        cfg["slurm"]["python"], str(Path(config_path).resolve()), stage, str(project)]
            answer = subprocess.check_output(command, text=True, env=env).strip()
            match = re.fullmatch(r"(\d+)(?:;[^\s;]+)?", answer)
            if not match:
                raise RuntimeError(f"Unrecognized sbatch job ID {answer!r}; inspect scheduler before resubmitting")
            previous = match.group(1)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"{stage}\t{previous}\t{datetime.now(timezone.utc).isoformat()}\t{contract(cfg)}\n")
            submitted.append({"stage": stage, "job_id": previous})
            print(f"[P0 submit] {stage}: {previous}", flush=True)
        atomic_json(root/"last_submission.json", {"contract": contract(cfg), "stages": submitted,
                    "memory_policy": "partition default; explicit and inherited SBATCH memory requests omitted"})
        return submitted
    finally:
        lock.rmdir()
