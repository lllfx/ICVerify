#!/usr/bin/env python3
"""Plan or explicitly rebuild P-only parent data; no model, inference or test segment.

Default mode is dependency-free and writes only a JSON plan. --execute requires
an existing numerical environment plus the repository's pinned Qlib source.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import signal
import shutil
import subprocess
from pathlib import Path
import sys
import time

if __package__:
    from .data_contract import (ROOT, PAPER, ContractError, preflight, read_calendar,
                                sha256, write_new_json, content_hash)
else:
    from data_contract import (ROOT, PAPER, ContractError, preflight, read_calendar,
                               sha256, write_new_json, content_hash)


def dataset_plan(c, root=ROOT):
    calendar = read_calendar(Path(c["provider"]) / "calendars/day.txt")
    preflight(c, root)
    b = c["blocks"]
    start_pos = calendar.index(b["P_fit"]["first"]) - c["protocol"]["data"]["lookback"] + 1
    if start_pos < 0:
        raise ContractError("Provider lacks pre-P_fit observation history")
    start = calendar[start_pos]
    end = b["P_stop"]["last"]
    fit = c["preprocessing"]["stock_fit"]
    common = {"start_time": start, "end_time": end, "fit_start_time": fit[0],
              "fit_end_time": fit[1], "instruments": "csi300",
              "infer_processors": [
                  {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
                  {"class": "Fillna", "kwargs": {"fields_group": "feature"}}]}
    stock = copy.deepcopy(common)
    stock.update({"learn_processors": [{"class": "DropnaLabel"}],
                  "label": [c["protocol"]["data"]["label"]]})
    cfg = {"class": "SpecPilotPOnlyDataset",
           "module_path": str(Path(root) / PAPER / "qlib_ext/SpecPilotPOnlyDataset.py"),
           "kwargs": {"handler": {"class": "Alpha158", "module_path": "qlib.contrib.data.handler", "kwargs": stock},
                      "segments": {name: [b[name]["first"], b[name]["last"]] for name in ("P_fit", "P_stop")},
                      "step_len": 20, "market_data_handler_config": copy.deepcopy(common),
                      "close_data_handler_config": {"start_time": start, "end_time": end, "instruments": "csi300",
                                                     "infer_processors": [{"class": "Fillna", "kwargs": {"fields_group": "feature"}}]}}}
    return {"schema_version": 1, "contract_sha256": c["contract_sha256"],
            "status": "planned_not_built", "provider": c["provider"], "dataset_config": cfg,
            "segments": {"P_fit": {"data_key": "learn", "purpose": "parent_training"},
                         "P_stop": {"data_key": "infer", "purpose": "parent_checkpoint_selection"}},
            "sample_shape": [20, 223], "forbidden_segments": ["A", "B", "C", "valid_2023", "test"],
            "training_ready": False, "training_performed": False,
            "notes": ["Handler history precedes P_fit for lookback; statistics fit only P_fit.",
                      "Target expressions may load at most five later sessions for allowed endpoint labels.",
                      "DK_L selects learning endpoints only; full DK_I feature history is preserved before sampling.",
                      "Rebuilt row counts are audited against reference, never silently assumed equal."]}


def provider_snapshot(provider, first, last):
    """Pin raw provider bytes; this does not evaluate later-period labels."""
    provider = Path(provider)
    instruments = set()
    for line in (provider / "instruments/csi300.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) < 3:
            raise ContractError("Malformed provider universe record")
        if fields[1] <= last and fields[2] >= first:
            instruments.add(fields[0].lower())
    instruments.update(["sh000300", "sh000903", "sh000905"])
    records = []
    for name in sorted(instruments):
        files = sorted((provider / "features" / name).glob("*.bin"))
        if not files:
            raise ContractError("Missing raw features: " + name)
        for path in files:
            records.append({"path": str(path.relative_to(provider)), "bytes": path.stat().st_size,
                            "sha256": sha256(path)})
    return {"files": records, "sha256": content_hash({"files": records})}


def audit_sampler(sampler, name, c, np):
    idx = sampler.get_index()
    if list(idx.names) != ["datetime", "instrument"] or idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ContractError("Invalid sampler index: " + name)
    days = idx.get_level_values("datetime").strftime("%Y-%m-%d")
    actual_days = sorted(set(days))
    if actual_days != c["blocks"][name]["dates"]:
        raise ContractError("Rebuilt date coverage differs from contract: " + name)
    counts = []
    invalid_labels = 0
    scored_row_hash = hashlib.sha256()
    for day in actual_days:
        positions = np.flatnonzero(days == day)
        batch = np.asarray(sampler[positions])
        if batch.shape != (len(positions), 20, 223):
            raise ContractError("Unexpected sampler shape: " + name)
        if not np.isfinite(batch[:, :, :-1]).all():
            raise ContractError("Nonfinite input features require a new explicit handling rule")
        labels = batch[:, -1, -1]
        finite = np.isfinite(labels)
        invalid_labels += int((~finite).sum())
        if finite.sum() < (40 if name == "P_fit" else 3) or np.std(labels[finite], ddof=1) == 0:
            raise ContractError("Too few usable rows or constant labels on " + day)
        if name == "P_fit" and not finite.all():
            raise ContractError("Learning data still contains nonfinite labels")
        for pair, valid in zip(idx[positions], finite):
            if valid:
                scored_row_hash.update((str(pair[0]) + "\t" + str(pair[1]) + "\n").encode())
        counts.append({"date": day, "rows": len(positions), "finite_labels": int(finite.sum())})
    return {"rows": len(idx), "days": len(actual_days), "daily_counts": counts,
            "nonfinite_labels": invalid_labels, "scoring_rows_sha256": scored_row_hash.hexdigest(),
            "reference_rows": c["blocks"][name]["reference_rows"],
            "reference_rows_match": len(idx) == c["blocks"][name]["reference_rows"]}


def validate_normalizer(norm, feature_count, fit_range, group):
    """Reject invalid fitted state before Fillna can hide missing source fields."""
    if (str(norm.fit_start_time)[:10], str(norm.fit_end_time)[:10]) != tuple(fit_range):
        raise ContractError("Fitted processor dates escaped P_fit: " + group)
    try:
        columns = list(norm.cols)
        location = list(norm.mean_train)
        scale = list(norm.std_train)
        if (len(columns) != feature_count or len(set(columns)) != feature_count
                or len(location) != feature_count or len(scale) != feature_count):
            raise ValueError("wrong feature dimensions or duplicate columns")
        if not all(math.isfinite(float(value)) for value in location):
            raise ValueError("nonfinite feature location")
        if not all(math.isfinite(float(value)) and float(value) > 0 for value in scale):
            raise ValueError("nonfinite or nonpositive feature scale")
    except (AttributeError, TypeError, ValueError) as exc:
        raise ContractError("Invalid fitted normalizer state for " + group + ": " + str(exc)) from None


def execute(c, plan, output):
    # No prior output can be used as an implicit resume or success marker.
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a fresh attempt directory: " + str(output))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(c["protocol"]["budget"]["cpu_threads"])
    for path in (ROOT / PAPER, ROOT / PAPER / "third_party/qlib"):
        sys.path.insert(0, str(path))
    import numpy as np
    import qlib
    import pickle
    if not Path(qlib.__file__).resolve().is_relative_to((ROOT / PAPER / "third_party/qlib").resolve()):
        raise ContractError("Imported Qlib is not the pinned vendored source")
    from qlib.utils import init_instance_by_config
    from qlib.data.dataset.handler import DataHandlerLP
    import qlib.data.dataset
    import qlib.data.dataset.processor
    from qlib.contrib.data.handler import Alpha158

    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write_new_json(output / "build_plan.json", plan)
    try:
        cfg = plan["dataset_config"]
        kwargs = cfg["kwargs"]
        snapshot = provider_snapshot(c["provider"], kwargs["handler"]["kwargs"]["start_time"], c["blocks"]["P_stop"]["last"])
        write_new_json(output / "provider_snapshot.json", snapshot)
        qlib.init(provider_uri=c["provider"], region="cn", kernels=1, log_level="WARNING")
        dataset = init_instance_by_config(cfg)
        processor_state = {"stock": dataset.handler.infer_processors,
                           "market": dataset.market_dataset.handler.infer_processors}
        for group, processors in processor_state.items():
            norms = [p for p in processors if p.__class__.__name__ == "RobustZScoreNorm"]
            if len(norms) != 1:
                raise ContractError("Expected exactly one fitted normalizer: " + group)
            norm = norms[0]
            validate_normalizer(norm, c["protocol"]["data"]["stock_features" if group == "stock" else "market_features"],
                                [c["blocks"]["P_fit"]["first"], c["blocks"]["P_fit"]["last"]], group)
        with (output / "processors.pkl").open("xb") as stream:
            pickle.dump(processor_state, stream, protocol=pickle.HIGHEST_PROTOCOL)
        results = {}
        for name, kind in [("P_fit", DataHandlerLP.DK_L), ("P_stop", DataHandlerLP.DK_I)]:
            sampler = dataset.prepare(name, col_set=["feature", "label"], data_key=kind)
            audit = audit_sampler(sampler, name, c, np)
            path = output / (name + "_sampler.pkl")
            temp = output / (name + "_sampler.pkl.partial")
            with temp.open("xb") as stream:
                pickle.dump(sampler, stream, protocol=pickle.HIGHEST_PROTOCOL)
            os.rename(temp, path)
            results[name] = {"path": path.name, "sha256": sha256(path), "data_key": kind, "audit": audit}
            del sampler
            if time.monotonic() - started > c["protocol"]["budget"]["data_build_wall_seconds"]:
                raise ContractError("Data-build wall budget exceeded")
        after = provider_snapshot(c["provider"], kwargs["handler"]["kwargs"]["start_time"], c["blocks"]["P_stop"]["last"])
        if after["sha256"] != snapshot["sha256"]:
            raise ContractError("Raw provider changed during data build")
        preflight(c)
        source_modules = [Path(qlib.data.dataset.__file__), Path(qlib.data.dataset.processor.__file__),
                          Path(sys.modules[Alpha158.__module__].__file__)]
        result = {"status": "samplers_built_pending_parent_preflight", "contract_sha256": c["contract_sha256"],
                  "segments": results, "provider_snapshot_sha256": snapshot["sha256"],
                  "processor_sha256": sha256(output / "processors.pkl"),
                  "runtime_sources": [{"path": str(p), "sha256": sha256(p)} for p in source_modules],
                  "seconds": time.monotonic() - started, "training_ready": False,
                  "test_sampler_accessed": False, "training_performed": False}
        write_new_json(output / "build_manifest.json", result)
        return result
    except Exception as exc:
        write_new_json(output / "FAILED.json", {"error": repr(exc), "training_ready": False})
        raise


def supervise(c, contract_path, output):
    """Enforce wall/virtual-memory/disk limits before building any data."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a fresh attempt directory: " + str(output))
    ancestor = output.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    budget = c["protocol"]["budget"]
    disk_cap = budget["data_build_disk_gib"] * 1024 ** 3
    if shutil.disk_usage(ancestor).free < disk_cap:
        raise ContractError("Insufficient free disk for declared data-build budget")
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(budget["cpu_threads"])
    command = [sys.executable, str(Path(__file__).resolve()), "--contract", str(Path(contract_path).resolve()),
               "--out", str(output), "--execute", "--_worker"]
    started = time.monotonic()
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        while proc.poll() is None:
            if time.monotonic() - started > budget["data_build_wall_seconds"]:
                raise ContractError("Data-build wall budget exceeded")
            used = sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) if output.exists() else 0
            if used > disk_cap:
                raise ContractError("Data-build disk budget exceeded")
            time.sleep(0.5)
        if proc.returncode:
            raise ContractError("Data-build worker failed with exit code " + str(proc.returncode))
        # Only the supervisor publishes success, after the worker has stopped
        # writing and all total-output budgets have been checked one final time.
        if time.monotonic() - started > budget["data_build_wall_seconds"]:
            raise ContractError("Data-build wall budget exceeded at completion")
        if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > disk_cap:
            raise ContractError("Data-build disk budget exceeded at completion")
        manifest = output / "build_manifest.json"
        if (output / "FAILED.json").exists() or not manifest.is_file():
            raise ContractError("Worker has no valid completion manifest")
        if json.loads(manifest.read_text())["contract_sha256"] != c["contract_sha256"]:
            raise ContractError("Worker manifest belongs to another contract")
        preflight(c)
        write_new_json(output / "SUCCESS.json", {"build_manifest_sha256": sha256(manifest),
                                               "resource_limits_verified": True})
    except BaseException as exc:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        if output.exists() and not (output / "FAILED.json").exists():
            write_new_json(output / "FAILED.json", {"error": repr(exc), "training_ready": False})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True,
                   help="JSON plan path by default; fresh attempt directory with --execute")
    p.add_argument("--execute", action="store_true", help="Explicitly build data with Qlib; does not train a model")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    try:
        c = json.loads(args.contract.read_text())
        plan = dataset_plan(c)
        if args._worker and not args.execute:
            raise ContractError("Worker mode requires explicit --execute")
        if args.execute and not args._worker:
            supervise(c, args.contract, args.out)
            return
        if args.execute:
            import resource
            cap = c["protocol"]["budget"]["data_build_host_ram_gib"] * 1024 ** 3
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
            file_cap = c["protocol"]["budget"]["data_build_disk_gib"] * 1024 ** 3
            resource.setrlimit(resource.RLIMIT_FSIZE, (file_cap, file_cap))
            result = execute(c, plan, args.out)
        else:
            write_new_json(args.out, plan)
            result = {"status": "planned_not_built", "path": str(args.out), "training_ready": False}
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ContractError, ValueError, OSError, ImportError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc), "training_ready": False}))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
