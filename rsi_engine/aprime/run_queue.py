"""A' pilot training queue: models x origins x seeds (PILOT_PREREG_v1, section 4).

GPU models (gru, master, cmrnet) run on the allowed GPUs with --slots jobs per GPU; LightGBM runs on CPU with at most
--cpu-jobs at a time; occupancy is read from /proc, so a restarted queue counts jobs that an earlier
queue process started.  Each job is rsi_engine.aprime.model_job with the origin's shared P_fit cache; a job whose
result.json exists is skipped, and one that has a log but no result is reported as failed and not retried.
Peak GPU memory of every GPU job is sampled from nvidia-smi.  No scoring beyond what model_job writes.
Usage: python -m rsi_engine.aprime.run_queue --out rsi_runs/aprime/pilot_001 --gpus 0,1,2,3,4 [--slots 1]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

PY = "/root/mambaforge/envs/mamba_qlib_26/bin/python"
MODELS = ("lgbm", "gru", "master", "cmrnet")
ORIGINS = ("T1", "T2", "T3")
SEEDS = (0, 1, 2023, 2024, 2025)


def gpu_memory():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    mem = {}
    for line in out.strip().splitlines():
        try:
            pid, m = (int(x) for x in line.split(","))
        except ValueError:
            continue
        mem[pid] = m
    return mem


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--cpu-jobs", type=int, default=3)
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in args.gpus.split(",")]
    jobs = [(m, o, s) for o in ORIGINS for m in args.models.split(",") for s in SEEDS]
    pending = [j for j in jobs if not (args.out / ("%s/%s/seed_%d" % j) / "result.json").exists()
               and not (args.out / ("%s/%s/seed_%d.log" % j)).exists()]
    running, peak, status = {}, {}, {}
    while pending or running:
        for key, (proc, slot, t0) in list(running.items()):
            mem = gpu_memory()
            if proc.pid in mem or any(p in mem for p in _children(proc.pid)):
                peak[key] = max(peak.get(key, 0), max(mem.get(p, 0) for p in [proc.pid] + _children(proc.pid)))
            if proc.poll() is not None:
                status[key] = {"returncode": proc.returncode, "seconds": time.time() - t0, "slot": slot,
                               "peak_gpu_mib": peak.get(key)}
                del running[key]
        used = live_slots()  # every live model_job, also those started by an earlier queue process
        for j in list(pending):
            m, o, s = j
            if m == "lgbm":
                if sum(1 for u in used if u == "cpu") >= args.cpu_jobs:
                    continue
                slot = "cpu"
            else:
                free = [g for g in gpus if used.count(g) < args.slots]
                if not free:
                    continue
                slot = free[0]
            out = args.out / m / o / ("seed_%d" % s)
            out.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, XARCH_FIT_CACHE="1", XARCH_FIT_CACHE_DIR="/dev/shm/aprime_" + o,
                       CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       OPENBLAS_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="" if slot == "cpu" else str(slot))
            log = (args.out / m / o / ("seed_%d.log" % s)).open("w")
            proc = subprocess.Popen([PY, "-m", "rsi_engine.aprime.model_job", "--model", m, "--origin", o,
                                     "--seed", str(s), "--out", str(out)], env=env, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, cwd=str(Path(__file__).resolve().parents[2]))
            key = "%s/%s/%d" % j
            running[key] = (proc, slot, time.time())
            used.append(slot)
            pending.remove(j)
        (args.out / "queue_status.json").write_text(json.dumps({"time": time.strftime("%F %T"), "pending": len(pending),
                                                                 "running": {k: str(v[1]) for k, v in running.items()},
                                                                 "finished": status}, indent=1))
        time.sleep(20)


def live_slots():
    """Slot of every running model_job process ("cpu" or the GPU index), read from /proc."""
    slots = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().split(b"\0")
            if b"rsi_engine.aprime.model_job" not in cmd:
                continue
            env = dict(kv.split(b"=", 1) for kv in (proc / "environ").read_bytes().split(b"\0") if b"=" in kv)
        except OSError:
            continue
        dev = env.get(b"CUDA_VISIBLE_DEVICES", b"").decode()
        slots.append(int(dev) if dev else "cpu")
    return slots


def _children(pid):
    try:
        return [int(c) for c in Path("/proc/%d/task/%d/children" % (pid, pid)).read_text().split()]
    except OSError:
        return []


if __name__ == "__main__":
    main()
