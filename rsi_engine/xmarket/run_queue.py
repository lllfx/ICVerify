"""Cross-market training queue: models x origins x seeds of one universe (XMARKET_PREREG_v1, section 4).

The pilot's queue (rsi_engine/aprime/run_queue.py) with three changes.  (1) Jobs are rsi_engine.xmarket.model_job on
one --universe.  (2) Runs reused from the pilot (origins.reused) are never started.  (3) Origins are worked one at a
time, in the order given: no job of a later origin starts before every job of the earlier ones has ended, because each
origin needs its own P_fit cache in /dev/shm (rsi_engine/xarch/fit_cache.py, tens of GB for CSI800) and only one should
exist at a time.  The queue does not build or delete caches; with --fit-cache it refuses to start an origin whose cache
is missing and prints the build command.
GPU models run on the allowed GPUs with --slots jobs per GPU; LightGBM runs on CPU with at most --cpu-jobs at a time;
occupancy is read from /proc and counts pilot and cross-market jobs alike.  A job whose result.json exists is skipped,
and one that has a log but no result is reported as failed and not retried.  No scoring beyond what model_job writes.
Usage: python -m rsi_engine.xmarket.run_queue --universe csi800 --origins Y2016 --out rsi_runs/xmarket/formal_001 --gpus 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from rsi_engine.aprime.run_queue import PY, _children, gpu_memory
from rsi_engine.xmarket import origins as O

MAIN_MODELS = ("lgbm", "gru", "master", "cmrnet", "timemixer", "itransformer", "duet", "lift")
SENSITIVITY_MODELS = ("lgbm_lr005", "lgbm_pilot")  # CPU only; reference arms of the sensitivity analysis
MODELS = MAIN_MODELS + SENSITIVITY_MODELS
JOB_MODULES = (b"rsi_engine.aprime.model_job", b"rsi_engine.xmarket.model_job")
ROOT = Path(__file__).resolve().parents[2]


def cache_dir(universe, origin):
    return Path("/dev/shm/xmarket_%s_%s" % (universe, origin))


def plan(universe, origins, models, seeds):
    """[(model, origin, seed)] in origin order, without the runs taken from the pilot."""
    return [(m, o, s) for o in origins for m in models for s in seeds if not O.reused(universe, o, m, s)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--universe", choices=O.UNIVERSES, required=True)
    ap.add_argument("--origins", default=",".join(O.ORIGINS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--cpu-jobs", type=int, default=3)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in O.SEEDS))
    ap.add_argument("--fit-cache", action="store_true", help="serve P_fit from the origin's /dev/shm cache")
    args = ap.parse_args()
    origins = args.origins.split(",")
    for o in origins:
        if o not in O.ORIGINS:
            raise SystemExit("unknown origin: " + o)
    base = args.out / args.universe
    base.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in args.gpus.split(",")]
    jobs = plan(args.universe, origins, args.models.split(","), [int(s) for s in args.seeds.split(",")])
    pending = [j for j in jobs if not (base / ("%s/%s/seed_%d" % j) / "result.json").exists()
               and not (base / ("%s/%s/seed_%d.log" % j)).exists()]
    running, peak, status = {}, {}, {}
    while pending or running:
        for key, (proc, slot, t0, origin) in list(running.items()):
            mem = gpu_memory()
            if proc.pid in mem or any(p in mem for p in _children(proc.pid)):
                peak[key] = max(peak.get(key, 0), max(mem.get(p, 0) for p in [proc.pid] + _children(proc.pid)))
            if proc.poll() is not None:
                status[key] = {"returncode": proc.returncode, "seconds": time.time() - t0, "slot": slot,
                               "peak_gpu_mib": peak.get(key)}
                del running[key]
        used = live_slots()  # every live model_job, also those started by another queue process
        active = {v[3] for v in running.values()} | {j[1] for j in pending}
        current = next(o for o in origins if o in active) if active else None  # the earliest unfinished origin
        for j in list(pending):
            m, o, s = j
            if o != current:
                continue
            if args.fit_cache and not (cache_dir(args.universe, o) / "meta.json").exists():
                raise SystemExit("fit cache missing for %s/%s; build it with\n  E3S_DATA=%s XARCH_FIT_CACHE_DIR=%s %s "
                                 "rsi_engine/xarch/fit_cache.py build" % (args.universe, o, O.bundle_dir(args.universe, o),
                                                                          cache_dir(args.universe, o), PY))
            if m.startswith("lgbm"):
                if sum(1 for u in used if u == "cpu") >= args.cpu_jobs:
                    continue
                slot = "cpu"
            else:
                free = [g for g in gpus if used.count(g) < args.slots]
                if not free:
                    continue
                slot = free[0]
            out = base / m / o / ("seed_%d" % s)
            out.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       OPENBLAS_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="" if slot == "cpu" else str(slot))
            env.pop("XARCH_FIT_CACHE", None)
            if args.fit_cache:
                env.update(XARCH_FIT_CACHE="1", XARCH_FIT_CACHE_DIR=str(cache_dir(args.universe, o)))
            log = (base / m / o / ("seed_%d.log" % s)).open("w")
            proc = subprocess.Popen([PY, "-m", "rsi_engine.xmarket.model_job", "--model", m, "--universe", args.universe,
                                     "--origin", o, "--seed", str(s), "--out", str(out)], env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT))
            running["%s/%s/%d" % j] = (proc, slot, time.time(), o)
            used.append(slot)
            pending.remove(j)
        (base / "queue_status.json").write_text(json.dumps({
            "time": time.strftime("%F %T"), "universe": args.universe, "current_origin": current, "pending": len(pending),
            "running": {k: str(v[1]) for k, v in running.items()}, "finished": status}, indent=1))
        time.sleep(20)


def live_slots():
    """Slot of every running model_job process ("cpu" or the GPU index), read from /proc."""
    slots = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().split(b"\0")
            if not any(m in cmd for m in JOB_MODULES):
                continue
            env = dict(kv.split(b"=", 1) for kv in (proc / "environ").read_bytes().split(b"\0") if b"=" in kv)
        except OSError:
            continue
        dev = env.get(b"CUDA_VISIBLE_DEVICES", b"").decode()
        slots.append(int(dev) if dev else "cpu")
    return slots


if __name__ == "__main__":
    main()
