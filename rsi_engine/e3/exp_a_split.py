"""Experiment A v2.3: calibration/evaluation independence for the order-of-days null (EXP_A_DESIGN_v2 section v2.3).

For each of the 252 splits of the ten order-of-days null seeds into five calibration and five evaluation seeds:
sigma0 from the calibration seeds' per-seed mean promotion-window gains (SD / sqrt(5)); on the evaluation seeds, a
mixed-window block bootstrap (b = 10, N = 349, blocks inside one window, the same days for all five seeds); false
promotion at zero gain and detection at 0.010 and 0.015 under F (HAC lower bound > delta + 2 sigma0).  The in-sample
(internal) calibration uses all ten seeds for sigma0.  CPU only; no sealed data; no candidate results.
Usage: python exp_a_split.py <out json> [--reps 200] [--workers 48]
"""
import argparse
import itertools
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys

os.environ.setdefault("E3S_DATA", "/data/rsi_export/e3_struct_v3/evaluator")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from rsi_engine.e1 import rules as R
import exp_a_power as V1
import exp_a_v2 as V2

GAINS = (0.0, 0.010, 0.015)
W = {}


def split_job(job):
    k, cal, ev, reps = job
    pool = W["pool"]
    s0 = float(np.std([pool[s]["PROM"].mean() for s in cal], ddof=1) / np.sqrt(len(cal)))
    rng = np.random.default_rng([V2.SEED, 13, k])
    lbs = []
    for _ in range(reps):
        X, _ = V2.draw(pool, list(ev), 349, 10, rng, V1.WINDOWS)
        lbs.append(R.hac_lower(V2.Arr(X.mean(axis=0)), np.arange(349)))
    lbs = np.array(lbs)
    return {"split": k, "calibration": list(cal), "evaluation": list(ev), "sigma0": s0, "margin": R.DELTA + 2 * s0,
            "rates": {str(g): float(np.mean(lbs + g > R.DELTA + 2 * s0)) for g in GAINS}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    pools, _ = V1.null_pool()
    W["pool"] = pools["data_order"]
    seeds = sorted(W["pool"])
    splits = [(i, c, tuple(s for s in seeds if s not in c)) for i, c in enumerate(itertools.combinations(seeds, 5))]
    with Pool(args.workers) as p:
        res = p.map(split_job, [(i, c, e, args.reps) for i, c, e in splits], chunksize=1)
    summary = {g: {"mean": float(np.mean([r["rates"][g] for r in res])),
                   "p05": float(np.quantile([r["rates"][g] for r in res], 0.05)),
                   "p95": float(np.quantile([r["rates"][g] for r in res], 0.95))} for g in map(str, GAINS)}
    margins = [r["margin"] for r in res]
    out = {"n_splits": len(res), "reps_per_split": args.reps, "margin_quantiles": [float(np.quantile(margins, q)) for q in (0.05, 0.5, 0.95)],
           "in_sample_margin": float(R.DELTA + 2 * np.std([W["pool"][s]["PROM"].mean() for s in seeds], ddof=1) / np.sqrt(5)),
           "summary_by_gain": summary, "splits": res}
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "splits"}, indent=1))


if __name__ == "__main__":
    main()
