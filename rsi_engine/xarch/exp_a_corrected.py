"""Method correction of Experiment A and the MASTER replication (external code review, 2026-11-13).

Two defects of the frozen code (rsi_engine/e3/exp_a_power.py, exp_a_v2.py), both kept unchanged for the record:
  1. A1/A6 add the gain g to the raw null differences, whose resampled five-seed mean is not zero (MASTER independent
     seeds: +0.0033 over the 725 days), so the simulated true gain was g plus the pool mean.  Here every null kind is
     centred by one constant per analysis cell, the exact expectation of the resampled seed mean for that cell's
     windows, block length and series length (including the truncated last block), so that the generated five-seed
     mean is zero in expectation and g is the true gain in every cell (second review, 2026-11-13: one constant for all
     cells was not enough).  Seed and window deviations are kept, so seed and market-state heterogeneity
     remain in the noise; with exactly five seeds the estimand is the gain of those five seeds.
  2. A2r subtracted the full mean long-run variance (common plus idiosyncratic) from the variance of seed means; the
     common daily component cancels between seeds, so the seed variance was biased down by omega_common / T
     (rsi_engine/e3/test_a2r_estimator.py).  Here the seed variance is net of the idiosyncratic part only.
sigma0 (spread of per-seed mean gains) is unaffected.  CPU only; development data only; no sealed data.
Usage: python exp_a_corrected.py <out dir> {truth,a1,a6,a2r,a2r_sens,split} --arch {cmr,master} [--groups evaluation|all]
       [--reps N] [--workers 100]
"""
import argparse
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys

os.environ.setdefault("E3S_DATA", "/data/rsi_export/e3_struct_v3/evaluator")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "rsi_engine/e3", ROOT / "rsi_engine/xarch", ROOT):
    sys.path.insert(0, str(p))
import numpy as np
import exp_a_power as V1
import exp_a_v2 as V2
import exp_a_master as M

REPS = {"truth": 2000, "a1": 2000, "a6": 2000, "a2r": 2000, "a2r_sens": 1000, "split": 200}


BLOCK = 10  # primary block length of exp_a_v2.draw
N_DEFAULT = 349


def expected_mean(x_by_window, windows, b=BLOCK, n=N_DEFAULT):
    """Exact expectation of the mean of an exp_a_v2.draw series of length n built from the seed-mean series x: block
    starts are uniform over the M valid starts of `windows`; with n = q b + r, q full blocks and the first r days of
    one more block are kept, so E = (q sum_j sum_{k<b} x[j+k] + sum_j sum_{k<r} x[j+k]) / (n M)."""
    q, r = divmod(n, b)
    full = part = 0.0
    m_starts = 0
    for w in windows:
        x = np.asarray(x_by_window[w], dtype=float)
        cs = np.concatenate([[0.0], np.cumsum(x)])
        st = np.arange(len(x) - b + 1)
        full += (cs[st + b] - cs[st]).sum()
        part += (cs[st + r] - cs[st]).sum()
        m_starts += len(st)
    if r == 0:
        return float(q * full / (n * m_starts))
    if q == 0 or n > q * b + r:
        raise ValueError("unsupported draw length")
    return float((q * full + part) / (n * m_starts))


def seed_mean(pool):
    seeds = list(pool)
    return {w: np.mean([pool[s][w] for s in seeds], axis=0) for w in V1.WINDOWS}


def shift_pool(pool, c):
    return {s: {w: v[w] - c for w in V1.WINDOWS} for s, v in pool.items()}


def center(pools, windows, b=BLOCK, n=N_DEFAULT):
    """Subtract, per null kind, the exact expectation of the resampled five-seed mean for this drawing scheme (windows,
    block length b, series length n).  When five of more seeds are drawn at random, the expected seed mean is the mean
    over all seeds of the pool, so one constant per kind and scheme suffices."""
    out, shift = {}, {}
    for k, p in pools.items():
        c = expected_mean(seed_mean(p), windows, b, n)
        out[k] = shift_pool(p, c)
        shift[k] = c
    return out, shift


def a1_cell_centred(job):
    """exp_a_v2.a1_cell on the pool centred for exactly this cell's windows, block length and series length."""
    kind, mode, n, block, reps = job
    windows = V1.WINDOWS if mode == "mixed" else (mode,)
    c = expected_mean(seed_mean(W_RAW[kind]), windows, block, n)
    V2.W["pools"] = {kind: shift_pool(W_RAW[kind], c)}
    out = V2.a1_cell(job)
    out["centring_shift"] = c
    return out


def part_a1_centred(out, reps, workers):
    """exp_a_v2.part_a1 with per-cell centring (same cells, same seeds, same output layout)."""
    noise = {k: {w: {"daily_sd_5seed_mean": float(np.stack([p[s][w] for s in sorted(p)]).mean(axis=0).std(ddof=1)),
                     "acf_1_10": V2.acf(np.stack([p[s][w] for s in sorted(p)]).mean(axis=0))}
                 for w in V1.WINDOWS} for k, p in W_RAW.items()}
    jobs = []
    for k in W_RAW:
        for b in (10, 5, 20):
            jobs += [(k, "mixed", n, b, reps) for n in V2.MIXED_N]
        for w in V1.WINDOWS:
            L = len(next(iter(W_RAW[k].values()))[w])
            jobs += [(k, w, n, 10, reps) for n in sorted({60, 120, L})]
    with Pool(workers) as pool:
        cells = pool.map(a1_cell_centred, jobs, chunksize=1)
    (out / "a1_power.json").write_text(json.dumps({"seed": V2.SEED, "gains": V2.GAINS, "sd_gamma": V2.SD_GAMMA,
                                                   "sigma0": dict(V2.SIGMA0), "tau": V2.W["tau"], "window_noise": noise,
                                                   "centring": "per cell (exact expectation for windows, block, n)",
                                                   "cells": cells}, indent=1))


W_RAW = {}


def a2r_est_corrected(X):
    """exp_a_v2.a2r_est with the seed variance net of the idiosyncratic long-run variance only."""
    S_, T = X.shape
    m = X.mean(axis=1)
    L = np.array([V2.lrv(r) for r in X])
    c = (S_ * V2.lrv(X.mean(axis=0)) - L.mean()) / (S_ - 1)
    i = L.mean() - c
    v_seed = m.var(ddof=1) - i / T
    parts = {"seed": max(v_seed, 0.0) / S_, "common_day": max(c, 0.0) / T, "idiosyncratic_path": max(i, 0.0) / (S_ * T)}
    tot = sum(parts.values())
    return {"var_seed_raw": float(v_seed), "lrv_common_raw": float(c), "lrv_idio_raw": float(i),
            "var_of_mean": float(tot), **{"share_" + k: float(v / tot) if tot > 0 else None for k, v in parts.items()}}


def a2r_sens_job(job):
    """exp_a_v2.a2r_sens_job with the corrected seed variance."""
    kind, w, lags, b, reps = job
    X = np.stack([V2.W["pools"][kind][s][w] for s in sorted(V2.W["pools"][kind])])
    S_, T = X.shape

    def est(Y):
        L = np.array([V2.lrv(r, lags) for r in Y])
        c = (Y.shape[0] * V2.lrv(Y.mean(axis=0), lags) - L.mean()) / (Y.shape[0] - 1)
        return Y.mean(axis=1).var(ddof=1) - (L.mean() - c) / T, c
    vs0, c0 = est(X)
    rng = np.random.default_rng([V2.SEED, 11, lags, b, sum(map(ord, kind + w))])
    bs = []
    for _ in range(reps):
        cols = np.concatenate([np.arange(st, st + b) for st in rng.integers(0, T - b + 1, size=-(-T // b))])[:T]
        bs.append(est(X[np.ix_(rng.integers(0, S_, size=S_), cols)]))
    bs = np.array(bs)
    lo, hi = np.quantile(bs[:, 0], [0.05, 0.95])
    return {"kind": kind, "window": w, "lags": lags, "block": b, "n_seeds": S_, "var_seed_point": float(vs0),
            "var_seed_ci90": [float(lo), float(hi)], "common_point": float(c0),
            "frac_boot_seed_negative": float(np.mean(bs[:, 0] < 0)),
            "identifiable": bool(not (lo <= 0 and hi > 3 * max(vs0, 1e-12)))}


def truth_job(job):
    """Mean of the resampled five-seed mean at zero gain on the pool centred for this cell (must be ~0)."""
    kind, mode, n, block, reps = job
    windows = V1.WINDOWS if mode == "mixed" else (mode,)
    c = expected_mean(seed_mean(W_RAW[kind]), windows, block, n)
    pool = shift_pool(W_RAW[kind], c)
    rng = np.random.default_rng([V2.SEED, 17, sum(map(ord, kind + mode)), n, block])
    means = []
    for _ in range(reps):
        seeds = list(rng.choice(sorted(pool), size=min(5, len(pool)), replace=False))
        X, _ = V2.draw(pool, seeds, n, block, rng, windows)
        means.append(X.mean())
    means = np.array(means)
    return {"kind": kind, "mode": mode, "n": n, "block": block, "shift": c, "mean": float(means.mean()),
            "mc_se": float(means.std() / np.sqrt(reps)), "z": float(means.mean() / (means.std() / np.sqrt(reps)))}


def load(arch, group):
    """Raw pools, checkpoint moves, and sigma0 (frozen definitions) for one architecture and reporting group."""
    if arch == "cmr":
        pools, moved = V1.null_pool()
        s0 = dict(V1.SIGMA0)
        g = np.array([v["PROM"].mean() for v in pools["independent"].values()])
        s0["independent"] = float(g.std(ddof=1) / np.sqrt(len(g)))  # harmonized estimator (cmr_n4_harmonized.py)
        return pools, moved, s0, {"group": "in-sample (Experiment A)"}
    info = M.install(group)
    return V2.W["pools"], V2.W["moved"], dict(V1.SIGMA0), info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("part", choices=tuple(REPS))
    ap.add_argument("--arch", choices=("cmr", "master"), required=True)
    ap.add_argument("--groups", default="evaluation")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--workers", type=int, default=100)
    args = ap.parse_args()
    if args.arch == "master":
        M.load_runs(args.workers, ROOT / "rsi_results/xarch_master/analysis_001/runs_daily_cache.pkl")
    groups = ("in_sample",) if args.arch == "cmr" else (M.GROUPS if args.groups == "all" else tuple(args.groups.split(",")))
    reps = args.reps or REPS[args.part]
    V2.a2r_est = a2r_est_corrected
    for group in groups:
        out = args.out / group
        out.mkdir(parents=True, exist_ok=True)
        raw, moved, s0, info = load(args.arch, group)
        windows = V1.WINDOWS if args.part in ("truth", "a1", "split") else ("PROM",)
        pools, shift = center(raw, windows) if args.part in ("truth", "a1", "a6", "split") else (raw, {})
        V1.SIGMA0.clear()
        V1.SIGMA0.update(s0)
        V2.W["pools"], V2.W["moved"] = pools, {k: {s: moved[k][s] for s in pools[k]} for k in pools}
        V2.W["tau"] = {k: float(np.std([v["PROM"].mean() for v in p.values()], ddof=1)) for k, p in raw.items()}
        meta = {"arch": args.arch, "group": group, "sigma0": s0, "centring_shift": shift, "centred_windows": list(windows),
                "info": {k: v for k, v in info.items() if k in ("calibration", "evaluation", "pairs", "group")}}
        (out / ("%s_meta.json" % args.part)).write_text(json.dumps(meta, indent=1))
        if args.part == "split":  # exp_a_split (v2.3) on the centred order-of-days pool; sigma0 is shift-invariant
            import itertools
            import exp_a_split as SP
            SP.W["pool"] = pools["data_order"]
            seeds = sorted(SP.W["pool"])
            splits = [(i, c, tuple(s for s in seeds if s not in c)) for i, c in enumerate(itertools.combinations(seeds, 5))]
            with Pool(args.workers) as pool:
                res = pool.map(SP.split_job, [(i, c, e, reps) for i, c, e in splits], chunksize=1)
            summ = {g: {"mean": float(np.mean([r["rates"][g] for r in res])),
                        "p05": float(np.quantile([r["rates"][g] for r in res], 0.05)),
                        "p95": float(np.quantile([r["rates"][g] for r in res], 0.95)),
                        "min": float(min(r["rates"][g] for r in res)), "max": float(max(r["rates"][g] for r in res))}
                    for g in map(str, SP.GAINS)}
            m = [r["margin"] for r in res]
            res_out = {"n_splits": len(res), "margin_quantiles": [float(np.quantile(m, q)) for q in (0.05, 0.5, 0.95)],
                       "summary_by_gain": summ, "splits": res}
            (out / "a1_seed_split.json").write_text(json.dumps(res_out, indent=1))
            print(json.dumps({k: v for k, v in res_out.items() if k != "splits"}))
        elif args.part == "truth":
            W_RAW.clear()
            W_RAW.update(raw)
            jobs = [(k, "mixed", n, b, reps) for k in raw for b in (5, 10, 20) for n in (120, 349, 725)]
            jobs += [(k, w, n, 10, reps) for k in raw for w in V1.WINDOWS
                     for n in sorted({120, len(next(iter(raw[k].values()))[w])})]
            with Pool(min(args.workers, len(jobs))) as pool:
                res = pool.map(truth_job, jobs)
            (out / "truth_check.json").write_text(json.dumps(res, indent=1))
            print(json.dumps({"cells": len(res), "max_abs_z": max(abs(r["z"]) for r in res),
                              "n_abs_z_gt_2": sum(abs(r["z"]) > 2 for r in res), "n_abs_z_gt_3": sum(abs(r["z"]) > 3 for r in res)}))
        elif args.part == "a2r_sens":
            jobs = [(k, w, L, b, reps) for k in pools for w in V1.WINDOWS for L in (5, 10, 20) for b in (10, 20)]
            with Pool(args.workers) as pool:
                res = pool.map(a2r_sens_job, jobs)
            (out / "a2r_sensitivity.json").write_text(json.dumps(res, indent=1))
        else:
            if args.part == "a1":
                W_RAW.clear()
                W_RAW.update(raw)
                part_a1_centred(out, reps, args.workers)
            else:
                {"a6": V2.part_a6, "a2r": V2.part_a2r}[args.part](out, reps, args.workers)
        print("done", args.arch, args.part, group, flush=True)


if __name__ == "__main__":
    main()
