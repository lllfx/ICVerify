"""Experiment A, method v2 (rsi_docs/specpilot_v3/EXP_A_DESIGN_v2_20261112.md).

Parts (each writes one JSON into the output directory):
  a1  power on the empirical null pools: mixed windows (blocks never cross a window boundary) and each window alone
      (same market state); effect heterogeneity (fixed / seed / market state by window); per-window noise and ACF
  a2  two-way random-effects decomposition (seed x day) per null and window, with block-bootstrap intervals; seeds that
      moved their checkpoint reported separately
  a3  cross-sectional sampling variance of the daily IC difference by a paired bootstrap of stocks within each day
  a6  cross-calibration: false-promotion rate of each null under each null's margin on the promotion window
CPU only; no sealed data; no candidate's promotion-window results.  Loaders are shared with exp_a_power.py (v1).
Usage: python exp_a_v2.py <out dir> <part> [--reps N] [--workers N]
"""
import argparse
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys

os.environ.setdefault("E3S_DATA", "/data/rsi_export/e3_struct_v3/evaluator")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import t as student_t
import struct_lib as S
from rsi_engine.e1 import rules as R
import exp_a_power as V1

SEED = 20261112
WINDOWS = V1.WINDOWS
GAINS = V1.GAINS
MIXED_N = (60, 120, 187, 271, 349, 500, 725, 1000, 1500)
SD_GAMMA = (0.0, 0.002, 0.004)
SIGMA0 = V1.SIGMA0
W = {}


class Arr(np.ndarray):
    def __new__(cls, a):
        return np.asarray(a).view(cls)

    def to_numpy(self):
        return np.asarray(self)


def draw(pool, seeds, n, block, rng, windows):
    """Block-bootstrap n days from the given windows; returns (seeds x n matrix, window id per day)."""
    starts = [(w, st) for w in windows for st in range(len(pool[seeds[0]][w]) - block + 1)]
    picks, total = [], 0
    while total < n:
        w, st = starts[rng.integers(len(starts))]
        picks.append((w, st))
        total += block
    X = np.stack([np.concatenate([pool[s][w][st:st + block] for w, st in picks])[:n] for s in seeds])
    wid = np.concatenate([[WINDOWS.index(w)] * block for w, _ in picks])[:n]
    return X, wid


def a1_cell(job):
    kind, mode, n, block, reps = job
    pool = W["pools"][kind]
    windows = WINDOWS if mode == "mixed" else (mode,)
    rng = np.random.default_rng([SEED, sum(map(ord, kind)), sum(map(ord, mode)), n, block])
    tcrit = student_t.ppf(0.95, n - 1)
    stats = {g: [] for g in SD_GAMMA}
    shifts = []
    for _ in range(reps):
        seeds = list(rng.choice(sorted(pool), size=min(5, len(pool)), replace=False))
        X, wid = draw(pool, seeds, n, block, rng, windows)
        m = X.mean(axis=0)
        shifts.append(W["tau"][kind] * rng.standard_normal(len(seeds)).mean())
        for sg in SD_GAMMA:
            gam = rng.normal(0, sg, len(WINDOWS)) if sg > 0 else np.zeros(len(WINDOWS))
            mg = m + gam[wid]
            se = mg.std(ddof=1) / np.sqrt(n)
            stats[sg].append((mg.mean(), R.hac_lower(Arr(mg), np.arange(n)), mg.mean() - tcrit * se, se))
    shifts = np.array(shifts)
    out = {}
    for sg in SD_GAMMA:
        mean, hac, iid_lb, se = np.array(stats[sg]).T
        for label, add in (("fixed", 0.0), ("seed_hetero", shifts)):
            if sg > 0 and label == "seed_hetero":
                continue
            key = "%s_gamma%.3f" % (label, sg)
            out[key] = {str(g): {"N": float(np.mean(mean + g + add > 0)),
                                 "G": float(np.mean(mean + g + add > tcrit * se)),
                                 "iid_delta": float(np.mean(iid_lb + g + add > R.DELTA)),
                                 "hac_delta": float(np.mean(hac + g + add > R.DELTA)),
                                 "F": float(np.mean(hac + g + add > R.DELTA + 2 * SIGMA0[kind])),
                                 **{"F_margin_of_" + k: float(np.mean(hac + g + add > R.DELTA + 2 * s0)) for k, s0 in SIGMA0.items()}}
                        for g in GAINS}
    return {"kind": kind, "mode": mode, "n": n, "block": block, "reps": reps, "extrapolated": n > 725, "rates": out}


def acf(x, lags=10):
    x = x - x.mean()
    d = (x * x).sum()
    return [float((x[:-k] * x[k:]).sum() / d) for k in range(1, lags + 1)]


def part_a1(out, reps, workers):
    noise = {k: {w: {"daily_sd_5seed_mean": float(np.stack([p[s][w] for s in sorted(p)]).mean(axis=0).std(ddof=1)),
                     "acf_1_10": acf(np.stack([p[s][w] for s in sorted(p)]).mean(axis=0))}
                 for w in WINDOWS} for k, p in W["pools"].items()}
    jobs = []
    for k in W["pools"]:
        for b in (10, 5, 20):
            jobs += [(k, "mixed", n, b, reps) for n in MIXED_N]
        for w in WINDOWS:
            L = len(next(iter(W["pools"][k].values()))[w])
            jobs += [(k, w, n, 10, reps) for n in sorted({60, 120, L})]
    with Pool(workers) as pool:
        cells = pool.map(a1_cell, jobs, chunksize=1)
    (out / "a1_power.json").write_text(json.dumps({"seed": SEED, "gains": GAINS, "sd_gamma": SD_GAMMA, "sigma0": SIGMA0,
                                                   "tau": W["tau"], "window_noise": noise, "cells": cells}, indent=1))


def mom(X):
    """Balanced two-way random effects (seeds x days), method of moments."""
    S_, T = X.shape
    grand = X.mean()
    ms_seed = T * ((X.mean(axis=1) - grand) ** 2).sum() / (S_ - 1)
    ms_day = S_ * ((X.mean(axis=0) - grand) ** 2).sum() / (T - 1)
    resid = X - X.mean(axis=1, keepdims=True) - X.mean(axis=0, keepdims=True) + grand
    ms_res = (resid ** 2).sum() / ((S_ - 1) * (T - 1))
    v_seed, v_day, v_res = max((ms_seed - ms_res) / T, 0.0), max((ms_day - ms_res) / S_, 0.0), ms_res
    tot = v_seed + v_day + v_res
    return {"var_seed": v_seed, "var_day": v_day, "var_res": v_res,
            "share_seed": v_seed / tot, "share_day": v_day / tot, "share_res": v_res / tot}


def a2_job(job):
    kind, w, subset, reps = job
    pool, moved = W["pools"][kind], W["moved"][kind]
    seeds = [s for s in sorted(pool) if subset == "all" or (moved[s] if subset == "moved" else not moved[s])]
    if len(seeds) < 2:
        return {"kind": kind, "window": w, "subset": subset, "n_seeds": len(seeds)}
    X = np.stack([pool[s][w] for s in seeds])
    est = mom(X)
    rng = np.random.default_rng([SEED, sum(map(ord, kind + w + subset))])
    T, b = X.shape[1], 10
    boots = []
    for _ in range(reps):
        cols = np.concatenate([np.arange(st, st + b) for st in rng.integers(0, T - b + 1, size=-(-T // b))])[:T]
        rows = rng.integers(0, len(seeds), size=len(seeds))
        boots.append(mom(X[np.ix_(rows, cols)]))
    ci = {k: [float(np.quantile([d[k] for d in boots], q)) for q in (0.05, 0.95)] for k in est}
    return {"kind": kind, "window": w, "subset": subset, "n_seeds": len(seeds), "estimate": est, "ci90": ci}


def part_a2(out, reps, workers):
    jobs = [(k, w, sub, reps) for k in W["pools"] for w in WINDOWS for sub in ("all", "moved", "kept")]
    with Pool(workers) as pool:
        res = pool.map(a2_job, jobs, chunksize=1)
    (out / "a2_decomposition.json").write_text(json.dumps(res, indent=1))


def a3_job(job):
    kind, seed, window, reps = job
    ref_name = {"P_stop": "P_stop_reference.json", "PROM": "PROM_reference.json",
                "P_probe1": "P_probe1_reference.json", "P_probe2": "P_probe2_reference.json"}[window]
    ref = S.Reference(S.STRUCT / ref_name)
    a, b = W["preds"][(kind, seed, window)]
    rng = np.random.default_rng([SEED, sum(map(ord, kind + seed + window))])
    v, d = [], []
    for _, pos in ref.groups:
        pos = pos[ref.mask[pos]]
        y, pa, pb = ref.labels[pos], a[pos], b[pos]
        n = len(pos)
        idx = rng.integers(0, n, size=(reps, n))
        Y, A, B = y[idx], pa[idx], pb[idx]

        def corr(P, Q):
            P = P - P.mean(axis=1, keepdims=True)
            Q = Q - Q.mean(axis=1, keepdims=True)
            return (P * Q).sum(axis=1) / np.sqrt((P * P).sum(axis=1) * (Q * Q).sum(axis=1))
        diff = corr(A, Y) - corr(B, Y)
        v.append(diff.var(ddof=1))
        d.append(np.corrcoef(pa, y)[0, 1] - np.corrcoef(pb, y)[0, 1])
    d = np.array(d)
    return {"kind": kind, "seed": seed, "window": window, "mean_sampling_var": float(np.mean(v)),
            "daily_diff_var": float(d.var(ddof=1)), "sampling_share": float(np.mean(v) / d.var(ddof=1))}


def a3_sources():
    """(kind, seed, window) -> (null predictions, parent predictions) at stock level."""
    files = {"P_stop": ("pstop_pred.npz", "pred"), "PROM": ("ab_pred.npz", "PROM"),
             "P_probe1": ("probe_pred.npz", "P_probe1"), "P_probe2": ("probe_pred.npz", "P_probe2")}
    base = {"zero_init": ROOT / "rsi_runs/specpilot_v3_null", "label_jitter": ROOT / "rsi_runs/recipe_v3/label_jitter",
            "data_order": ROOT / "rsi_runs/recipe_v3/null_data_order"}
    out = {}
    for kind, d in base.items():
        for s in sorted(W["pools"][kind]):
            par = (ROOT / "rsi_runs/specpilot_v3_parent" / ("seed_" + s)) if s in V1.STOCK else \
                (ROOT / "rsi_runs/recipe_v3/parent_new" / ("seed_" + s))
            for w, (f, key) in files.items():
                if (d / ("seed_" + s) / f).exists() and (par / f).exists():
                    out[(kind, s, w)] = (np.load(d / ("seed_" + s) / f)[key], np.load(par / f)[key])
    return out


def part_a3(out, reps, workers):
    W["preds"] = a3_sources()
    with Pool(workers) as pool:
        res = pool.map(a3_job, [(k, s, w, reps) for k, s, w in W["preds"]], chunksize=1)
    summary = {}
    for r in res:
        summary.setdefault(r["kind"], {}).setdefault(r["window"], []).append(r["sampling_share"])
    summary = {k: {w: {"mean_share": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}
                   for w, v in d.items()} for k, d in summary.items()}
    (out / "a3_sampling.json").write_text(json.dumps({"reps": reps, "summary": summary, "cells": res}, indent=1))


def lrv(x, lags=10):
    """Newey-West long-run variance (Bartlett kernel) of a series around its mean."""
    x = np.asarray(x) - np.mean(x)
    T = len(x)
    v = (x * x).sum() / T
    for k in range(1, min(lags, T - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (x[:-k] * x[k:]).sum() / T
    return v


def a2r_est(X):
    S_, T = X.shape
    m = X.mean(axis=1)
    L = np.array([lrv(r) for r in X])
    v_seed = m.var(ddof=1) - L.mean() / T
    lm = lrv(X.mean(axis=0))
    c = (S_ * lm - L.mean()) / (S_ - 1)
    i = L.mean() - c
    parts = {"seed": max(v_seed, 0.0) / S_, "common_day": max(c, 0.0) / T, "idiosyncratic_path": max(i, 0.0) / (S_ * T)}
    tot = sum(parts.values())
    return {"var_seed_raw": float(v_seed), "lrv_common_raw": float(c), "lrv_idio_raw": float(i),
            "var_of_mean": float(tot), **{"share_" + k: float(v / tot) if tot > 0 else None for k, v in parts.items()}}


def a2r_job(job):
    kind, w, subset, reps = job
    pool, moved = W["pools"][kind], W["moved"][kind]
    seeds = [s for s in sorted(pool) if subset == "all" or (moved[s] if subset == "moved" else not moved[s])]
    if len(seeds) < 3:
        return {"kind": kind, "window": w, "subset": subset, "n_seeds": len(seeds)}
    X = np.stack([pool[s][w] for s in seeds])
    est = a2r_est(X)
    rng = np.random.default_rng([SEED, 7, sum(map(ord, kind + w + subset))])
    T, b = X.shape[1], 20
    boots = []
    for _ in range(reps):
        cols = np.concatenate([np.arange(st, st + b) for st in rng.integers(0, T - b + 1, size=-(-T // b))])[:T]
        rows = rng.integers(0, len(seeds), size=len(seeds))
        boots.append(a2r_est(X[np.ix_(rows, cols)]))
    keys = ["var_seed_raw", "var_of_mean", "share_seed", "share_common_day", "share_idiosyncratic_path"]
    ci = {k: [float(np.quantile([d[k] for d in boots if d[k] is not None], q)) for q in (0.05, 0.95)] for k in keys}
    lo, hi = np.quantile([max(d["var_seed_raw"], 0.0) for d in boots], [0.05, 0.95])
    identifiable = not (lo <= 0 and hi > 3 * max(est["var_seed_raw"], 1e-12))
    return {"kind": kind, "window": w, "subset": subset, "n_seeds": len(seeds), "estimate": est, "ci90": ci,
            "seed_variance_identifiable": bool(identifiable)}


def part_a2r(out, reps, workers):
    jobs = [(k, w, sub, reps) for k in W["pools"] for w in WINDOWS for sub in ("all", "moved", "kept")]
    with Pool(workers) as pool:
        res = pool.map(a2r_job, jobs, chunksize=1)
    (out / "a2r_decomposition.json").write_text(json.dumps(res, indent=1))


def a2r_sens_job(job):
    kind, w, lags, b, reps = job
    pool = W["pools"][kind]
    X = np.stack([pool[s][w] for s in sorted(pool)])
    S_, T = X.shape

    def est(Y):
        m = Y.mean(axis=1)
        L = np.array([lrv(r, lags) for r in Y])
        vs = m.var(ddof=1) - L.mean() / T
        c = (Y.shape[0] * lrv(Y.mean(axis=0), lags) - L.mean()) / (Y.shape[0] - 1)
        return vs, c
    vs0, c0 = est(X)
    rng = np.random.default_rng([SEED, 11, lags, b, sum(map(ord, kind + w))])
    bs = []
    for _ in range(reps):
        cols = np.concatenate([np.arange(st, st + b) for st in rng.integers(0, T - b + 1, size=-(-T // b))])[:T]
        rows = rng.integers(0, S_, size=S_)
        bs.append(est(X[np.ix_(rows, cols)]))
    bs = np.array(bs)
    lo, hi = np.quantile(bs[:, 0], [0.05, 0.95])
    return {"kind": kind, "window": w, "lags": lags, "block": b, "n_seeds": S_, "var_seed_point": float(vs0),
            "var_seed_ci90": [float(lo), float(hi)], "common_point": float(c0),
            "frac_boot_seed_negative": float(np.mean(bs[:, 0] < 0)), "frac_boot_common_negative": float(np.mean(bs[:, 1] < 0)),
            "identifiable": bool(not (lo <= 0 and hi > 3 * max(vs0, 1e-12)))}


def part_a2r_sens(out, reps, workers):
    jobs = [(k, w, L, b, reps) for k in W["pools"] for w in WINDOWS for L in (5, 10, 20) for b in (10, 20)]
    with Pool(workers) as pool:
        res = pool.map(a2r_sens_job, jobs, chunksize=1)
    (out / "a2r_sensitivity.json").write_text(json.dumps(res, indent=1))


def part_a6(out, reps, workers):
    jobs = [(k, "PROM", 349, 10, reps) for k in W["pools"]]
    with Pool(workers) as pool:
        cells = pool.map(a1_cell, jobs, chunksize=1)
    matrix = {c["kind"]: {m: c["rates"]["fixed_gamma0.000"]["0.0"]["F_margin_of_" + m] for m in SIGMA0} for c in cells}
    margins = {k: R.DELTA + 2 * s0 for k, s0 in SIGMA0.items()}
    (out / "a6_cross_calibration.json").write_text(json.dumps({"margins": margins, "false_promotion": matrix,
                                                               "note": "rows: null kind evaluated; columns: whose margin"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("part", choices=("a1", "a2", "a2r", "a2r_sens", "a3", "a6"))
    ap.add_argument("--reps", type=int)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pools, moved = V1.null_pool()
    W["pools"], W["moved"] = pools, moved
    W["tau"] = {k: float(np.std([v["PROM"].mean() for v in p.values()], ddof=1)) for k, p in pools.items()}
    reps = args.reps or {"a1": 2000, "a2": 1000, "a2r": 2000, "a2r_sens": 1000, "a3": 2000, "a6": 2000}[args.part]
    {"a1": part_a1, "a2": part_a2, "a2r": part_a2r, "a2r_sens": part_a2r_sens, "a3": part_a3, "a6": part_a6}[args.part](args.out, reps, args.workers)
    print("done", args.part)


if __name__ == "__main__":
    main()
