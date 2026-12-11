"""Experiment A1/A2 (rsi_docs/specpilot_v3/EXP_A_DESIGN_20261112.md): statistical verifiability boundary.

Empirical noise pool: daily IC differences (null edit minus the parent of the same seed) on the four windows outside
training (search 124, probe 126 + 126, promotion 349 trading days) for four kinds of null.  A1 resamples five seeds and
N days by a moving block bootstrap (blocks inside one window, the same days for all five seeds), adds a true gain, and
applies each promotion rule.  A constant added to every seed's series shifts the five-seed mean and every lower bound by
the same amount and leaves the standard errors unchanged, so each replicate is scored once at zero gain and the decision
for any gain follows exactly; the heterogeneous-effect version adds tau * mean(z_s), z_s ~ N(0, 1).  A2 decomposes each
null's daily differences into day, seed and interaction variance.  CPU only; no sealed data; no candidate results.
Usage: python exp_a_power.py <out dir> [--reps 2000] [--workers 48]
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

SEED = 20261112
WINDOWS = ("P_stop", "P_probe1", "P_probe2", "PROM")
GAINS = (0.0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.010, 0.015)
LENGTHS = (60, 120, 187, 271, 349, 500, 725)
EXTRAPOLATED = (1000, 1500)
BLOCKS = (10, 5, 20)  # 10 is the primary block length
STOCK = ("0", "1", "2023", "2024", "2025")
NEW = ("11", "22", "33", "44", "55")
SIGMA0 = {"zero_init": 0.0006887902206521909, "label_jitter": 7.127834391483025e-05,
          "data_order": 0.002371891539640423, "independent": 0.004788854748709243}
PAIRS = (("0", "11"), ("1", "22"), ("2023", "33"), ("2024", "44"), ("2025", "55"))

W = {}


def load(p):
    return json.loads(Path(p).read_text())


def prom_daily(npz):
    ref = W.setdefault("prom_ref", S.Reference(S.STRUCT / "PROM_reference.json"))
    d = []
    ref.score(ref.index, np.load(npz)["PROM"], d)
    return np.array(d)


def model_daily(run_dir, probes_from=None):
    """Daily IC by window for one trained model: search and probes from its result files, promotion from ab_pred."""
    run_dir = Path(run_dir)
    tr = load(run_dir / "train_result.json")
    probes = load(probes_from)["probe_daily_ic"] if probes_from else tr["probe_daily_ic"]
    out = {"P_stop": np.array(tr["P_stop_daily_ic"])}
    for w in ("P_probe1", "P_probe2"):
        out[w] = np.array(probes[w]["ic"])
    out["PROM"] = prom_daily(run_dir / "ab_pred.npz")
    return out, tr.get("selected_epoch")


def parent(seed):
    if seed in STOCK:
        d = ROOT / "rsi_runs/specpilot_v3_parent" / ("seed_" + seed)
        return model_daily(d, d / "probes_result.json")
    return model_daily(ROOT / "rsi_runs/recipe_v3/parent_new" / ("seed_" + seed))


def null_pool():
    """{null kind: {seed: {window: daily diff array}}} plus which seeds moved their checkpoint."""
    pools, moved = {}, {}
    specs = {"zero_init": (ROOT / "rsi_runs/specpilot_v3_null", STOCK, True),
             "label_jitter": (ROOT / "rsi_runs/recipe_v3/label_jitter", STOCK, False),
             "data_order": (ROOT / "rsi_runs/recipe_v3/null_data_order", STOCK + NEW, False)}
    for kind, (base, seeds, own_probes) in specs.items():
        pools[kind], moved[kind] = {}, {}
        for s in seeds:
            d = base / ("seed_" + s)
            cand, ep = model_daily(d, d / "probes_result.json" if own_probes else None)
            par, pep = parent(s)
            pools[kind][s] = {w: cand[w] - par[w] for w in WINDOWS}
            moved[kind][s] = ep != pep
    pools["independent"], moved["independent"] = {}, {}
    for a, b in PAIRS:
        pa, _ = parent(a)
        pb, _ = parent(b)
        pools["independent"][a + "-" + b] = {w: pb[w] - pa[w] for w in WINDOWS}
        moved["independent"][a + "-" + b] = True
    return pools, moved


def replicate(kind, n, block, rng):
    """One resampled five-seed mean series of n days at zero gain; returns (mean, hac_lb, iid_lb, iid_se, tau_shift)."""
    pool = W["pools"][kind]
    seeds = rng.choice(sorted(pool), size=min(5, len(pool)), replace=False)
    lengths = [len(pool[seeds[0]][w]) for w in WINDOWS]
    starts = [(wi, st) for wi, L in enumerate(lengths) for st in range(L - block + 1)]
    picks = []
    while sum(len(p[2]) for p in picks) < n:
        wi, st = starts[rng.integers(len(starts))]
        picks.append((wi, st, range(st, st + block)))
    series = np.stack([np.concatenate([pool[s][WINDOWS[wi]][list(rg)] for wi, _, rg in picks])[:n] for s in seeds])
    m = series.mean(axis=0)
    pos = np.arange(n)
    hac = R.hac_lower(_Series(m), pos)
    iid_se = m.std(ddof=1) / np.sqrt(n)
    iid_lb = m.mean() - student_t.ppf(0.95, n - 1) * iid_se
    tau = W["tau"][kind]
    shift = tau * rng.standard_normal(len(seeds)).mean()
    return m.mean(), hac, iid_lb, iid_se, shift


class _Series(np.ndarray):
    """rules.hac_lower calls d.to_numpy(); a minimal array wrapper avoids building pandas objects per replicate."""
    def __new__(cls, a):
        return np.asarray(a).view(cls)

    def to_numpy(self):
        return np.asarray(self)


def cell(job):
    kind, n, block, reps = job
    rng = np.random.default_rng([SEED, hash(kind) % 10_000, n, block])
    rows = np.array([replicate(kind, n, block, rng) for _ in range(reps)])
    mean, hac, iid_lb, iid_se, shift = rows.T
    tcrit = student_t.ppf(0.95, n - 1)
    out = {}
    for hetero in (False, True):
        add = shift if hetero else 0.0
        res = {}
        for g in GAINS:
            mg = mean + g + add
            res[str(g)] = {"N": float(np.mean(mg > 0)), "G": float(np.mean(mg > tcrit * iid_se)),
                           "iid_delta": float(np.mean(iid_lb + g + add > R.DELTA)),
                           "hac_delta": float(np.mean(hac + g + add > R.DELTA)),
                           "F": float(np.mean(hac + g + add > R.DELTA + 2 * SIGMA0[kind]))}
        out["hetero" if hetero else "fixed"] = res
    return {"kind": kind, "n": n, "block": block, "reps": reps, "extrapolated": n > 725, "rates": out,
            "mean_sd": float(mean.std(ddof=1)), "hac_se_mean": float(np.mean(mean - hac) / 1.6449)}


def decompose(pools, moved):
    out = {}
    for kind, pool in pools.items():
        out[kind] = {}
        for w in WINDOWS:
            X = np.stack([pool[s][w] for s in sorted(pool)])           # seeds x days
            total = X.var(ddof=1)
            day = X.mean(axis=0).var(ddof=1)
            seed = X.mean(axis=1).var(ddof=1)
            out[kind][w] = {"total_var": float(total), "day_share": float(day / total), "seed_share": float(seed / total),
                            "interaction_share": float(1 - day / total - seed / total),
                            "per_seed_mean_sd": float(np.sqrt(seed))}
        out[kind]["moved_epochs"] = int(sum(moved[kind].values()))
        out[kind]["n_seeds"] = len(pool)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pools, moved = null_pool()
    W["pools"] = pools
    # tau: SD across seeds of the per-seed mean promotion-window gain of each null (seed-level heterogeneity)
    W["tau"] = {k: float(np.std([v["PROM"].mean() for v in p.values()], ddof=1)) for k, p in pools.items()}
    a2 = decompose(pools, moved)
    (args.out / "a2_decomposition.json").write_text(json.dumps({"tau": W["tau"], "decomposition": a2}, indent=1))
    jobs = [(k, n, b, args.reps) for k in pools for b in BLOCKS for n in LENGTHS + EXTRAPOLATED]
    with Pool(args.workers) as pool:
        cells = pool.map(cell, jobs, chunksize=1)
    (args.out / "a1_power.json").write_text(json.dumps({"seed": SEED, "gains": GAINS, "lengths": LENGTHS,
                                                         "extrapolated": EXTRAPOLATED, "blocks": BLOCKS,
                                                         "sigma0": SIGMA0, "tau": W["tau"], "cells": cells}, indent=1))
    for c in cells:
        if c["block"] == 10 and c["kind"] in ("zero_init", "data_order"):
            r = c["rates"]["fixed"]
            print("%-12s N=%4d%s  F: d0 %.3f d.002 %.2f d.005 %.2f d.010 %.2f | HAC-delta d.005 %.2f | Naive d0 %.2f" % (
                c["kind"], c["n"], "*" if c["extrapolated"] else " ", r["0.0"]["F"], r["0.002"]["F"], r["0.005"]["F"],
                r["0.01"]["F"], r["0.005"]["hac_delta"], r["0.0"]["N"]))


if __name__ == "__main__":
    main()
