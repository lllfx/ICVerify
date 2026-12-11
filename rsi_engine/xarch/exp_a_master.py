"""MASTER replication M1/M2 (rsi_docs/xarch/MASTER_REPLICATION_PREREG.md and ADDENDUM_1): the frozen Experiment A code
(rsi_engine/e3/exp_a_power.py, exp_a_v2.py) run on the MASTER null pools.

Only the inputs change: the null pools are built from rsi_runs/xarch_master/formal/<kind>/seed_<s> minus the MASTER
parent of the same seed (independent: fixed pairs 0-11, 1-22, 2023-33, 2024-44, 2025-55), and sigma0 of each null kind
is estimated on the calibration seeds as the standard error of the judged five-seed (or four-seed) mean: SD of the
per-seed mean promotion-window gain / sqrt(seeds judged); the independent kind
has five cross-group pairs and uses all of them.  The pools handed to the frozen parts depend on the reporting group (--groups):
  evaluation   N1-N3 on the evaluation seeds {11, 22, 33, 44, 55} (primary), N4 all five pairs
  pooled       all ten seeds (comparison with CMR-Net)
  no_seed0     addendum 1 section 2: sigma0 from {1, 2023, 2024, 2025}; N4 without the 0-11 pair
  eval_drop_<s>, swapped   addendum 1 section 3 (evaluation 5-choose-4; calibration and evaluation exchanged)
CPU only; no sealed data.  `check` rebuilds the CMR-Net pools through the same generic loader and compares them with
exp_a_power.null_pool() value for value.
The 40 runs are scored once in a process pool and cached (runs_daily_cache.pkl, checked against input hashes); each
part runs its cells in a pool of --workers processes.
Usage: python exp_a_master.py <out dir> {a1,a2r,a2r_sens,a6,sigma0,check} [--groups evaluation|g1,g2|all] [--reps N]
       [--workers 64]
"""
import argparse
import hashlib
import json
from multiprocessing import Pool
import os
import pickle
from pathlib import Path
import sys

os.environ.setdefault("E3S_DATA", "/data/rsi_export/e3_struct_v3/evaluator")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rsi_engine/e3"))
sys.path.insert(0, str(ROOT))
import numpy as np
import exp_a_power as V1
import exp_a_v2 as V2

FORMAL = ROOT / "rsi_runs/xarch_master/formal"
CAL = ("0", "1", "2023", "2024", "2025")
EVAL = ("11", "22", "33", "44", "55")
PAIRS = (("0", "11"), ("1", "22"), ("2023", "33"), ("2024", "44"), ("2025", "55"))
KINDS = ("zero_init", "label_jitter", "data_order")


RUNS = {}  # (kind, seed) -> (daily IC by window, selected epoch); filled once by load_runs
RUN_FILES = ("train_result.json", "probes_result.json", "ab_pred.npz")


def run_dir(kind, s):
    return FORMAL / kind / ("seed_" + s)


def _score_run(key):
    d = run_dir(*key)
    return key, V1.model_daily(d, d / "probes_result.json")


def _hash_run(key):
    d = run_dir(*key)
    return key, [hashlib.sha256((d / f).read_bytes()).hexdigest() for f in RUN_FILES]


def load_runs(workers, cache):
    """Daily IC of all 40 runs, scored in a process pool once and cached (the cache is reused only if every input
    file of every run still has the hash it had when the cache was written)."""
    keys = [("parent", s) for s in CAL + EVAL] + [(k, s) for k in KINDS for s in CAL + EVAL]
    with Pool(min(workers, len(keys))) as pool:
        hashes = dict(pool.map(_hash_run, keys))
        if cache.exists():
            saved = pickle.loads(cache.read_bytes())
            if saved["hashes"] == hashes:
                RUNS.update(saved["runs"])
                return
        RUNS.update(pool.map(_score_run, keys, chunksize=1))
    cache.write_bytes(pickle.dumps({"hashes": hashes, "runs": dict(RUNS)}))


def master_run(kind, s):
    return RUNS[(kind, s)]


def build_pools(run, kinds_seeds, pairs):
    """{kind: {seed: {window: daily diff}}} and checkpoint moves, for any layout given by run(kind, seed)."""
    pools, moved = {}, {}
    for kind, seeds in kinds_seeds.items():
        pools[kind], moved[kind] = {}, {}
        for s in seeds:
            cand, ep = run(kind, s)
            par, pep = run("parent", s)
            pools[kind][s] = {w: cand[w] - par[w] for w in V1.WINDOWS}
            moved[kind][s] = ep != pep
    pools["independent"], moved["independent"] = {}, {}
    for a, b in pairs:
        pa, _ = run("parent", a)
        pb, _ = run("parent", b)
        pools["independent"][a + "-" + b] = {w: pb[w] - pa[w] for w in V1.WINDOWS}
        moved["independent"][a + "-" + b] = True
    return pools, moved


def sigma0(pool, seeds, n_judged):
    """Standard error of the n_judged-seed mean that rule F judges: SD of the per-seed mean promotion-window gains
    over the calibration seeds, divided by sqrt(n_judged) (as in Experiment A, where ten order-of-days seeds give
    the SE of a five-seed mean)."""
    g = [pool[s]["PROM"].mean() for s in seeds]
    return float(np.std(g, ddof=1) / np.sqrt(n_judged))


def groups(group):
    """(calibration seeds, evaluation seeds, independent pairs) of a reporting group."""
    if group == "evaluation":
        return CAL, EVAL, PAIRS
    if group == "pooled":
        return CAL + EVAL, CAL + EVAL, PAIRS
    if group == "no_seed0":
        return CAL[1:], EVAL, PAIRS[1:]
    if group == "swapped":
        return EVAL, CAL, PAIRS
    if group.startswith("eval_drop_"):
        s = group[len("eval_drop_"):]
        if s not in EVAL:
            raise SystemExit("unknown evaluation seed " + s)
        return CAL, tuple(x for x in EVAL if x != s), PAIRS
    raise SystemExit("unknown group " + group)


def install(group):
    cal, ev, pairs = groups(group)
    full, moved = build_pools(master_run, {k: CAL + EVAL for k in KINDS}, PAIRS)
    judged = min(5, len(ev))  # exp_a_v2.a1_cell judges the mean of min(5, pool size) seeds
    s0 = {k: sigma0(full[k], cal, judged) for k in KINDS}
    s0["independent"] = sigma0(full["independent"], [a + "-" + b for a, b in pairs], min(5, len(pairs)))
    pools = {k: {s: full[k][s] for s in ev} for k in KINDS}
    pools["independent"] = {a + "-" + b: full["independent"][a + "-" + b] for a, b in pairs}
    mv = {k: {s: moved[k][s] for s in pools[k]} for k in pools}
    V1.SIGMA0.clear()
    V1.SIGMA0.update(s0)  # exp_a_v2.SIGMA0 is the same dict
    V2.W["pools"], V2.W["moved"] = pools, mv
    V2.W["tau"] = {k: float(np.std([v["PROM"].mean() for v in p.values()], ddof=1)) for k, p in pools.items()}
    return {"group": group, "calibration": list(cal), "evaluation": list(ev), "pairs": ["-".join(p) for p in pairs],
            "sigma0": s0, "margin": {k: V1.R.DELTA + 2 * v for k, v in s0.items()},
            "checkpoint_moved": {k: {s: bool(m) for s, m in moved[k].items()} for k in moved},
            "per_seed_promotion_gain": {k: {s: float(full[k][s]["PROM"].mean()) for s in full[k]} for k in full}}


def check():
    """The generic loader on the CMR-Net layout must reproduce exp_a_power.null_pool() exactly."""
    def cmr_run(kind, s):
        if kind == "parent":
            return V1.parent(s)
        base = {"zero_init": ("rsi_runs/specpilot_v3_null", True), "label_jitter": ("rsi_runs/recipe_v3/label_jitter", False),
                "data_order": ("rsi_runs/recipe_v3/null_data_order", False)}[kind]
        d = ROOT / base[0] / ("seed_" + s)
        return V1.model_daily(d, d / "probes_result.json" if base[1] else None)
    ref, ref_moved = V1.null_pool()
    got, got_moved = build_pools(cmr_run, {"zero_init": V1.STOCK, "label_jitter": V1.STOCK, "data_order": V1.STOCK + V1.NEW},
                                 V1.PAIRS)
    same = all(np.array_equal(ref[k][s][w], got[k][s][w]) for k in ref for s in ref[k] for w in V1.WINDOWS)
    return {"pools_identical": bool(same and ref.keys() == got.keys()), "moved_identical": ref_moved == got_moved,
            "sigma0_recomputed": {k: sigma0(got[k], V1.STOCK, 5) for k in ("zero_init", "label_jitter")},
            "sigma0_frozen": {k: V1.SIGMA0[k] for k in ("zero_init", "label_jitter")}}


GROUPS = ("evaluation", "pooled", "no_seed0", "swapped") + tuple("eval_drop_" + s for s in EVAL)
PARTS = {"a1": V2.part_a1, "a2r": V2.part_a2r, "a2r_sens": V2.part_a2r_sens, "a6": V2.part_a6}
REPS = {"a1": 2000, "a2r": 2000, "a2r_sens": 1000, "a6": 2000}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("part", choices=tuple(PARTS) + ("sigma0", "check"))
    ap.add_argument("--groups", default="evaluation", help="comma list, or 'all' for every reporting group")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.part == "check":
        res = check()
        (args.out / "loader_check.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        return
    load_runs(args.workers, args.out / "runs_daily_cache.pkl")
    groups = GROUPS if args.groups == "all" else tuple(args.groups.split(","))
    summary = {}
    for g in groups:  # each part runs its cells in a pool of --workers processes
        out = args.out / g
        out.mkdir(parents=True, exist_ok=True)
        info = install(g)
        (out / "pools_info.json").write_text(json.dumps(info, indent=1))
        summary[g] = {"sigma0": info["sigma0"], "margin": info["margin"]}
        if args.part != "sigma0":
            PARTS[args.part](out, args.reps or REPS[args.part], args.workers)
            print("done", args.part, g, flush=True)
    if args.part == "sigma0":
        (args.out / "sigma0_by_group.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
