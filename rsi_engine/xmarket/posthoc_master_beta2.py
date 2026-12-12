"""Post-hoc check (2026-12-12): MASTER on CSI800 with the original paper's gate temperature (beta = 2).

The main study ran MASTER with its authors' CSI300 setting (beta = 5) in both universes.  Here CSI800 MASTER is
retrained with beta = 2 (env MASTER_BETA=2, rsi_engine/xarch/master_job.py) on the main study's own bundles, all
other runs are the main study's.  Not preregistered; reported as post hoc.  Plan: rsi_docs/xmarket/POSTHOC_MASTER_BETA2_20261212.md
  assemble  link trees in the main study's layout: CSI800 MASTER -> --beta2-runs, everything else -> main runs
  report    after the single analyze.py run on the assembled trees: MASTER - LightGBM on CSI800 and the rest of the
            verdicts, next to the main study's
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rsi_engine.xmarket import analyze as A, origins as O

MODELS = ("lgbm", "lgbm_lr005", "lgbm_pilot") + A.NETS


def assemble(main_runs, pilot_runs, beta2_runs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    n = 0
    for u in O.UNIVERSES:
        for m in MODELS:
            for o in O.ORIGINS:
                for s in O.SEEDS:
                    if u == "csi800" and m == "master":
                        target = Path(beta2_runs) / u / m / o / ("seed_%d" % s) / "result.json"
                    elif O.reused(u, o, m, s):
                        target = Path(pilot_runs) / m / O.LEGACY[o] / ("seed_%d" % s) / "result.json"
                    else:
                        target = Path(main_runs) / u / m / o / ("seed_%d" % s) / "result.json"
                    if O.reused(u, o, m, s):
                        link = out / "pilot" / m / O.LEGACY[o] / ("seed_%d" % s) / "result.json"
                    else:
                        link = out / "formal" / u / m / o / ("seed_%d" % s) / "result.json"
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(target.resolve(strict=False))
                    n += 1
    return n


def report(main_dir, new_dir):
    def load(d):
        return (json.loads((Path(d) / "decisions.json").read_text()), json.loads((Path(d) / "known_truth.json").read_text()))
    (dm, tm), (dn, tn) = load(main_dir), load(new_dir)
    key = "csi800/master-lgbm"
    pick = lambda d: {k: d["confirmatory"]["family_2_each_net_minus_reference"][key][k] for k in ("mean", "ci95", "p", "state", "mde80")}
    f1 = lambda d: {k: d["confirmatory"]["family_1_nets_minus_reference"]["csi800"][k] for k in ("mean", "ci95", "p", "state")}
    return {"master_minus_lgbm_csi800": {"beta5_main": pick(dm), "beta2": pick(dn)},
            "family_1_csi800": {"beta5_main": f1(dm), "beta2": f1(dn)},
            "verdicts": {"beta5_main": A.verdicts(dm, tm), "beta2": A.verdicts(dn, tn)},
            "family_2_states_beta2": {k: v["state"] for k, v in dn["confirmatory"]["family_2_each_net_minus_reference"].items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("assemble")
    for k in ("main-runs", "pilot-runs", "beta2-runs", "out"):
        a.add_argument("--" + k, type=Path, required=True)
    r = sub.add_parser("report")
    for k in ("main", "new", "out"):
        r.add_argument("--" + k, type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "assemble":
        print(assemble(args.main_runs, args.pilot_runs, args.beta2_runs, args.out), "links")
    else:
        res = report(args.main, args.new)
        args.out.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("master_minus_lgbm_csi800", "family_1_csi800")}, indent=1))


if __name__ == "__main__":
    main()
