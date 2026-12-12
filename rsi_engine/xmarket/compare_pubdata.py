"""Replication criteria of the public-data replication (XMARKET_PREREG_v1, addendum P, section 6).

P1  the D7 case equals the main study's
P2  the CSI800 verdicts of H1, H2 and H3 equal the main study's, one by one
P3  the CSI800 family-1 point estimate changes by at most 0.001 IC and its state is unchanged
P4  (reported, not judged) family-2 and family-3 changes, and per affected run the correlation and mean absolute
    difference of daily TEST IC between the replication run and the main run; the CSI300 descriptive tier likewise
"Replicated" means P1-P3 all hold.  Run after the single analysis run on the assembled runs.
Usage: python -m rsi_engine.xmarket.compare_pubdata --main rsi_results/xmarket/formal_001 \
         --pub rsi_results/xmarket/pubdata_001 --affected master --main-runs rsi_runs/xmarket/formal_001 \
         --pilot-runs rsi_runs/aprime/pilot_001 --pub-runs rsi_runs/xmarket/pubdata_001 --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rsi_engine.xmarket import analyze as A, origins as O, probe_compare as PC

P3_MAX = 0.001


def judge(v_main, v_pub, f1_main, f1_pub):
    p1 = v_main["case"]["case"] == v_pub["case"]["case"]
    p2 = all(v_main[h]["csi800"] == v_pub[h]["csi800"] for h in ("H1", "H2", "H3"))
    p3 = abs(f1_pub - f1_main) <= P3_MAX and v_main["family_1"]["csi800"] == v_pub["family_1"]["csi800"]
    return {"P1": p1, "P2": p2, "P3": p3, "replicated": p1 and p2 and p3}


def load(d):
    d = Path(d)
    return json.loads((d / "decisions.json").read_text()), json.loads((d / "known_truth.json").read_text())


def daily(path, model):
    r = json.loads(Path(path).read_text())["rules"][A.RULES[model]]["scores"]["TEST"]
    return np.asarray(r["daily_ic"], dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("main", "pub", "main-runs", "pilot-runs", "pub-runs", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--affected", required=True)
    a = ap.parse_args()
    affected = tuple(x for x in a.affected.split(",") if x)
    (dm, tm), (dp, tp) = load(a.main), load(a.pub)
    vm, vp = A.verdicts(dm, tm), A.verdicts(dp, tp)
    f1m = dm["confirmatory"]["family_1_nets_minus_reference"]["csi800"]["mean"]
    f1p = dp["confirmatory"]["family_1_nets_minus_reference"]["csi800"]["mean"]
    out = {"judgement": judge(vm, vp, f1m, f1p), "family_1": {"main": f1m, "pub": f1p, "change": f1p - f1m},
           "verdicts": {"main": vm, "pub": vp}, "P4": {}}
    for tier, key in (("confirmatory", None), ("descriptive_csi300", "comparisons")):
        cm = dm[tier] if key is None else dm[tier][key]
        cp = dp[tier] if key is None else dp[tier][key]
        out["P4"][tier] = {
            "family_2": {k: {"main": v["mean"], "pub": cp["family_2_each_net_minus_reference"][k]["mean"],
                             "state_main": v["state"], "state_pub": cp["family_2_each_net_minus_reference"][k]["state"]}
                         for k, v in cm["family_2_each_net_minus_reference"].items()},
            "family_3_state_changes": sorted(k for k, v in cm["family_3_net_pairs"].items()
                                             if v["state"] != cp["family_3_net_pairs"][k]["state"]
                                             or v.get("within_delta") != cp["family_3_net_pairs"][k].get("within_delta"))}
    runs = {}
    for u in O.UNIVERSES:
        for m in affected:
            for o in O.ORIGINS:
                for s in O.SEEDS:
                    x = daily(PC.main_path(a.main_runs, a.pilot_runs, u, m, o, s), m)
                    y = daily(Path(a.pub_runs) / u / m / o / ("seed_%d" % s) / "result.json", m)
                    runs["%s/%s/%s/%d" % (u, m, o, s)] = {"corr": float(np.corrcoef(x, y)[0, 1]),
                                                          "mean_abs_diff": float(np.mean(np.abs(x - y)))}
    out["P4"]["affected_runs"] = runs
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["judgement"]))


if __name__ == "__main__":
    main()
