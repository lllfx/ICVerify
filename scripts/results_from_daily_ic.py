"""Rebuild the result.json files that the frozen analysis reads, from the released daily-IC table.

rsi_engine/xmarket/analyze.py reads, per run, model, seed and rules.<rule>.scores.TEST.{daily_ic, dates};
rsi_engine/xmarket/check_runs.py reads rules.<rule>.scores.P_stop.mean_ic and the time-forcing outcome.  This script
writes exactly those fields (plus P_stop daily IC) into <out>/formal/<universe>/<model>/<origin>/seed_<s>/result.json
and <out>/pilot/<model>/<T1|T2|T3>/seed_<s>/result.json, the layouts of rsi_runs/xmarket/formal_001 and
rsi_runs/aprime/pilot_001.  Everything else in the original result.json (selection logs, state hashes, timings) is
not reproduced; the rebuilt files are stubs for rerunning the analysis, not substitutes for the training records.
Usage: python scripts/results_from_daily_ic.py --daily-ic data/daily_ic --out /tmp/icverify_runs
  then python -m rsi_engine.xmarket.analyze --runs /tmp/icverify_runs/formal --pilot-runs /tmp/icverify_runs/pilot \
         --out /tmp/icverify_analysis
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi_engine.xmarket import origins as O  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily-ic", type=Path, default=ROOT / "data/daily_ic")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = {}
    with gzip.open(args.daily_ic / "daily_ic.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["universe"], row["model"], row["origin"], int(row["seed"]), row["source"])
            sc = runs.setdefault(key, {}).setdefault(row["rule"], {}).setdefault(row["block"], {"dates": [], "daily_ic": []})
            sc["dates"].append(row["date"])
            sc["daily_ic"].append(float(row["daily_ic"]) if row["daily_ic"] else None)
    meta = {}
    with (args.daily_ic / "runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            meta[(row["universe"], row["model"], row["origin"], int(row["seed"]), row["source"])] = row
    if set(meta) != set(runs):
        raise SystemExit("runs.csv and daily_ic.csv.gz list different runs")
    for (u, m, o, s, source), rules in sorted(runs.items()):
        info = meta[(u, m, o, s, source)]
        main_rule = "orig" if m == "master" else "main"
        result = {"model": m, "universe": u, "origin": o, "seed": s, "rebuilt_from": "data/daily_ic", "rules": {}}
        for rule, blocks in rules.items():
            result["rules"][rule] = {"selection": {}, "scores": blocks}
        tf = {"passed": info["time_forcing_passed"] == "True"} if info["time_forcing_passed"] else None
        main = result["rules"][main_rule]
        main["scores"]["P_stop"]["mean_ic"] = float(info["p_stop_mean_ic"])
        if tf is not None:
            if m == "master":
                main["selection"]["time_forcing"] = tf
            else:
                main["time_forcing"] = tf
        for rule, rec in result["rules"].items():
            for b, sc in rec["scores"].items():
                if "mean_ic" not in sc:
                    vals = [v for v in sc["daily_ic"] if v is not None]
                    sc["mean_ic"] = sum(vals) / len(vals) if vals else None
        if source == "pilot":
            d = args.out / "pilot" / m / O.LEGACY[o] / ("seed_%d" % s)
        else:
            d = args.out / "formal" / u / m / o / ("seed_%d" % s)
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps(result))
    print("%d result.json files written under %s" % (len(runs), args.out))


if __name__ == "__main__":
    main()
