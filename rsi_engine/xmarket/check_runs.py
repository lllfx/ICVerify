"""Stop conditions of the cross-market study (XMARKET_PREREG_v1, section 9), checked from the result.json files.

Reads only rules.<rule>.scores.P_stop.mean_ic and the time-forcing record of each run (rules.main.time_forcing, or
rules.orig.selection.time_forcing for MASTER); never TEST or EXT.  Rules:
  P_stop   a neural model whose P_stop mean IC is <= 0 for at least two of the three seeds at more than four of the
           nine origins of a universe leaves that universe (written to excluded.json with --write-excluded); the same
           pattern in a LightGBM reference (lgbm, lgbm_lr005, lgbm_pilot) is a reference problem for the author
  time     any failed time-forcing check is listed; the prereg voids every run of that model, so the author decides
Missing files are skipped (analyze.py --check-only reports them).  Exit code 1 when the author must decide.
Usage: python -m rsi_engine.xmarket.check_runs --runs rsi_runs/xmarket/formal_001 --pilot-runs rsi_runs/aprime/pilot_001 \
         --excluded rsi_runs/xmarket/formal_001/excluded.json [--write-excluded]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rsi_engine.xmarket import analyze as A

MIN_BAD_SEEDS, MAX_BAD_ORIGINS = 2, 4


def _read(path, model):
    r = json.loads(path.read_text())
    rule = r["rules"][A.RULES[model]]
    tf = rule["selection"]["time_forcing"] if model == "master" else rule["time_forcing"]
    return float(rule["scores"]["P_stop"]["mean_ic"]), bool(tf["passed"])


def run_checks(cfg):
    out = {"pstop_exclusions": {}, "reference_problems": [], "time_forcing_failures": [], "unreadable": []}
    for u in cfg.universes:
        for m in (cfg.reference,) + A.nets_of(cfg, u) + cfg.sensitivity_references:
            bad_origins = 0
            for o in cfg.all_years:
                bad_seeds = 0
                for s in cfg.seeds:
                    p = cfg.path(u, m, o, s)
                    if not p.exists():
                        continue
                    key = "%s/%s/%s/seed_%d" % (u, m, o, s)
                    try:
                        ic, passed = _read(p, m)
                    except (KeyError, TypeError, ValueError):
                        out["unreadable"].append(key)
                        continue
                    bad_seeds += ic <= 0
                    if not passed:
                        out["time_forcing_failures"].append(key)
                bad_origins += bad_seeds >= MIN_BAD_SEEDS
            if bad_origins > MAX_BAD_ORIGINS:
                if m in cfg.nets:
                    out["pstop_exclusions"].setdefault(u, []).append(m)
                else:
                    out["reference_problems"].append("%s/%s" % (u, m))
    out["needs_author"] = bool(out["reference_problems"] or out["time_forcing_failures"] or out["unreadable"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--pilot-runs", type=Path, required=True)
    ap.add_argument("--excluded", type=Path, required=True)
    ap.add_argument("--write-excluded", action="store_true")
    args = ap.parse_args()
    excluded = json.loads(args.excluded.read_text()) if args.excluded.exists() else {}
    cfg = A.Config(runs=args.runs, pilot_runs=args.pilot_runs, excluded={u: tuple(m) for u, m in excluded.items()})
    res = run_checks(cfg.validate())
    if args.write_excluded and res["pstop_exclusions"]:
        for u, models in res["pstop_exclusions"].items():
            excluded[u] = sorted(set(excluded.get(u, [])) | set(models))
        args.excluded.write_text(json.dumps(excluded, indent=1))
    print(json.dumps(res, indent=1))
    raise SystemExit(1 if res["needs_author"] else 0)


if __name__ == "__main__":
    main()
