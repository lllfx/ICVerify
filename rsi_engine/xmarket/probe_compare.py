"""Probe rule of the public-data replication (XMARKET_PREREG_v1, addendum P, section 4).

A model arm is unaffected by the data change only if, in every probe cell, the probe run (seed 0) matches the
main-study run of the same cell and seed in: the selected state hash of every selection rule (MASTER: "orig" and
"ic"; others: "main"), the P_stop daily IC series (exact), and a passed time-forcing check.  The main-study run of a
CSI300 Y2022-Y2024 cell of GRU, MASTER or CMR-Net is the reused pilot run (origins.LEGACY, origins.REUSED_MODELS).
Reads only selection, P_stop and time-forcing fields; never TEST or EXT.
Usage: python -m rsi_engine.xmarket.probe_compare --probe rsi_runs/xmarket/pubdata_probe \
         --main-runs rsi_runs/xmarket/formal_001 --pilot-runs rsi_runs/aprime/pilot_001 --out probe_result.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rsi_engine.xmarket import origins as O

ARMS = ("lgbm", "lgbm_lr005", "lgbm_pilot", "gru", "master", "cmrnet", "timemixer", "itransformer", "duet", "lift")
CELLS = (("csi800", "Y2016"), ("csi300", "Y2022"))
SEED = 0


def main_path(main_runs, pilot_runs, universe, model, origin, seed):
    """The main study's result.json of one cell (the pilot copy for the runs the main study reused)."""
    if universe == "csi300" and origin in O.LEGACY and model in O.REUSED_MODELS:
        return Path(pilot_runs) / model / O.LEGACY[origin] / ("seed_%d" % seed) / "result.json"
    return Path(main_runs) / universe / model / origin / ("seed_%d" % seed) / "result.json"


def fingerprint(path, model):
    """({rule: state hash}, {rule: P_stop daily IC}, time forcing passed) of one result.json."""
    r = json.loads(Path(path).read_text())["rules"]
    rules = ("orig", "ic") if model == "master" else ("main",)
    sel = lambda k: r[k]["selection"]
    states = {k: sel(k).get("state_sha256", sel(k).get("selected_state_sha256")) for k in rules}  # CMR-Net: selected_
    if any(v is None for v in states.values()):
        raise KeyError("no state hash in %s" % path)
    pstop = {k: r[k]["scores"]["P_stop"]["daily_ic"] for k in rules}
    tf = r["orig"]["selection"]["time_forcing"] if model == "master" else r["main"]["time_forcing"]
    return states, pstop, bool(tf["passed"])


def classify(probe, main_runs, pilot_runs, arms=ARMS, cells=CELLS, seed=SEED):
    detail, affected, unaffected, tf_fail = {}, [], [], []
    for m in arms:
        same = True
        for u, o in cells:
            ps, pp, ptf = fingerprint(Path(probe) / u / m / o / ("seed_%d" % seed) / "result.json", m)
            ms, mp, _ = fingerprint(main_path(main_runs, pilot_runs, u, m, o, seed), m)
            cell = {"state_equal": ps == ms, "pstop_equal": pp == mp, "time_forcing_passed": ptf}
            detail["%s/%s/%s" % (u, m, o)] = cell
            if not ptf:
                tf_fail.append("%s/%s/%s" % (u, m, o))
            same = same and all(cell.values())
        (unaffected if same else affected).append(m)
    return {"affected": affected, "unaffected": unaffected, "time_forcing_failures": tf_fail, "cells": detail}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--main-runs", type=Path, required=True)
    ap.add_argument("--pilot-runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = classify(a.probe, a.main_runs, a.pilot_runs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("affected", "unaffected", "time_forcing_failures")}))
    raise SystemExit(1 if res["time_forcing_failures"] else 0)


if __name__ == "__main__":
    main()
