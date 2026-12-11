"""Checks of rsi_engine/xmarket/check_runs.py (prereg section 9) on synthetic result.json files.

1. A neural model with more than four of nine origins where at least two of three seeds have P_stop mean IC <= 0 is
   excluded in that universe; four such origins are not enough.
2. The same pattern in a LightGBM reference is reported as a reference problem (the author decides), never excluded.
3. A failed time-forcing check is listed, for MASTER at its own location (rules.orig.selection.time_forcing).
4. TEST scores are never read: they are written as a string that would fail on any access.
Usage: python -m rsi_engine.xmarket.test_check_runs
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

from rsi_engine.xmarket import analyze as A, check_runs as C, origins as O

MODELS = (A.REFERENCE,) + A.NETS + A.SENSITIVITY_REFERENCES


def write(cfg, u, m, o, s, pstop, tf=True):
    rule = A.RULES[m]
    body = {"scores": {"P_stop": {"mean_ic": pstop}, "TEST": "NOT TO BE READ"}}
    if m == "master":
        body["selection"] = {"time_forcing": {"passed": tf}}
    else:
        body["time_forcing"] = {"passed": tf}
    f = cfg.path(u, m, o, s)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"model": m, "seed": s, "rules": {rule: body}}))


def build(tmp, bad):
    """bad = {(universe, model): number of origins with two bad seeds}."""
    cfg = A.Config(runs=Path(tmp) / "runs", pilot_runs=Path(tmp) / "pilot")
    for u in cfg.universes:
        for m in MODELS:
            n_bad = bad.get((u, m), 0)
            for i, o in enumerate(cfg.all_years):
                for j, s in enumerate(cfg.seeds):
                    write(cfg, u, m, o, s, -0.01 if (i < n_bad and j < 2) else 0.03)
    return cfg


def check_rules():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = build(tmp, {("csi800", "gru"): 5, ("csi800", "lift"): 4, ("csi300", "lgbm"): 5})
        write(cfg, "csi800", "master", "Y2019", 1, 0.03, tf=False)
        res = C.run_checks(cfg)
        assert res["pstop_exclusions"] == {"csi800": ["gru"]}, res
        assert res["reference_problems"] == ["csi300/lgbm"], res
        assert res["time_forcing_failures"] == ["csi800/master/Y2019/seed_1"], res
        assert res["needs_author"] is True
    with tempfile.TemporaryDirectory() as tmp:
        res = C.run_checks(build(tmp, {}))
        assert res == {"pstop_exclusions": {}, "reference_problems": [], "time_forcing_failures": [],
                       "unreadable": [], "needs_author": False}, res


def main():
    check_rules()
    print("all checks passed")


if __name__ == "__main__":
    main()
