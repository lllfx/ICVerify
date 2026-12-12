"""Post-hoc budget-tool calibration with seed offsets (2026-12-11, after the single frozen analysis run).

For each tier (CSI800 confirmatory years, CSI300 descriptive years) and each neural model vs LightGBM, estimate_noise()
reads the per-seed daily TEST IC differences of the formal runs; the medians over the seven comparisons drive
budget.simulate.  Two offset settings are compared with the known-truth layer of the frozen analysis:
  offset_full   seed_offset_sd as estimated: the prediction for new seeds (the population is all possible seeds)
  offset_2/3    seed_offset_sd * sqrt(2/3): mimics the known-truth layer, whose seed population is the three observed
                seeds and whose zero is their mean, so one drawn seed deviates from it by (1 - 1/3) of the offset variance
  no_offset     the original tool
This reads TEST data and is post hoc; it does not change any preregistered result.
Usage: python -m rsi_engine.xmarket.budget_calibration_v2 > rsi_results/xmarket/formal_001/budget_calibration_v2.txt
"""
import json
from pathlib import Path

import numpy as np

from rsi_engine.xmarket import analyze as A, budget as B

OUT = Path("rsi_results/xmarket/formal_001")
cfg = A.Config(runs=Path("rsi_runs/xmarket/formal_001"), pilot_runs=Path("rsi_runs/aprime/pilot_001"), workers=1)
data = A.load_all(cfg)
t = json.loads((OUT / "known_truth.json").read_text())
tiers = {"csi800": (cfg.confirmatory["csi800"], t["rows"]), "csi300": (cfg.descriptive["csi300"], t["descriptive_csi300"]["rows"])}
for u, (years, rows) in tiers.items():
    ests = {m: B.estimate_noise([data[u][m][o] - data[u][cfg.reference][o] for o in years]) for m in cfg.nets}
    p = {k: float(np.median([e[k] for e in ests.values()])) for k in ("daily_sd", "ar1", "seed_share", "seed_offset_sd")}
    print("== %s (%d years) median over 7 comparisons: %s" % (u, len(years), {k: round(v, 4) for k, v in p.items()}))
    print("   per comparison seed_offset_sd:", {m: round(e["seed_offset_sd"], 4) for m, e in ests.items()})
    print("design  known_truth: correct@0.015 wrong@0 | no_offset | offset_2/3 | offset_full   (correct, wrong)")
    rng = np.random.default_rng(20261211)
    for k, Y in ((1, 1), (3, 1), (1, 3), (3, 2), (1, 6)):
        kt = [x["correct_rate"] for x in rows if x["seeds"] == k and x["years"] == Y and abs(x["truth"]) == 0.015
              and not x["heterogeneous"]]
        kz = [x["wrong_claim_rate"] for x in rows if x["seeds"] == k and x["years"] == Y and x["truth"] == 0
              and not x["heterogeneous"]]
        if not kt:
            continue
        cells = []
        for off in (0.0, p["seed_offset_sd"] * np.sqrt(2 / 3), p["seed_offset_sd"]):
            c = B.simulate(p["daily_sd"], p["ar1"], p["seed_share"], k, Y, 0.015, reps=800, rng=rng, seed_offset_sd=off)
            z = B.simulate(p["daily_sd"], p["ar1"], p["seed_share"], k, Y, 0.0, reps=2000, rng=rng, seed_offset_sd=off)
            cells.append("%.3f %.3f" % (c["correct_rate"], z["wrong_claim_rate"]))
        print("(%d,%d)   %.3f %.3f            | %s | %s | %s" % (k, Y, np.mean(kt), np.mean(kz), *cells))
