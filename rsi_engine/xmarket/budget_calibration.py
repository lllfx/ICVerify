"""Budget-tool calibration (plan Task 7 step 4), generated after the single analysis run.

budget.simulate with each tier's measured noise of the net-minus-LightGBM comparisons (mean daily SD and lag-1
autocorrelation over family 2; seed share from H1) against the known-truth layer, which resamples the real runs.
The two generate differences differently (simulation vs. resampling); agreement is a plausibility check only.
"""
import json

import numpy as np

from rsi_engine.xmarket import budget as B

OUT = "rsi_results/xmarket/formal_001/"
d = json.load(open(OUT + "decisions.json"))
t = json.load(open(OUT + "known_truth.json"))
tiers = {"csi800": (d["confirmatory"], d["H1_seed_share"], t["rows"]),
         "csi300": (d["descriptive_csi300"]["comparisons"], d["descriptive_csi300"]["H1_seed_share"],
                    t["descriptive_csi300"]["rows"])}
for u, (comp, h1, rows) in tiers.items():
    f2 = list(comp["family_2_each_net_minus_reference"].values())
    sd = float(np.mean([v["daily_sd"] for v in f2]))
    phi = float(np.mean([v["ar1"] for v in f2]))
    s3 = h1[u]["median_share"]  # seed-specific share of the long-run variance of the three-seed mean
    r = 3 * s3 / (1 - s3)       # seed-specific over common, one seed
    share1 = r / (1 + r)        # budget.simulate's share for one seed (long-run shares used as daily shares)
    print("== %s  daily_sd %.4f  ar1 %.3f  H1 median share (3 seeds) %.3f -> one-seed share %.3f"
          % (u, sd, phi, s3, share1))
    print("design(k,Y) truth  known_truth_correct budget_correct | known_truth_wrong@0 budget_wrong@0")
    rng = np.random.default_rng(20261209)
    for k, Y in ((1, 1), (3, 1), (1, 3), (3, 2), (1, 6)):
        kt = [x["correct_rate"] for x in rows if x["seeds"] == k and x["years"] == Y and abs(x["truth"]) == 0.015
              and not x["heterogeneous"]]
        kz = [x["wrong_claim_rate"] for x in rows if x["seeds"] == k and x["years"] == Y and x["truth"] == 0
              and not x["heterogeneous"]]
        if not kt:
            continue
        b = B.simulate(sd, phi, share1, k, Y, 0.015, reps=1000, rng=rng)
        z = B.simulate(sd, phi, share1, k, Y, 0.0, reps=2000, rng=rng)
        print("(%d,%d)       0.015  %.3f               %.3f          | %.3f               %.3f"
              % (k, Y, np.mean(kt), b["correct_rate"], np.mean(kz), z["wrong_claim_rate"]))
