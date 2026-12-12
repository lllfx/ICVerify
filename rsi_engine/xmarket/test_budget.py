"""Known-truth checks of rsi_engine/xmarket/budget.py on its own simulator (no data needed).

1. Size: with no effect the wrong-claim rate stays near 5% (tolerance as in test_stats.check_direction).
2. Power: a large effect over three years is almost always found with the right sign.
3. Seeds barely help when the seed-specific share is small, and clearly help when it is large.
4. At equal cost, one seed over three years finds a moderate effect at least as often as three seeds over one year
   when the seed-specific share is small (the pilot's finding, here a property of the simulator).
Usage: python -m rsi_engine.xmarket.test_budget
"""
from __future__ import annotations

import numpy as np

from rsi_engine.xmarket import budget as B

SD, PHI = 0.10, 0.6


def rate(share, seeds, years, effect, reps=2000, seed=0):
    return B.simulate(SD, PHI, share, seeds, years, effect, reps=reps, rng=np.random.default_rng(seed))


def check_size():
    r = rate(0.1, 1, 3, 0.0)
    assert r["correct_rate"] is None and r["reps"] == 2000
    assert r["wrong_claim_rate"] <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 2000) + 0.02, r
    return r["wrong_claim_rate"]


def check_power():
    r = rate(0.1, 1, 3, 0.05, reps=400)
    assert r["correct_rate"] >= 0.95, r
    return r["correct_rate"]


def check_seeds():
    low1, low3 = rate(0.05, 1, 1, 0.015, seed=1), rate(0.05, 3, 1, 0.015, seed=2)
    assert abs(low3["correct_rate"] - low1["correct_rate"]) < 0.05, (low1, low3)
    high1, high3 = rate(0.9, 1, 1, 0.015, seed=3), rate(0.9, 3, 1, 0.015, seed=4)
    assert high3["correct_rate"] - high1["correct_rate"] >= 0.10, (high1, high3)
    return {"low_share": [low1["correct_rate"], low3["correct_rate"]],
            "high_share": [high1["correct_rate"], high3["correct_rate"]]}


def check_equal_cost():
    years, seeds = rate(0.1, 1, 3, 0.015, seed=5), rate(0.1, 3, 1, 0.015, seed=6)
    assert years["correct_rate"] >= seeds["correct_rate"], (years, seeds)
    return {"1x3": years["correct_rate"], "3x1": seeds["correct_rate"]}


def check_seed_offset():
    """A per-seed annual mean offset (post hoc, 2026-12-11) makes single-seed claims at zero effect far more frequent,
    and averaging seeds shrinks it; offset 0 keeps the original model."""
    one = B.simulate(SD, PHI, 0.1, 1, 1, 0.0, reps=1500, rng=np.random.default_rng(7), seed_offset_sd=0.02)
    three = B.simulate(SD, PHI, 0.1, 3, 1, 0.0, reps=1500, rng=np.random.default_rng(8), seed_offset_sd=0.02)
    none = B.simulate(SD, PHI, 0.1, 1, 1, 0.0, reps=1500, rng=np.random.default_rng(9), seed_offset_sd=0.0)
    assert one["wrong_claim_rate"] >= 0.20, one
    assert one["wrong_claim_rate"] - three["wrong_claim_rate"] >= 0.05, (one, three)
    assert none["wrong_claim_rate"] <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 1500) + 0.02, none
    return {"one_seed": one["wrong_claim_rate"], "three_seeds": three["wrong_claim_rate"], "no_offset": none["wrong_claim_rate"]}


def check_estimate_noise():
    """estimate_noise() recovers the daily SD, the one-seed daily share and a planted seed offset."""
    rng = np.random.default_rng(11)
    S, T, years, sd_c, sd_s, sd_b = 3, 2000, 6, 0.08, 0.04, 0.010
    parts = []
    for _ in range(years):
        common = B.ar1(rng, T, PHI, sd_c ** 2)
        parts.append(np.array([common + B.ar1(rng, T, PHI, sd_s ** 2) + rng.normal(0, sd_b) for _ in range(S)]))
    est = B.estimate_noise(parts)
    total = np.sqrt(sd_c ** 2 + sd_s ** 2)
    assert abs(est["daily_sd"] - total) < 0.1 * total, est
    assert abs(est["seed_share"] - sd_s ** 2 / total ** 2) < 0.05, est
    assert abs(est["ar1"] - PHI) < 0.05, est
    assert 0.005 < est["seed_offset_sd"] < 0.016, est  # 18 seed-years: a loose but informative band
    flat = B.estimate_noise([p - p.mean(axis=1, keepdims=True) + p.mean() for p in parts])
    assert flat["seed_offset_sd"] < 0.004, flat  # offsets removed -> nothing beyond daily noise
    return est


def main():
    out = {"size": check_size(), "power": check_power(), "seeds": check_seeds(), "equal_cost": check_equal_cost(),
           "seed_offset": check_seed_offset(), "estimate_noise": check_estimate_noise()}
    print(out)
    print("all checks passed")


if __name__ == "__main__":
    main()
