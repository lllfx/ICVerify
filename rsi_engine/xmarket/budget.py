"""Power and budget tool for comparisons of daily cross-sectional IC (KDD D&B deliverable; not part of the frozen
analysis, and it reads no evaluation data).

simulate() asks: given the noise of a daily IC difference between two models, how often does a two-sided 5% direction
test (stats.direction: prewhitened Newey-West, 10 lags, years joined without crossing terms) find an effect of a
given size with the right sign, and how often does it make a wrong claim, for a budget of k seeds and Y evaluation
years?  Noise model per year: the daily difference of the k-seed means is a common AR(1) series (variance
(1 - share) * sd^2) plus the mean of k independent seed-specific AR(1) series (variance share * sd^2 each), plus the
effect.  share is the seed-specific share of the daily variance with one seed; the AR(1) coefficient is the same for
both parts.  "Correct" and "wrong" are defined as in analyze.truth_job.
Usage: python -m rsi_engine.xmarket.budget --sd 0.10 --ar1 0.6 --share 0.1 --seeds 1,3 --years 1,3,6 --effect 0.01
"""
from __future__ import annotations

import argparse

import numpy as np

from rsi_engine.xmarket import stats as X

BURN = 100


def ar1(rng, n, phi, var):
    """Stationary AR(1) of length n with marginal variance var."""
    e = rng.normal(0.0, np.sqrt(var * (1 - phi ** 2)), n + BURN)
    x = np.empty_like(e)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, len(e)):
        x[t] = phi * x[t - 1] + e[t]
    return x[BURN:]


def simulate(daily_sd, ar1_phi, seed_share, seeds, years, effect, days_per_year=237, reps=1000, alpha=0.05, rng=None,
             seed_offset_sd=0.0):
    """{"correct_rate": float | None (None at effect 0), "wrong_claim_rate": float, "reps": int}.

    seed_offset_sd (added post hoc on 2026-12-11, after the frozen analysis): each seed of each year also carries a
    constant offset drawn from N(0, seed_offset_sd^2), the part of seed noise that persists over the whole year and that
    a daily HAC interval does not see.  0 gives the original model."""
    rng = rng or np.random.default_rng()
    v_common, v_seed = (1 - seed_share) * daily_sd ** 2, seed_share * daily_sd ** 2
    better = worse = 0
    for _ in range(reps):
        parts = []
        for _ in range(years):
            d = ar1(rng, days_per_year, ar1_phi, v_common) if v_common > 0 else np.zeros(days_per_year)
            if v_seed > 0:
                d = d + np.mean([ar1(rng, days_per_year, ar1_phi, v_seed) for _ in range(seeds)], axis=0)
            if seed_offset_sd > 0:
                d = d + float(np.mean(rng.normal(0.0, seed_offset_sd, seeds)))
            parts.append(d + effect)
        r = X.direction(parts)
        if r["p"] <= alpha:
            better += r["mean"] > 0
            worse += r["mean"] < 0
    correct = None if effect == 0 else (better if effect > 0 else worse) / reps
    wrong = (better + worse if effect == 0 else (worse if effect > 0 else better)) / reps
    return {"correct_rate": correct, "wrong_claim_rate": wrong, "reps": reps}


def estimate_noise(years, lags=X.LAGS):
    """Noise parameters of one comparison for simulate(), from [seeds x days] arrays of daily IC differences (one array
    per year; at least two seeds).  Post hoc (2026-12-11).

    daily_sd        SD of a single seed's daily difference around its own annual mean, pooled over seeds and years
    ar1             lag-1 autocorrelation of those single-seed series, pooled
    seed_share      seed-specific share of that daily variance: residuals from the seed mean, scaled by S/(S-1)
    seed_offset_sd  SD of the seeds' annual means beyond what their seed-specific daily noise implies: between-seed
                    variance of the annual means minus mean_s lrv(seed-specific residual) / T, floored at 0, averaged
                    over years with day weights"""
    tot_var = num1 = den1 = seed_var = off = w = 0.0
    for a in years:
        a = np.asarray(a, dtype=float)
        S, T = a.shape
        c = a - a.mean(axis=1, keepdims=True)
        tot_var += (c * c).sum() / (S * T) * T
        num1 += (c[:, 1:] * c[:, :-1]).sum()
        den1 += (c * c).sum()
        e = (a - a.mean(axis=0)) * np.sqrt(S / (S - 1))
        seed_var += (e - e.mean(axis=1, keepdims=True)).var(axis=1).mean() * T
        daily_part = np.mean([X.lrv(row, lags) for row in e]) / T
        off += max(0.0, float(a.mean(axis=1).var(ddof=1)) - daily_part) * T
        w += T
    var = tot_var / w
    return {"daily_sd": float(np.sqrt(var)), "ar1": float(num1 / den1), "seed_share": float(seed_var / w / var),
            "seed_offset_sd": float(np.sqrt(off / w))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sd", type=float, required=True, help="daily SD of the IC difference")
    ap.add_argument("--ar1", type=float, required=True, help="lag-1 autocorrelation of the daily difference")
    ap.add_argument("--share", type=float, required=True, help="seed-specific share of the daily variance, one seed")
    ap.add_argument("--seeds", default="1,3")
    ap.add_argument("--years", default="1,3,6")
    ap.add_argument("--effect", type=float, required=True)
    ap.add_argument("--days", type=int, default=237)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    print("seeds years correct_rate wrong_claim_rate (effect %.4f, %d reps)" % (args.effect, args.reps))
    for k in (int(x) for x in args.seeds.split(",")):
        for y in (int(x) for x in args.years.split(",")):
            r = simulate(args.sd, args.ar1, args.share, k, y, args.effect, args.days, args.reps, rng=rng)
            c = "-" if r["correct_rate"] is None else "%.3f" % r["correct_rate"]
            print("%5d %5d %12s %16.3f" % (k, y, c, r["wrong_claim_rate"]))


if __name__ == "__main__":
    main()
