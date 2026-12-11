"""Statistics of the cross-market confirmatory study (XMARKET_PREREG_v1, section 5).  NumPy and SciPy only.

Every test is on one series of daily differences d_t: two models' seed-mean daily IC, the evaluation years of one
universe in date order.  Standard error: the prewhitened Newey-West estimator of rsi_engine/specpilot/hac_math.py (10
lags, t reference), as in the pilot.  Years are joined with a gap of more than 10 positions, so no autocovariance term
and no prewhitening pair crosses a year boundary.

direction()        mean, standard error, two-sided p of H0: Delta = 0, 95% interval, daily SD, lag-1 autocorrelation,
                   MDE80 = 2.80 x SE (normal approximation for one two-sided 5% test; an order of magnitude)
equivalence_p()    TOST p of H0: |Delta| >= delta
direction_family() Holm over the two-sided p values of a family; state better / worse / inconclusive
pair_family()      Holm over the direction and the equivalence p of every pair (2 x pairs claims); a pair can be
                   "better" or "worse" and, separately, "within delta"
seed_share()       share of the long-run variance of the S-seed mean difference that is specific to seeds: per year,
                   common c = (S lrv(mean) - mean_s lrv(seed s)) / (S - 1) and seed-specific i = mean_s lrv - c (the
                   estimator of aprime/posthoc_pairs.py), averaged over years with day weights (each year demeaned on
                   its own, so differences between years' means do not count as common noise); share = (i/S)/(c+i/S)
planted_draw()     known-truth generator for one pair and one year (aprime/posthoc_budget.py): k seeds of each model
                   drawn independently, days drawn in common ten-day blocks, the difference centred by the exact
                   expectation of the resampled mean, plus a planted Delta
wilson()           Wilson score interval of a rate
mcs                the pilot's Model Confidence Set (aprime/stats.py), unchanged
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "rsi_engine/xarch", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np
from scipy.stats import norm, t as student_t

from rsi_engine.aprime.stats import _block_index, holm, mcs  # noqa: F401  (mcs re-exported)
from rsi_engine.specpilot.hac_math import hac_interval
from exp_a_corrected import expected_mean

LAGS, BLOCK, GAP = 10, 10, 11


def join(parts):
    """(values, positions) of yearly series in date order; consecutive years are GAP positions apart."""
    values = np.concatenate([np.asarray(p, dtype=float) for p in parts])
    pos, start = [], 0
    for p in parts:
        pos.append(np.arange(start, start + len(p)))
        start += len(p) + GAP
    return values, np.concatenate(pos)


def direction(parts):
    d, pos = join(parts)
    iv = hac_interval(d, lags=LAGS, positions=pos)
    m, se, df = iv["mean"], iv["standard_error"], iv["degrees_of_freedom"]
    if not se > 0:
        raise ValueError("zero standard error")
    c = d - d.mean()
    return {"mean": m, "se": se, "df": df, "t": m / se, "p": float(2 * student_t.sf(abs(m / se), df)),
            "ci95": [iv["lower"], iv["upper"]], "days": len(d), "years": len(parts), "daily_sd": float(d.std(ddof=1)),
            "ar1": float(iv["ar1_phi"]), "mde80": 2.80 * se}


def equivalence_p(res, delta):
    m, se, df = res["mean"], res["se"], res["df"]
    return max(float(student_t.sf((m + delta) / se, df)), float(student_t.cdf((m - delta) / se, df)))


def direction_family(series, alpha=0.05):
    """{name: direction() + "state", "holm_rejected"} for {name: [yearly daily differences]}."""
    res = {k: direction(v) for k, v in series.items()}
    rej = holm([r["p"] for r in res.values()], alpha)
    for r, hit in zip(res.values(), rej):
        r["holm_rejected"] = bool(hit)
        r["state"] = ("better" if r["mean"] > 0 else "worse") if hit else "inconclusive"
    return res


def pair_family(series, delta, alpha=0.05):
    res = {k: direction(v) for k, v in series.items()}
    for r in res.values():
        r["p_equivalence"] = equivalence_p(r, delta)
    keys = [(k, c) for k in res for c in ("p", "p_equivalence")]
    rej = dict(zip(keys, holm([res[k][c] for k, c in keys], alpha)))
    for k, r in res.items():
        r["state"] = ("better" if r["mean"] > 0 else "worse") if rej[(k, "p")] else "inconclusive"
        r["within_delta"] = bool(rej[(k, "p_equivalence")])
    return res


def lrv(x, lags=LAGS):
    x = np.asarray(x, dtype=float) - np.mean(x)
    T = len(x)
    v = (x * x).sum() / T
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (x[:-k] * x[k:]).sum() / T
    return float(v)


def seed_share(years):
    """years: [(S x T) per-seed daily differences of one year]; seeds are paired by index for the arithmetic only."""
    S = years[0].shape[0]
    days = sum(X.shape[1] for X in years)
    c = i = 0.0
    for X in years:
        if X.shape[0] != S or S < 2:
            raise ValueError("every year needs the same number (>= 2) of seeds")
        seed_lrv = float(np.mean([lrv(r) for r in X]))
        cy = (S * lrv(X.mean(axis=0)) - seed_lrv) / (S - 1)
        c += cy * X.shape[1] / days
        i += (seed_lrv - cy) * X.shape[1] / days
    total = c + i / S
    return {"lrv_common": c, "lrv_seed_specific": i, "seeds": S,
            "seed_specific_share": float((i / S) / total) if total > 0 else None,
            "se_ratio_infinite_seeds": float(np.sqrt(max(c, 0.0) / total)) if total > 0 else None}


def planted_draw(Xa, Xb, k, truth, rng):
    """One replicate of the daily difference b - a for one year, with expectation exactly `truth`."""
    T = Xa.shape[1]
    centre = expected_mean({"w": Xb.mean(axis=0) - Xa.mean(axis=0)}, ("w",), BLOCK, T)
    days = _block_index(T, BLOCK, rng)
    sa = rng.choice(Xa.shape[0], size=k, replace=False)
    sb = rng.choice(Xb.shape[0], size=k, replace=False)
    return Xb[sb][:, days].mean(axis=0) - Xa[sa][:, days].mean(axis=0) - centre + truth


def wilson(count, n, confidence=0.95):
    z = float(norm.ppf((1 + confidence) / 2))
    p = count / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(mid - half), float(mid + half)]
