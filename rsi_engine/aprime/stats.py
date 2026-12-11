"""A' pilot statistics (PILOT_PREREG_v1, sections 5 and 6).

claims()      three one-sided p values of one comparison on its daily differences d_t (seed-averaged IC difference),
              with the prewhitened Newey-West standard error of rsi_engine/specpilot/hac_math.py and t(df) reference:
                p_sup  H0: Delta <= +delta   (claim: better by more than delta)
                p_inf  H0: Delta >= -delta   (claim: worse by more than delta)
                p_eq   TOST, max of the tests of H0: Delta <= -delta and H0: Delta >= +delta (claim: within +-delta)
four_states() Holm over all 3 x (number of comparisons) p values at family-wise level alpha; a comparison is
              "better", "worse" or "equivalent" if that claim is rejected after correction, else "inconclusive".
mcs()         Model Confidence Set (Hansen, Lunde and Nason 2011), T_max statistic, moving-block bootstrap, on daily
              losses (here -IC); answers which models cannot be excluded from the best set, not equivalence.
known_truth_draw()  RQ3 generator: per-seed daily differences of several comparisons on one origin, each centred by
              the exact expectation of its resampled seed mean (rsi_engine/xarch/exp_a_corrected.expected_mean), plus a
              planted Delta; days are drawn in common blocks for all comparisons, so the dependence between models
              and across days is kept, and k of the S seeds are drawn without replacement.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import t as student_t

from rsi_engine.specpilot.hac_math import hac_interval

CLAIMS = ("better", "worse", "equivalent")


def claims(d, delta, lags=10):
    iv = hac_interval(np.asarray(d, dtype=float), lags=lags, positions=np.arange(len(d)))
    m, se, df = iv["mean"], iv["standard_error"], iv["degrees_of_freedom"]
    if not se > 0:
        raise ValueError("zero standard error")
    p_sup = float(student_t.sf((m - delta) / se, df))
    p_inf = float(student_t.cdf((m + delta) / se, df))
    p_eq = max(float(student_t.sf((m + delta) / se, df)), float(student_t.cdf((m - delta) / se, df)))
    return {"mean": m, "se": se, "df": df, "p": {"better": p_sup, "worse": p_inf, "equivalent": p_eq},
            "ci95": [iv["lower"], iv["upper"]]}


def holm(pvals, alpha):
    """Rejections of Holm's step-down procedure (family-wise error alpha)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p, kind="stable")
    reject = np.zeros(len(p), dtype=bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (len(p) - rank):
            reject[i] = True
        else:
            break
    return reject


def four_states(diffs, delta, alpha=0.05, lags=10):
    """{comparison: {"state", "mean", "se", "p", "p_holm_rejected"}} for {comparison: daily differences}."""
    res = {k: claims(v, delta, lags) for k, v in diffs.items()}
    keys = [(k, c) for k in res for c in CLAIMS]
    rej = dict(zip(keys, holm([res[k]["p"][c] for k, c in keys], alpha)))
    for k, r in res.items():
        won = [c for c in CLAIMS if rej[(k, c)]]
        r["state"] = won[0] if len(won) == 1 else ("inconclusive" if not won else "conflict")
        r["rejected"] = {c: bool(rej[(k, c)]) for c in CLAIMS}
    return res


def _block_index(T, b, rng, n=None):
    n = T if n is None else n
    starts = rng.integers(0, T - b + 1, size=-(-n // b))
    return np.concatenate([np.arange(s, s + b) for s in starts])[:n]


def mcs(losses, alpha=0.10, block=10, reps=1000, seed=0):
    """Model Confidence Set on a (models x days) loss matrix; returns the surviving model indices and p values."""
    L = np.asarray(losses, dtype=float)
    rng = np.random.default_rng(seed)
    T = L.shape[1]
    boots = [_block_index(T, block, rng) for _ in range(reps)]
    alive, pvals, p_running = list(range(L.shape[0])), {}, 0.0
    while len(alive) > 1:
        X = L[alive]
        dbar = X.mean(axis=1) - X.mean()
        bm = np.stack([X[:, ix].mean(axis=1) - X[:, ix].mean() for ix in boots])  # reps x m
        var = ((bm - dbar) ** 2).mean(axis=0)
        t_i = dbar / np.sqrt(var)
        t_max = t_i.max()
        t_boot = ((bm - dbar) / np.sqrt(var)).max(axis=1)
        p = float(np.mean(t_boot >= t_max))
        p_running = max(p_running, p)
        worst = alive[int(np.argmax(t_i))]
        pvals[worst] = p_running
        if p_running >= alpha:
            break
        alive.remove(worst)
    for m in alive:
        pvals.setdefault(m, 1.0)
    return {"set": sorted(alive), "p": pvals}


def known_truth_draw(series, truths, k, rng, block=10):
    """One synthetic replicate: {comparison: daily differences (seed mean over k drawn seeds)}.

    series: {comparison: (S x T) per-seed daily IC differences on one origin}; truths: {comparison: planted Delta}."""
    sys.path.insert(0, str(ROOT / "rsi_engine/xarch"))
    from exp_a_corrected import expected_mean
    T = next(iter(series.values())).shape[1]
    days = _block_index(T, block, rng)
    out = {}
    for name, X in series.items():
        c = expected_mean({"w": X.mean(axis=0)}, ("w",), block, T)
        seeds = rng.choice(X.shape[0], size=k, replace=False)
        out[name] = (X[seeds][:, days] - c).mean(axis=0) + truths[name]
    return out
