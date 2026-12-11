"""Daily scores, time forcing and the acceptance rules compared in E1.

Arms:
  N      naive: mean IC on the promotion window exceeds stock
  G      statistical gate: paired one-sided t-test on daily IC differences,
         days treated as independent, alpha 0.05 per decision (PACE/SAGE style)
  F      full: time forcing, then HAC lower bound > delta + 2*sigma0, RankIC
         and per-seed guards
  F-TF   F without time forcing
  F-NC   F with an i.i.d. t lower bound > delta instead of the HAC rule
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import beta, t as student_t

from rsi_engine.specpilot.hac_math import hac_interval

DELTA = 0.002
RANKIC_FLOOR = -0.001
SEED_FLOOR = -0.01
TF_ABS, TF_REL = 1e-9, 1e-6
TF_MARGIN = 0.005


def rowwise_corr(p, y):
    """Pearson correlation per row over entries where both are finite."""
    m = np.isfinite(p) & np.isfinite(y)
    n = m.sum(axis=1)
    p0, y0 = np.where(m, p, 0.0), np.where(m, y, 0.0)
    pm, ym = p0.sum(1) / n, y0.sum(1) / n
    pc, yc = np.where(m, p - pm[:, None], 0.0), np.where(m, y - ym[:, None], 0.0)
    return (pc * yc).sum(1) / np.sqrt((pc * pc).sum(1) * (yc * yc).sum(1))


def rowwise_rank(x):
    out = pd.DataFrame(x).rank(axis=1).to_numpy()
    return out


def daily_ic(pred, label, rank=False):
    """pred, label: Series indexed (datetime, instrument). Returns Series by date."""
    p = pred.unstack("instrument")
    y = label.reindex(pred.index).unstack("instrument").reindex(index=p.index, columns=p.columns)
    pv, yv = p.to_numpy(float), y.to_numpy(float)
    both = np.isfinite(pv) & np.isfinite(yv)
    pv, yv = np.where(both, pv, np.nan), np.where(both, yv, np.nan)
    if rank:
        pv, yv = rowwise_rank(pv), rowwise_rank(yv)
    return pd.Series(rowwise_corr(pv, yv), index=p.index)


def score(preds, label):
    """preds: DataFrame of pred_* columns. Returns per-seed daily IC and RankIC frames."""
    ic = pd.DataFrame({c: daily_ic(preds[c], label) for c in preds})
    ric = pd.DataFrame({c: daily_ic(preds[c], label, rank=True) for c in preds})
    return ic, ric


def seed_noise(stock_ic):
    """Mean absolute mean-IC gap between disjoint seed groups of the stock system.

    This is retraining noise.  It enters the promotion margin only for
    candidates whose seeds are trained independently of the stock seeds.
    Plug-ins on frozen stock predictions are compared seed for seed against
    the same stock seeds, so this noise cancels in the paired difference and
    their margin uses sigma0 = 0.
    """
    seeds = list(stock_ic.columns)
    gaps = []
    for a in combinations(seeds, 2):
        rest = [s for s in seeds if s not in a]
        for b in combinations(rest, 2):
            if a < b:
                gaps.append(abs((stock_ic[list(a)].mean(1) - stock_ic[list(b)].mean(1)).mean()))
    return float(np.mean(gaps))


def iid_lower(d, one_sided=0.95):
    n = len(d)
    return float(d.mean() - student_t.ppf(one_sided, n - 1) * d.std(ddof=1) / np.sqrt(n))


def hac_lower(d, positions):
    return hac_interval(d.to_numpy(), confidence=0.90, positions=positions)["lower"]


def time_forcing_verdict(diffs, stock_rate=0.0):
    """diffs: list of (full_pred, truncated_pred) arrays. Reject if the mismatch
    rate's Clopper-Pearson 95% lower bound exceeds stock's rate + margin."""
    mism = n = 0
    for full, trunc in diffs:
        full, trunc = np.asarray(full, float), np.asarray(trunc, float)
        bad = ~np.isclose(full, trunc, rtol=TF_REL, atol=TF_ABS, equal_nan=False)
        mism += int(bad.sum())
        n += len(full)
    rate = mism / n
    lower = float(beta.ppf(0.05, mism, n - mism + 1)) if mism else 0.0
    return {"mismatch": mism, "rows": n, "rate": rate, "cp95_lower": lower,
            "passed": lower <= stock_rate + TF_MARGIN}


def decide(cand_ic, cand_ric, stock_ic, stock_ric, positions, sigma0, tf_passed):
    d_seed = cand_ic - stock_ic
    d = d_seed.mean(axis=1)
    rd = (cand_ric - stock_ric).mean(axis=1)
    guards = bool(rd.mean() >= RANKIC_FLOOR and d_seed.mean().min() >= SEED_FLOOR)
    lb_hac = hac_lower(d, positions)
    lb_iid = iid_lower(d)
    t_stat = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    hac_ok = lb_hac > DELTA + 2 * sigma0
    return {
        "mean_ic_gain": float(d.mean()), "mean_rankic_gain": float(rd.mean()),
        "worst_seed_gain": float(d_seed.mean().min()), "hac_lower": lb_hac, "iid_lower": lb_iid,
        "t_stat": t_stat, "time_forcing_passed": tf_passed,
        "N": bool(d.mean() > 0),
        "G": bool(t_stat > student_t.ppf(0.95, len(d) - 1)),
        "F": bool(tf_passed and hac_ok and guards),
        "F-TF": bool(hac_ok and guards),
        "F-NC": bool(tf_passed and lb_iid > DELTA and guards),
    }


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (p, max(0.0, centre - half), min(1.0, centre + half))
