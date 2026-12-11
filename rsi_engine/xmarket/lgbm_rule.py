"""Training-label rules of the LightGBM reference (XMARKET_PREREG_v1, section 3, decision D3).  NumPy only.

official  Qlib's Alpha158 workflow: DropnaLabel, then CSZScoreNorm, i.e. every finite label of the day, z-scored per
          day (sample standard deviation, as pandas).  This is the "qlib_cszscore" rule of aprime/posthoc_lgbm_check.py
          and the reference of the confirmatory study.
pilot     the A' pilot's rule (CMR-Net's contract): drop int(2.5% * n) labels in each tail of the day, then z-score
          the rest.  Sensitivity analysis only.
The validation target is the per-day z-score of the finite labels under both rules, as in the pilot.
"""
import numpy as np

RULES = ("official", "pilot")


def zscore(v):
    return (v - v.mean()) / (v.std(ddof=1) + 1e-8)


def fit_targets(y, groups, rule):
    """(keep mask, target) for the learning rows; groups is [(day, positions)]."""
    if rule not in RULES:
        raise ValueError("unknown label rule: %s" % rule)
    y = np.asarray(y, dtype=np.float64)
    keep, target = np.zeros(len(y), bool), np.zeros(len(y))
    for _, pos in groups:
        pos = np.asarray(pos)
        pos = pos[np.isfinite(y[pos])]
        if rule == "pilot":
            k = int(0.025 * len(pos))
            pos = pos[np.argsort(y[pos], kind="stable")[k:len(pos) - k]]
        if len(pos) < 2:
            continue
        keep[pos], target[pos] = True, zscore(y[pos])
    return keep, target


def valid_targets(y, groups):
    return fit_targets(y, groups, "official")
