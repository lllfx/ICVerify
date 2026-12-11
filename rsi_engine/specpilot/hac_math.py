"""AR(1)-prewhitened Newey-West inference for a paired date mean.

Fixed Bartlett lag 10 (twice the five-session label horizon), recoloring and
Student-t critical values. This is an approximate HAC interval, not an exact
small-sample guarantee. Dates are paired across seeds before inference.
"""
import numpy as np
from scipy.stats import t as student_t

from rsi_engine.specpilot.data_contract import ContractError


def newey_west_variance(values, lags=10, positions=None):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all() or lags < 0:
        raise ContractError("Invalid Newey-West mean series")
    pos = np.arange(len(x)) if positions is None else np.asarray(positions)
    if pos.shape != x.shape or not np.issubdtype(pos.dtype, np.integer) or (np.diff(pos) <= 0).any():
        raise ContractError("HAC positions must be strictly increasing trading-session integers")
    u = x-x.mean()
    meat = float(u @ u)
    lookup = {int(p): i for i, p in enumerate(pos)}
    for lag in range(1, lags+1):
        pairs = [(i, lookup[int(p)-lag]) for i, p in enumerate(pos) if int(p)-lag in lookup]
        covariance = sum(float(u[i]*u[j]) for i, j in pairs)
        meat += 2*(1-lag/(lags+1))*covariance
    # Bartlett covariance is positive semidefinite, allowing roundoff at zero.
    if meat < -1e-10*max(float(u @ u), 1e-30):
        raise ContractError("Negative Bartlett HAC variance")
    return max(0., meat)/(len(x)*(len(x)-1))


def hac_interval(values, lags=10, confidence=.95, positions=None, prewhiten=True):
    x = np.asarray(values, dtype=float)
    if x.ndim == 2:
        x = x.mean(axis=0)
    if x.ndim != 1 or len(x) < max(12, lags+3) or not np.isfinite(x).all() or not 0 < confidence < 1:
        raise ContractError("Invalid paired HAC interval input")
    pos = np.arange(len(x)) if positions is None else np.asarray(positions)
    if pos.shape != x.shape or not np.issubdtype(pos.dtype, np.integer) or (np.diff(pos) <= 0).any():
        raise ContractError("Invalid HAC trading-session positions")
    phi, clipped = 0., False
    if prewhiten:
        centered = x-x.mean()
        adjacent = np.flatnonzero(np.diff(pos) == 1)+1
        if len(adjacent) < max(10, lags+2):
            raise ContractError("Too few adjacent sessions for AR(1) prewhitening")
        left, right = centered[adjacent-1], centered[adjacent]
        denominator = float(left @ left)
        estimated = float(left @ right/denominator) if denominator > 1e-24 else 0.
        phi = float(np.clip(estimated, -.97, .97))
        clipped = estimated != phi
        innovations = right-phi*left
        # Use actual calendar lags; excluded/gap dates never become adjacent.
        variance = newey_west_variance(innovations, lags, pos[adjacent])/(1-phi)**2
        effective_n = len(innovations)
    else:
        variance = newey_west_variance(x, lags, pos)
        effective_n = len(x)
    se = float(np.sqrt(variance))
    critical = float(student_t.ppf((1+confidence)/2, effective_n-1))
    mean = float(x.mean()); lower, upper = mean-critical*se, mean+critical*se
    return dict(mean=mean, lower=lower, upper=upper, mean_delta=mean,
                ci95_lower=lower, ci95_upper=upper, standard_error=se,
                estimated_variance=variance, confidence=confidence, dates=len(x),
                innovation_dates=effective_n, degrees_of_freedom=effective_n-1,
                critical_value=critical, lags=lags, prewhiten=prewhiten,
                ar1_phi=phi, ar1_phi_clipped=clipped,
                method="AR1_prewhitened_Newey_West_Bartlett_t" if prewhiten else "Newey_West_Bartlett_t")


def power_report(deltas, c_days):
    interval = hac_interval(deltas)
    expected_se = interval["standard_error"]*np.sqrt(interval["dates"]/c_days)
    return dict(A_probe=interval, C_days_metadata_only=c_days,
                projected_C_95_half_width=float(1.96*expected_se),
                projected_C_MDE_80_percent_power_two_sided_5_percent=float((1.96+.8416212336)*expected_se),
                assumption="Development-only approximation; dependence/variance persist, fixed fitted seeds, no unseen confirmation",
                C_data_accessed=False)
