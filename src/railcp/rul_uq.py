"""Uncertainty quantification methods for RUL predictions (shared by experiments and the app).

Inputs are DataFrames of model outputs as produced by
:meth:`railcp.models.registry.RULBundle.predict` with columns ``unit``, ``y``
(capped RUL), ``rul_true``, ``ens_mu``, ``ens_sigma``, ``mc_mu``, ``mc_sigma``
and ``q_<tau>`` for the trained quantile levels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .conformal import ConformalizedQuantileRegressor, SplitConformalRegressor, bin_by_edges

MONDRIAN_EDGES = [30, 60, 90]           # bins of the *predicted* RUL (cycles)
TWO_SIDED_METHODS = [
    "MC dropout (Gaussian)", "Deep ensemble (Gaussian)", "Quantile regression (raw)",
    "Split CP (pooled windows)", "Unit-level CP", "Unit-level normalized CP", "Unit-level CQR",
    "Unit-level Mondrian normalized CP",
]
CONFORMAL_METHODS = TWO_SIDED_METHODS[3:]
NEEDS_TRAINED_QUANTILE = {"Quantile regression (raw)", "Unit-level CQR"}


def qcol(tau: float) -> str:
    return f"q_{tau}"


# --------------------------------------------------------------------------- methods
def two_sided_methods(cal: pd.DataFrame, test: pd.DataFrame, alpha: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """All two-sided intervals for the capped RUL target ``y``."""
    z = norm.ppf(1 - alpha / 2)
    out = {}
    out["MC dropout (Gaussian)"] = (test.mc_mu - z * test.mc_sigma, test.mc_mu + z * test.mc_sigma)
    out["Deep ensemble (Gaussian)"] = (test.ens_mu - z * test.ens_sigma, test.ens_mu + z * test.ens_sigma)
    lo_t, hi_t = qcol(round(alpha / 2, 4)), qcol(round(1 - alpha / 2, 4))
    has_q = lo_t in test.columns and hi_t in test.columns   # quantile net trained at this level?
    if has_q:
        out["Quantile regression (raw)"] = (test[lo_t], test[hi_t])

    cp = SplitConformalRegressor().calibrate(cal.y, cal.ens_mu)
    out["Split CP (pooled windows)"] = cp.predict_interval(test.ens_mu, alpha=alpha)
    cp = SplitConformalRegressor().calibrate(cal.y, cal.ens_mu, units=cal.unit)
    out["Unit-level CP"] = cp.predict_interval(test.ens_mu, alpha=alpha)
    cp = SplitConformalRegressor(score="normalized").calibrate(cal.y, cal.ens_mu, cal.ens_sigma, units=cal.unit)
    out["Unit-level normalized CP"] = cp.predict_interval(test.ens_mu, test.ens_sigma, alpha=alpha)
    if has_q:
        cq = ConformalizedQuantileRegressor().calibrate(cal.y, cal[lo_t], cal[hi_t], units=cal.unit)
        out["Unit-level CQR"] = cq.predict_interval(test[lo_t], test[hi_t], alpha=alpha)
    g_cal = bin_by_edges(cal.ens_mu, MONDRIAN_EDGES)
    g_te = bin_by_edges(test.ens_mu, MONDRIAN_EDGES)
    cp = SplitConformalRegressor(score="normalized").calibrate(cal.y, cal.ens_mu, cal.ens_sigma, units=cal.unit, groups=g_cal)
    out["Unit-level Mondrian normalized CP"] = cp.predict_interval(test.ens_mu, test.ens_sigma, alpha=alpha, groups=g_te)
    return {k: (np.asarray(v[0], float), np.asarray(v[1], float)) for k, v in out.items()}


def lower_bound_methods(cal: pd.DataFrame, test: pd.DataFrame, alpha: float) -> dict[str, np.ndarray]:
    """One-sided lower confidence bounds on the *true* (uncapped) RUL."""
    z = norm.ppf(1 - alpha)
    out = {}
    out["MC dropout (Gaussian)"] = test.mc_mu - z * test.mc_sigma
    out["Deep ensemble (Gaussian)"] = test.ens_mu - z * test.ens_sigma
    has_q = qcol(round(alpha, 4)) in test.columns
    if has_q:
        out["Quantile regression (raw)"] = test[qcol(round(alpha, 4))]
    y = cal.rul_true
    cp = SplitConformalRegressor(side="lower").calibrate(y, cal.ens_mu)
    out["Split CP (pooled windows)"] = cp.predict_interval(test.ens_mu, alpha=alpha)[0]
    cp = SplitConformalRegressor(side="lower").calibrate(y, cal.ens_mu, units=cal.unit)
    out["Unit-level CP"] = cp.predict_interval(test.ens_mu, alpha=alpha)[0]
    cp = SplitConformalRegressor(score="normalized", side="lower").calibrate(y, cal.ens_mu, cal.ens_sigma, units=cal.unit)
    out["Unit-level normalized CP"] = cp.predict_interval(test.ens_mu, test.ens_sigma, alpha=alpha)[0]
    if has_q:
        cq = ConformalizedQuantileRegressor(side="lower").calibrate(y, cal[qcol(round(alpha, 4))], None, units=cal.unit)
        out["Unit-level CQR"] = cq.predict_interval(test[qcol(round(alpha, 4))], None, alpha=alpha)[0]
    g_cal = bin_by_edges(cal.ens_mu, MONDRIAN_EDGES)
    g_te = bin_by_edges(test.ens_mu, MONDRIAN_EDGES)
    cp = SplitConformalRegressor(score="normalized", side="lower").calibrate(y, cal.ens_mu, cal.ens_sigma, units=cal.unit, groups=g_cal)
    out["Unit-level Mondrian normalized CP"] = cp.predict_interval(test.ens_mu, test.ens_sigma, alpha=alpha, groups=g_te)[0]
    return {k: np.asarray(v, float) for k, v in out.items()}
