"""Evaluation metrics for prediction intervals and RUL models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo, hi, finite_only: bool = True) -> float:
    w = np.asarray(hi, float) - np.asarray(lo, float)
    if finite_only:
        w = w[np.isfinite(w)]
    return float(np.mean(w)) if w.size else float("nan")


def frac_infinite(lo, hi) -> float:
    w = np.asarray(hi, float) - np.asarray(lo, float)
    return float(np.mean(~np.isfinite(w)))


def interval_score(y, lo, hi, alpha: float) -> float:
    """Mean interval (Winkler) score of Gneiting & Raftery (2007); lower is better.

    An infinite interval has an infinite score, so the mean is ``inf`` as soon as
    one interval is unbounded (report ``frac_infinite`` alongside).
    """
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    if y.size == 0:
        return float("nan")
    with np.errstate(invalid="ignore"):
        s = (hi - lo) + (2.0 / alpha) * np.where(y < lo, lo - y, 0.0) + (2.0 / alpha) * np.where(y > hi, y - hi, 0.0)
    return float(np.mean(s))


def binomial_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval for a coverage proportion."""
    if n == 0:
        return float("nan"), float("nan")
    a = 1 - level
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def conditional_coverage(y, lo, hi, bins_of: np.ndarray, labels=None) -> pd.DataFrame:
    """Coverage and width per bin (e.g. per true-RUL bin)."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    df = pd.DataFrame({"bin": bins_of, "cov": (y >= lo) & (y <= hi), "w": hi - lo})
    g = df.groupby("bin")
    out = pd.DataFrame({"n": g.size(), "coverage": g["cov"].mean(), "mean_width": g["w"].apply(lambda s: s[np.isfinite(s)].mean())})
    if labels is not None:
        out.index = [labels[i] if i < len(labels) else str(i) for i in out.index]
    return out


def rolling_coverage(y, lo, hi, window: int) -> np.ndarray:
    cov = ((np.asarray(y) >= np.asarray(lo)) & (np.asarray(y) <= np.asarray(hi))).astype(float)
    return pd.Series(cov).rolling(window, min_periods=window).mean().to_numpy()


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def phm08_score(y, yhat) -> float:
    """Asymmetric PHM'08 challenge score (Saxena et al., 2008): late predictions cost more.

    ``d = yhat - y``; ``s = sum(exp(-d/13) - 1)`` if ``d < 0`` else ``exp(d/10) - 1``.
    """
    d = np.asarray(yhat, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def _median_finite(w: np.ndarray) -> float:
    w = w[np.isfinite(w)]
    return float(np.median(w)) if w.size else float("nan")


def summarize_intervals(y, lo, hi, alpha: float) -> dict:
    y = np.asarray(y, float)
    k = int(np.sum((y >= lo) & (y <= hi)))
    ci = binomial_ci(k, y.size)
    return {
        "n": int(y.size),
        "coverage": k / y.size if y.size else float("nan"),
        "coverage_ci95": ci,
        "mean_width": mean_width(lo, hi),
        "median_width": _median_finite(np.asarray(hi, float) - np.asarray(lo, float)),
        "frac_infinite": frac_infinite(lo, hi),
        "interval_score": interval_score(y, lo, hi, alpha),
        "interval_score_finite": _interval_score_finite(y, lo, hi, alpha),
    }


def _interval_score_finite(y, lo, hi, alpha: float) -> float:
    """Interval score restricted to the bounded intervals (pair with ``frac_infinite``)."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    m = np.isfinite(hi - lo)
    return interval_score(y[m], lo[m], hi[m], alpha) if m.any() else float("nan")
