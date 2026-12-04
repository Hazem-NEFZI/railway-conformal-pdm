"""Finite-sample conformal quantiles.

All conformal procedures in this package reduce to one of two primitives:

* :func:`conformal_quantile` -- the classical split-conformal quantile, i.e. the
  ``ceil((n + 1)(1 - alpha))``-th smallest calibration score (Vovk et al., 2005;
  Lei et al., 2018).  It returns ``+inf`` when that rank exceeds ``n``.
* :func:`weighted_conformal_quantile` -- the quantile of the weighted empirical
  distribution ``sum_i w_i delta_{S_i} + w_test delta_{+inf}`` normalised by
  ``sum_i w_i + w_test``.  With unit weights and ``w_test = 1`` it coincides with
  :func:`conformal_quantile`.  It is used by non-exchangeable conformal
  prediction (Barber et al., 2023) and by the unit-level (hierarchical)
  calibration introduced in :mod:`railcp.conformal.regression`.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-9


def conformal_rank(n: int, alpha: float) -> int:
    """Rank ``k = ceil((n + 1)(1 - alpha))`` used by split conformal prediction.

    A tiny tolerance protects against floating point round-off such as
    ``(1 - 0.1) * 100 = 90.00000000000001``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return int(np.ceil((n + 1) * (1.0 - alpha) - _EPS))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile of ``scores`` at miscoverage level ``alpha``.

    Returns the ``k``-th smallest score with ``k = ceil((n + 1)(1 - alpha))`` and
    ``+inf`` if ``k > n`` (too few calibration points for the requested level).
    """
    s = np.asarray(scores, dtype=float).ravel()
    s = s[~np.isnan(s)]
    n = s.size
    if n == 0:
        return np.inf
    k = conformal_rank(n, alpha)
    if k > n:
        return np.inf
    return float(np.partition(s, k - 1)[k - 1])


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    test_weight: float = 1.0,
) -> float:
    """Weighted conformal quantile.

    Returns the smallest calibration score ``s`` such that

    ``sum_{i : S_i <= s} w_i >= (1 - alpha) * (sum_i w_i + test_weight)``,

    i.e. the ``(1 - alpha)``-quantile of the distribution that puts mass
    ``w_i`` on each score and mass ``test_weight`` on ``+inf``.  Returns
    ``+inf`` when no calibration score satisfies the inequality.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s = np.asarray(scores, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    if s.shape != w.shape:
        raise ValueError("scores and weights must have the same shape")
    if np.any(w < 0) or test_weight < 0:
        raise ValueError("weights must be non-negative")
    keep = ~np.isnan(s) & (w > 0)
    s, w = s[keep], w[keep]
    if s.size == 0:
        return np.inf
    order = np.argsort(s, kind="mergesort")
    s, w = s[order], w[order]
    cum = np.cumsum(w)
    target = (1.0 - alpha) * (cum[-1] + test_weight)
    # Ties: the CDF is right-continuous, so the first index whose cumulative
    # weight reaches the target gives the correct score value.
    idx = int(np.searchsorted(cum, target - _EPS * max(1.0, target), side="left"))
    if idx >= s.size:
        return np.inf
    return float(s[idx])


def conformal_pvalues(cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """Conformal p-values ``p(x) = (1 + #{i : S_i >= s(x)}) / (n + 1)``.

    Large scores mean "more anomalous".  Under exchangeability of the test
    point with the calibration points, ``P(p <= t) <= t`` for every ``t``
    (super-uniformity), which is what makes false-alarm control possible.
    """
    cal = np.sort(np.asarray(cal_scores, dtype=float).ravel())
    cal = cal[~np.isnan(cal)]
    t = np.asarray(test_scores, dtype=float)
    n = cal.size
    # number of calibration scores >= t  =  n - (number strictly smaller than t)
    n_ge = n - np.searchsorted(cal, t, side="left")
    return (1.0 + n_ge) / (n + 1.0)
