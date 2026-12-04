"""Model-agnostic split conformal regression.

The wrappers below never touch the underlying model: they take *predictions*
(point predictions, scale estimates, or predicted quantiles) made by any fitted
model on a held-out calibration set, and return prediction intervals with a
finite-sample marginal coverage guarantee.  This keeps the conformal layer
independent from PyTorch / LightGBM / scikit-learn.

Score functions
---------------
``absolute``     s = |y - yhat|                       (Vovk et al., 2005; Lei et al., 2018)
``normalized``   s = |y - yhat| / sigma               (locally adaptive CP, Papadopoulos et al., 2008)
``cqr``          s = max(q_lo - y, y - q_hi)           (CQR, Romano et al., 2019)

Sides
-----
``two-sided``    [L, U]
``lower``        [L, +inf)  -- a one-sided lower confidence bound.  For remaining
                 useful life (RUL) this is the quantity a maintenance planner
                 needs: "with probability >= 1 - alpha the asset survives at
                 least L more cycles".
``upper``        (-inf, U]

Calibration schemes
-------------------
``units=None``   classical split conformal: calibration points are assumed
                 exchangeable with the test point.
``units=ids``    *unit-level (hierarchical) calibration*: calibration windows
                 come from a fleet of assets (engines, point machines, ...)
                 and windows of the same asset are dependent.  Every asset
                 receives total weight 1 (each of its ``m_i`` windows gets
                 weight ``1 / m_i``) and the test asset gets weight 1.  This
                 is valid when assets are exchangeable and the test window is
                 drawn uniformly from the test asset's life (see
                 ``docs/theory.md``, Theorem 3).
``groups=g``     Mondrian (group-conditional) calibration: one quantile per
                 group, where the group must be computable at test time (e.g.
                 a bin of the *predicted* RUL).  Combined with ``units`` the
                 weights stay ``1 / m_i`` (``m_i`` counts all windows of asset i)
                 and the test weight is the upper bound 1 (Theorem 4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Optional, Sequence

import numpy as np

from .quantiles import conformal_quantile, weighted_conformal_quantile

_SIDES = ("two-sided", "lower", "upper")


@dataclass
class ScoreCalibrator:
    """Stores calibration nonconformity scores and returns conformal quantiles.

    Parameters
    ----------
    scores : array (n,)
        Calibration nonconformity scores.
    units : array (n,), optional
        Asset / unit identifier of each calibration point (unit-level weighting).
    groups : array (n,), optional
        Mondrian group label of each calibration point.
    """

    scores: np.ndarray
    units: Optional[np.ndarray] = None
    groups: Optional[np.ndarray] = None
    _weights: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.scores = np.asarray(self.scores, dtype=float).ravel()
        n = self.scores.size
        if self.units is not None:
            self.units = np.asarray(self.units).ravel()
            if self.units.size != n:
                raise ValueError("units must have the same length as scores")
            _, inverse, counts = np.unique(self.units, return_inverse=True, return_counts=True)
            self._weights = 1.0 / counts[inverse]
        if self.groups is not None:
            self.groups = np.asarray(self.groups).ravel()
            if self.groups.size != n:
                raise ValueError("groups must have the same length as scores")

    @property
    def n(self) -> int:
        return int(self.scores.size)

    def quantile(self, alpha: float, group: Optional[Hashable] = None) -> float:
        """Conformal quantile for miscoverage ``alpha`` (optionally within ``group``)."""
        mask = np.ones(self.n, dtype=bool)
        if group is not None:
            if self.groups is None:
                raise ValueError("calibrator was built without groups")
            mask = self.groups == group
        if self._weights is None:
            return conformal_quantile(self.scores[mask], alpha)
        return weighted_conformal_quantile(self.scores[mask], self._weights[mask], alpha, test_weight=1.0)

    def quantiles_for(self, alpha: float, groups: Optional[np.ndarray]) -> np.ndarray | float:
        """Vectorised lookup: one quantile per test point (Mondrian) or a scalar."""
        if groups is None:
            return self.quantile(alpha)
        groups = np.asarray(groups)
        out = np.empty(groups.shape, dtype=float)
        for g in np.unique(groups):
            out[groups == g] = self.quantile(alpha, g)
        return out


def _check_side(side: str) -> None:
    if side not in _SIDES:
        raise ValueError(f"side must be one of {_SIDES}, got {side!r}")


class SplitConformalRegressor:
    """Split conformal intervals around point predictions.

    Examples
    --------
    >>> cp = SplitConformalRegressor(score="absolute", side="two-sided")
    >>> cp.calibrate(y_cal, yhat_cal)                      # doctest: +SKIP
    >>> lo, hi = cp.predict_interval(yhat_test, alpha=0.1)  # doctest: +SKIP
    """

    def __init__(self, score: str = "absolute", side: str = "two-sided", sigma_floor: float = 1e-6):
        if score not in ("absolute", "normalized"):
            raise ValueError("score must be 'absolute' or 'normalized'")
        _check_side(side)
        self.score = score
        self.side = side
        self.sigma_floor = sigma_floor
        self.calibrator: Optional[ScoreCalibrator] = None

    def _scale(self, sigma: Optional[np.ndarray], n: int) -> np.ndarray:
        if self.score == "absolute":
            return np.ones(n)
        if sigma is None:
            raise ValueError("normalized score requires sigma")
        return np.maximum(np.asarray(sigma, dtype=float).ravel(), self.sigma_floor)

    def nonconformity(self, y, yhat, sigma=None) -> np.ndarray:
        y = np.asarray(y, dtype=float).ravel()
        yhat = np.asarray(yhat, dtype=float).ravel()
        scale = self._scale(sigma, y.size)
        if self.side == "two-sided":
            return np.abs(y - yhat) / scale
        if self.side == "lower":
            return (yhat - y) / scale
        return (y - yhat) / scale

    def calibrate(self, y, yhat, sigma=None, units=None, groups=None) -> "SplitConformalRegressor":
        self.calibrator = ScoreCalibrator(self.nonconformity(y, yhat, sigma), units=units, groups=groups)
        return self

    def predict_interval(self, yhat, sigma=None, alpha: float = 0.1, groups=None):
        if self.calibrator is None:
            raise RuntimeError("call calibrate() first")
        yhat = np.asarray(yhat, dtype=float).ravel()
        scale = self._scale(sigma, yhat.size)
        q = self.calibrator.quantiles_for(alpha, groups)
        lo = yhat - q * scale
        hi = yhat + q * scale
        if self.side == "lower":
            hi = np.full_like(yhat, np.inf)
        elif self.side == "upper":
            lo = np.full_like(yhat, -np.inf)
        return lo, hi


class ConformalizedQuantileRegressor:
    """Conformalized quantile regression (CQR, Romano, Patterson & Candes, 2019).

    ``q_lo`` / ``q_hi`` are a model's predicted ``alpha/2`` and ``1 - alpha/2``
    quantiles (or ``alpha`` for the one-sided lower version).
    """

    def __init__(self, side: str = "two-sided"):
        _check_side(side)
        self.side = side
        self.calibrator: Optional[ScoreCalibrator] = None

    def nonconformity(self, y, q_lo, q_hi) -> np.ndarray:
        y = np.asarray(y, dtype=float).ravel()
        q_lo = np.asarray(q_lo, dtype=float).ravel() if q_lo is not None else None
        q_hi = np.asarray(q_hi, dtype=float).ravel() if q_hi is not None else None
        if self.side == "two-sided":
            return np.maximum(q_lo - y, y - q_hi)
        if self.side == "lower":
            return q_lo - y
        return y - q_hi

    def calibrate(self, y, q_lo, q_hi, units=None, groups=None) -> "ConformalizedQuantileRegressor":
        self.calibrator = ScoreCalibrator(self.nonconformity(y, q_lo, q_hi), units=units, groups=groups)
        return self

    def predict_interval(self, q_lo, q_hi, alpha: float = 0.1, groups=None):
        if self.calibrator is None:
            raise RuntimeError("call calibrate() first")
        q = self.calibrator.quantiles_for(alpha, groups)
        n = np.asarray(q_lo if q_lo is not None else q_hi).size
        lo = np.asarray(q_lo, dtype=float).ravel() - q if q_lo is not None else np.full(n, -np.inf)
        hi = np.asarray(q_hi, dtype=float).ravel() + q if q_hi is not None else np.full(n, np.inf)
        if self.side == "lower":
            hi = np.full(n, np.inf)
        elif self.side == "upper":
            lo = np.full(n, -np.inf)
        return lo, hi


def bin_by_edges(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Mondrian group labels from bin edges, e.g. bins of the *predicted* RUL.

    ``edges`` are the interior cut points; the result is an integer in
    ``0..len(edges)``.  The label only depends on test-time information, which
    is what makes Mondrian conformal prediction valid conditionally on it.
    """
    return np.digitize(np.asarray(values, dtype=float), np.asarray(edges, dtype=float), right=False)
