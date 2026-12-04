"""Online conformal prediction for time series with delayed feedback.

In predictive maintenance a forecast issued at time ``t`` for horizon ``h`` is
only scored once the target is observed, i.e. ``delay`` steps later.  All the
procedures below respect that constraint: the interval issued at step ``t``
only uses nonconformity scores whose labels were revealed by step ``t``
(``s_1, ..., s_{t - delay}``).

Implemented methods (each returns ``lower, upper`` arrays of length ``T``):

* :func:`static_split`        -- split CP with a fixed calibration set (baseline).
* :func:`rolling_split`       -- split CP on the ``window`` most recent revealed scores.
* :func:`nexcp`               -- non-exchangeable CP with geometric weights
                                 ``rho^age`` (Barber, Candes, Ramdas & Tibshirani, 2023).
* :func:`aci`                 -- adaptive conformal inference (Gibbs & Candes, 2021),
                                 extended to delayed feedback.
* :func:`quantile_tracker`    -- online quantile tracking, the "P" part of conformal
                                 PID control (Angelopoulos, Candes & Tibshirani, 2023).

Scores are absolute residuals ``|y - yhat| / sigma`` (``sigma = 1`` by default),
so every interval has the form ``yhat +/- q_t * sigma``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .quantiles import conformal_quantile, weighted_conformal_quantile


@dataclass
class OnlineResult:
    lower: np.ndarray
    upper: np.ndarray
    q: np.ndarray                      # radius (in units of sigma) used at each step
    alpha_t: Optional[np.ndarray] = None  # ACI only

    @property
    def width(self) -> np.ndarray:
        return self.upper - self.lower


def _prep(y, yhat, sigma):
    y = np.asarray(y, dtype=float).ravel()
    yhat = np.asarray(yhat, dtype=float).ravel()
    sigma = np.ones_like(yhat) if sigma is None else np.maximum(np.asarray(sigma, dtype=float).ravel(), 1e-8)
    if not (y.size == yhat.size == sigma.size):
        raise ValueError("y, yhat and sigma must have the same length")
    scores = np.abs(y - yhat) / sigma
    return y, yhat, sigma, scores


def _assemble(yhat, sigma, q, alpha_t=None) -> OnlineResult:
    return OnlineResult(yhat - q * sigma, yhat + q * sigma, q, alpha_t)


def static_split(y, yhat, alpha: float, cal_scores, sigma=None) -> OnlineResult:
    """Split conformal with a fixed calibration set (no adaptation)."""
    _, yhat, sigma, _ = _prep(y, yhat, sigma)
    q = np.full(yhat.size, conformal_quantile(cal_scores, alpha))
    return _assemble(yhat, sigma, q)


def _history(cal_scores, scores):
    """Concatenate warm-start calibration scores and the online score stream."""
    warm = np.asarray(cal_scores if cal_scores is not None else [], dtype=float).ravel()
    return np.concatenate([warm, scores]), warm.size


def rolling_split(y, yhat, alpha: float, window: int, delay: int = 0, cal_scores=None, sigma=None) -> OnlineResult:
    """Split CP recomputed at each step on the ``window`` most recent revealed scores."""
    _, yhat, sigma, scores = _prep(y, yhat, sigma)
    hist, n0 = _history(cal_scores, scores)
    T = yhat.size
    q = np.empty(T)
    for t in range(T):
        end = n0 + t - delay          # scores hist[:end] are revealed at step t
        end = max(min(end, n0 + t), 0)
        start = max(0, end - window)
        q[t] = conformal_quantile(hist[start:end], alpha)
    return _assemble(yhat, sigma, q)


def nexcp(y, yhat, alpha: float, rho: float, delay: int = 0, cal_scores=None, sigma=None,
          max_history: Optional[int] = None) -> OnlineResult:
    """Non-exchangeable split CP with weights ``rho ** age`` on revealed scores.

    The test point gets weight 1 (Barber et al., 2023).  Scores whose weight is
    below ``1e-6`` are dropped for speed (``max_history`` overrides this).
    """
    if not 0.0 < rho <= 1.0:
        raise ValueError("rho must be in (0, 1]")
    _, yhat, sigma, scores = _prep(y, yhat, sigma)
    hist, n0 = _history(cal_scores, scores)
    if max_history is None:
        max_history = hist.size if rho == 1.0 else int(np.ceil(np.log(1e-6) / np.log(rho)))
    T = yhat.size
    q = np.empty(T)
    for t in range(T):
        end = max(min(n0 + t - delay, n0 + t), 0)
        start = max(0, end - max_history)
        s = hist[start:end]
        age = np.arange(s.size, 0, -1, dtype=float)       # most recent revealed score has age 1
        w = rho ** age
        q[t] = weighted_conformal_quantile(s, w, alpha, test_weight=1.0) if s.size else np.inf
    return _assemble(yhat, sigma, q)


def aci(y, yhat, alpha: float, gamma: float, delay: int = 0, cal_scores=None, sigma=None,
        window: Optional[int] = None, alpha_init: Optional[float] = None) -> OnlineResult:
    """Adaptive Conformal Inference (Gibbs & Candes, 2021) with delayed feedback.

    ``alpha_{t+1} = alpha_t + gamma * (alpha - err_{t-delay})`` where
    ``err_s = 1{y_s outside C_s(alpha_s)}`` is only known ``delay`` steps after
    step ``s``.  ``C_t(a)`` is the split-conformal interval at level ``a`` built
    on revealed scores (all of them, or the last ``window``).  By convention
    ``a <= 0`` gives the whole real line and ``a >= 1`` the empty set.

    Long-run guarantee (docs/theory.md, Proposition 6): for any sequence,
    ``|mean(err_1..err_{T-d}) - alpha| <= (max(a1, 1 - a1) + (d + 1) gamma) / (gamma (T - d))``.
    """
    _, yhat, sigma, scores = _prep(y, yhat, sigma)
    hist, n0 = _history(cal_scores, scores)
    T = yhat.size
    a = alpha if alpha_init is None else alpha_init
    alpha_t = np.empty(T)
    q = np.empty(T)
    err = np.zeros(T, dtype=bool)
    for t in range(T):
        alpha_t[t] = a
        end = max(min(n0 + t - delay, n0 + t), 0)
        start = 0 if window is None else max(0, end - window)
        if a <= 0.0:
            q[t] = np.inf
        elif a >= 1.0:
            q[t] = -np.inf                       # empty set: always an error
        else:
            q[t] = conformal_quantile(hist[start:end], a)
        err[t] = not (scores[t] <= q[t])
        # feedback for step t - delay becomes available at the end of step t
        s = t - delay
        if s >= 0:
            a = a + gamma * (alpha - float(err[s]))
    res = _assemble(yhat, sigma, q, alpha_t)
    # an "empty" interval is encoded as lower > upper
    empty = np.isneginf(q)
    res.lower[empty], res.upper[empty] = yhat[empty], yhat[empty] - 1e-12
    return res


def quantile_tracker(y, yhat, alpha: float, lr: float, delay: int = 0, cal_scores=None, sigma=None,
                     scale_window: int = 0, q_init: Optional[float] = None) -> OnlineResult:
    """Online quantile tracking (conformal PID, P-control only).

    ``q_{t+1} = q_t + eta_t * (err_{t-delay} - alpha)`` with
    ``err_s = 1{s_s > q_s}``.  If ``scale_window > 0`` the step is
    ``eta_t = lr * max(recent revealed scores)`` (scale-adaptive step);
    otherwise ``eta_t = lr``.  Long-run guarantee for scores bounded by ``B``:
    ``|mean(err) - alpha| <= (B + eta) / (eta T)`` (no delay; see docs/theory.md).
    """
    _, yhat, sigma, scores = _prep(y, yhat, sigma)
    warm = np.asarray(cal_scores if cal_scores is not None else [], dtype=float).ravel()
    if q_init is None:
        q_init = conformal_quantile(warm, alpha) if warm.size else 0.0
        if not np.isfinite(q_init):
            q_init = float(np.max(warm)) if warm.size else 0.0
    hist, n0 = _history(warm, scores)
    T = yhat.size
    qt = float(q_init)
    q = np.empty(T)
    err = np.zeros(T, dtype=bool)
    for t in range(T):
        q[t] = qt
        err[t] = scores[t] > qt
        s = t - delay
        if s >= 0:
            if scale_window > 0:
                end = n0 + s + 1
                eta = lr * float(np.max(hist[max(0, end - scale_window):end]))
            else:
                eta = lr
            qt = qt + eta * (float(err[s]) - alpha)
    return _assemble(yhat, sigma, q)
