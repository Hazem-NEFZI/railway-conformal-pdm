"""Conformal anomaly detection with false-alarm control.

Any anomaly score (reconstruction error, isolation depth, Mahalanobis
distance, ...) is turned into a conformal p-value against a calibration set of
*normal* operation.  Under exchangeability with the calibration data the
p-value is super-uniform, so raising an alarm when ``p <= alpha`` has a false
alarm probability of at most ``alpha`` *per decision*, whatever the detector.

Two PdM-specific extensions are provided:

1. **Robust temporal aggregation.**  Consecutive windows are strongly
   dependent, so Fisher-type combinations are invalid.  Following Vovk & Wang
   (2020, "Combining p-values via averaging", Biometrika), ``2 * mean(p_1..p_K)``
   is a valid p-value under *arbitrary* dependence; we use it to smooth alarms
   over the last ``K`` windows without losing the guarantee.

2. **Delayed-feedback recalibration.**  Railway assets drift (seasons, wear,
   maintenance).  At decision time ``t`` the calibration set is made of scores
   from ``[t - delay - window, t - delay]`` that maintenance records confirm
   as normal (windows overlapping a failure report are removed, but only once
   the report could be known, i.e. after the failure ended + ``report_lag``).
   This mimics the information actually available to a maintenance team.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .quantiles import conformal_pvalues


def aggregate_pvalues(p: np.ndarray, k: int, method: str = "mean2") -> np.ndarray:
    """Combine the last ``k`` p-values at each step (valid under any dependence).

    ``mean2``  : ``min(1, 2 * mean)``           (Vovk & Wang, 2020)
    ``bonf``   : ``min(1, k * min)``             (Bonferroni)
    ``none``   : identity
    Uses only past and present windows (causal).  The first ``k - 1`` steps use
    the available shorter history (still valid).
    """
    p = np.asarray(p, dtype=float)
    if method == "none" or k <= 1:
        return p.copy()
    s = pd.Series(p)
    if method == "mean2":
        return np.minimum(1.0, 2.0 * s.rolling(k, min_periods=1).mean().to_numpy())
    if method == "bonf":
        n = s.rolling(k, min_periods=1).count().to_numpy()
        return np.minimum(1.0, n * s.rolling(k, min_periods=1).min().to_numpy())
    raise ValueError(f"unknown aggregation {method!r}")


@dataclass
class FailureEvent:
    start: pd.Timestamp
    end: pd.Timestamp
    label: str = "failure"


def _overlaps(times: pd.DatetimeIndex, events: Sequence[FailureEvent], margin: pd.Timedelta,
              known_at: Optional[pd.Timestamp] = None, report_lag: pd.Timedelta = pd.Timedelta(0)) -> np.ndarray:
    """Mask of windows within ``margin`` of an event (only events known at ``known_at``)."""
    mask = np.zeros(len(times), dtype=bool)
    for ev in events:
        if known_at is not None and ev.end + report_lag > known_at:
            continue
        mask |= (times >= ev.start - margin) & (times <= ev.end + margin)
    return mask


def static_conformal_pvalues(cal_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """p-values against a fixed calibration set."""
    return conformal_pvalues(cal_scores, scores)


def recalibrated_conformal_pvalues(
    times: pd.DatetimeIndex,
    scores: np.ndarray,
    cal_times: pd.DatetimeIndex,
    cal_scores: np.ndarray,
    events: Sequence[FailureEvent] = (),
    delay: pd.Timedelta = pd.Timedelta(days=7),
    window: pd.Timedelta = pd.Timedelta(days=28),
    report_lag: pd.Timedelta = pd.Timedelta(days=1),
    exclusion_margin: pd.Timedelta = pd.Timedelta(days=2),
    min_cal: int = 200,
    refresh: pd.Timedelta = pd.Timedelta(hours=6),
    censor_alpha: Optional[float] = None,
    censor_k: int = 6,
    censor_margin: pd.Timedelta = pd.Timedelta(hours=12),
) -> Tuple[np.ndarray, np.ndarray]:
    """Delayed-feedback recalibrated conformal p-values.

    The calibration pool is the union of the initial calibration scores and all
    stream scores.  At each refresh time ``t`` the calibration set is the pool
    restricted to ``[t - delay - window, t - delay]`` minus windows within
    ``exclusion_margin`` of failures reported by ``t``.  If fewer than
    ``min_cal`` scores qualify, the initial calibration set is used.

    **Alarm censoring** (``censor_alpha`` not None).  Maintenance logs are
    incomplete: abnormal episodes that were never reported would otherwise be
    absorbed into later calibration sets and mask subsequent failures.  When
    the Vovk-Wang aggregated p-value of the last ``censor_k`` windows falls
    below ``censor_alpha`` (the experiments use the alarm level itself), every
    stream window within ``censor_margin`` of that alarm is barred from all
    future calibration sets.  Decisions are causal (they only use p-values
    already computed) and, under the null, censor a fraction of normal windows
    of order ``censor_alpha``, so the false-alarm inflation is of that order
    (docs/theory.md, Remark 8).

    Returns ``(pvalues, n_cal_used)``.
    """
    times = pd.DatetimeIndex(times)
    cal_times = pd.DatetimeIndex(cal_times)
    pool_t = cal_times.append(times)
    pool_s = np.concatenate([np.asarray(cal_scores, float), np.asarray(scores, float)])
    order = np.argsort(pool_t.values, kind="mergesort")
    pool_t, pool_s = pool_t[order], pool_s[order]
    p = np.empty(len(times))
    n_used = np.empty(len(times), dtype=int)

    if len(times) == 0:
        return p, n_used
    t0 = times[0]
    t_end = times[-1]
    edges = pd.date_range(t0, t_end + refresh, freq=refresh)
    censored = np.zeros(len(pool_t), dtype=bool)
    pool_t_ns = pool_t.values
    for a, b in zip(edges[:-1], edges[1:]):
        idx = np.where((times >= a) & (times < b))[0]
        if idx.size == 0:
            continue
        hi = a - delay
        lo = hi - window
        sel = (pool_t >= lo) & (pool_t < hi) & ~censored
        sel &= ~_overlaps(pool_t, events, exclusion_margin, known_at=a, report_lag=report_lag)
        cs = pool_s[sel]
        if cs.size < min_cal:
            cs = np.asarray(cal_scores, float)
        p[idx] = conformal_pvalues(cs, scores[idx])
        n_used[idx] = cs.size
        if censor_alpha is not None:
            start = max(0, idx[0] - censor_k + 1)
            agg = aggregate_pvalues(p[start: idx[-1] + 1], censor_k, "mean2")[idx[0] - start:]
            for i in idx[agg <= censor_alpha]:
                tc = times[i].to_datetime64()
                lo_c = np.searchsorted(pool_t_ns, tc - censor_margin.to_timedelta64(), side="left")
                hi_c = np.searchsorted(pool_t_ns, tc + censor_margin.to_timedelta64(), side="right")
                censored[lo_c:hi_c] = True
    return p, n_used


def alarm_events(times: pd.DatetimeIndex, alarms: np.ndarray, merge_gap: pd.Timedelta) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Merge alarm windows closer than ``merge_gap`` into alarm episodes."""
    times = pd.DatetimeIndex(times)
    idx = np.where(alarms)[0]
    episodes: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for i in idx:
        t = times[i]
        if episodes and t - episodes[-1][1] <= merge_gap:
            episodes[-1] = (episodes[-1][0], t)
        else:
            episodes.append((t, t))
    return episodes


def evaluate_alarms(
    times: pd.DatetimeIndex,
    alarms: np.ndarray,
    events: Sequence[FailureEvent],
    horizon: pd.Timedelta = pd.Timedelta(hours=48),
    normal_margin: pd.Timedelta = pd.Timedelta(days=3),
    merge_gap: pd.Timedelta = pd.Timedelta(hours=2),
) -> dict:
    """Event-level evaluation of an alarm sequence.

    * An event is *detected* if an alarm is raised in ``[start - horizon, end]``;
      the lead time is ``start - first alarm`` (positive = before the reported start).
    * Window-level false alarm rate (FAR) is computed on windows farther than
      ``normal_margin`` from every event, i.e. presumed normal operation.
    * False alarm *episodes* are merged alarm runs that do not intersect
      ``[start - horizon, end]`` of any event; reported per 30 days of normal data.
    """
    times = pd.DatetimeIndex(times)
    alarms = np.asarray(alarms, dtype=bool)
    out_events = []
    prev_end = None
    for ev in sorted(events, key=lambda e: e.start):
        # an alarm can only be credited to one event: the look-back window of an
        # event starts after the previous event ended
        if prev_end is not None and prev_end >= ev.start - horizon:
            m = (times > prev_end) & (times <= ev.end)
        else:
            m = (times >= ev.start - horizon) & (times <= ev.end)
        prev_end = ev.end
        hit = np.where(m & alarms)[0]
        out_events.append({
            "label": ev.label,
            "start": str(ev.start),
            "end": str(ev.end),
            "detected": bool(hit.size),
            "first_alarm": str(times[hit[0]]) if hit.size else None,
            "lead_time_hours": float((ev.start - times[hit[0]]) / pd.Timedelta(hours=1)) if hit.size else None,
            "alarm_fraction_during_event": float(alarms[(times >= ev.start) & (times <= ev.end)].mean())
            if ((times >= ev.start) & (times <= ev.end)).any() else None,
        })
    normal = ~_overlaps(times, events, normal_margin)
    far = float(alarms[normal].mean()) if normal.any() else float("nan")
    episodes = alarm_events(times[alarms], np.ones(int(alarms.sum()), bool), merge_gap)
    false_eps = 0
    for a, b in episodes:
        if not any((b >= ev.start - horizon) and (a <= ev.end) for ev in events):
            false_eps += 1
    if len(times) > 1:
        step = pd.Series(times).diff().median()
        normal_days = float(normal.sum() * step / pd.Timedelta(days=1))
    else:
        normal_days = float("nan")
    return {
        "events": out_events,
        "n_detected": int(sum(e["detected"] for e in out_events)),
        "n_events": len(out_events),
        "window_far": far,
        "false_alarm_episodes": false_eps,
        "false_episodes_per_30d": false_eps / normal_days * 30.0 if normal_days and normal_days > 0 else float("nan"),
        "normal_days": normal_days,
    }
