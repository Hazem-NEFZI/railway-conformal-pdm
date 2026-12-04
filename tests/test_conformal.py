"""Empirical checks of the finite-sample guarantees of the conformal layer.

Each coverage test averages over many independent calibration/test draws and
checks the average against the theoretical bounds with a Monte-Carlo
tolerance of about 4 standard errors, so the tests are both meaningful and
stable.
"""

import numpy as np
import pandas as pd
import pytest

from railcp.conformal import (
    ConformalizedQuantileRegressor,
    ScoreCalibrator,
    SplitConformalRegressor,
    bin_by_edges,
    conformal_pvalues,
    conformal_quantile,
    weighted_conformal_quantile,
)
from railcp.conformal import online
from railcp.conformal.anomaly import aggregate_pvalues, recalibrated_conformal_pvalues, static_conformal_pvalues, FailureEvent


# --------------------------------------------------------------------------- quantiles
def test_conformal_quantile_rank():
    s = np.arange(1, 100)  # n = 99
    assert conformal_quantile(s, 0.1) == 90  # ceil(100 * 0.9) = 90
    assert conformal_quantile(s, 0.05) == 95
    assert conformal_quantile(np.arange(5), 0.1) == np.inf  # ceil(6 * 0.9) = 6 > 5


def test_weighted_matches_unweighted_with_unit_weights():
    rng = np.random.default_rng(0)
    for n in [5, 19, 100, 333]:
        s = rng.normal(size=n)
        for a in [0.05, 0.1, 0.2, 0.5]:
            assert weighted_conformal_quantile(s, np.ones(n), a) == conformal_quantile(s, a)


def test_pvalues_superuniform():
    rng = np.random.default_rng(1)
    rej = []
    for _ in range(4000):
        cal = rng.normal(size=50)
        test = rng.normal()
        rej.append(conformal_pvalues(cal, [test])[0] <= 0.1)
    assert np.mean(rej) <= 0.1 + 4 * np.sqrt(0.1 * 0.9 / 4000)


# --------------------------------------------------------------------------- split CP
def _hetero_data(rng, n):
    x = rng.uniform(0, 1, n)
    y = 3 * x + rng.normal(scale=0.2 + 2 * x, size=n)
    return x, y


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
@pytest.mark.parametrize("side", ["two-sided", "lower", "upper"])
def test_split_conformal_coverage(alpha, side):
    rng = np.random.default_rng(2)
    n_cal, reps, covs = 99, 3000, []
    for _ in range(reps):
        x, y = _hetero_data(rng, n_cal + 1)
        yhat = 3 * x  # a fixed (pre-trained) model
        cp = SplitConformalRegressor(side=side).calibrate(y[:-1], yhat[:-1])
        lo, hi = cp.predict_interval(yhat[-1:], alpha=alpha)
        covs.append(lo[0] <= y[-1] <= hi[0])
    se = np.sqrt(alpha * (1 - alpha) / reps)
    m = np.mean(covs)
    assert m >= 1 - alpha - 4 * se
    assert m <= 1 - alpha + 1 / (n_cal + 1) + 4 * se


def test_normalized_conformal_is_adaptive_and_valid():
    rng = np.random.default_rng(3)
    covs, widths_small, widths_large = [], [], []
    for _ in range(2000):
        x, y = _hetero_data(rng, 200)
        yhat, sigma = 3 * x, 0.2 + 2 * x
        cp = SplitConformalRegressor(score="normalized").calibrate(y[:-1], yhat[:-1], sigma[:-1])
        lo, hi = cp.predict_interval(yhat[-1:], sigma[-1:], alpha=0.1)
        covs.append(lo[0] <= y[-1] <= hi[0])
        lo2, hi2 = cp.predict_interval(np.array([0.0, 3.0]), np.array([0.2, 2.2]), alpha=0.1)
        widths_small.append(hi2[0] - lo2[0])
        widths_large.append(hi2[1] - lo2[1])
    assert abs(np.mean(covs) - 0.9) < 4 * np.sqrt(0.09 / 2000) + 1 / 200
    assert np.mean(widths_small) < np.mean(widths_large) / 5


def test_cqr_coverage():
    rng = np.random.default_rng(4)
    covs = []
    for _ in range(3000):
        x, y = _hetero_data(rng, 100)
        # deliberately mis-specified quantile model (too narrow)
        q_lo, q_hi = 3 * x - 0.5 * (0.2 + 2 * x), 3 * x + 0.5 * (0.2 + 2 * x)
        cqr = ConformalizedQuantileRegressor().calibrate(y[:-1], q_lo[:-1], q_hi[:-1])
        lo, hi = cqr.predict_interval(q_lo[-1:], q_hi[-1:], alpha=0.1)
        covs.append(lo[0] <= y[-1] <= hi[0])
    assert np.mean(covs) >= 0.9 - 4 * np.sqrt(0.09 / 3000)


# --------------------------------------------------------------------------- unit-level (hierarchical) calibration
def _fleet(rng, n_units):
    """Units with very different lifetimes; short-lived units are much noisier.

    Pooling all windows over-represents long-lived, low-noise units, so the
    classical pooled quantile under-covers a uniformly chosen test unit.
    """
    scores, units = [], []
    for u in range(n_units):
        short = rng.uniform() < 0.3
        m = rng.integers(5, 15) if short else rng.integers(150, 300)
        scale = 5.0 if short else 0.5
        scores.append(np.abs(rng.normal(scale=scale, size=m)))
        units.append(np.full(m, u))
    return scores, units


def test_unit_level_calibration_valid_where_pooling_fails():
    rng = np.random.default_rng(5)
    alpha, reps = 0.1, 1500
    cov_pooled, cov_unit = [], []
    for _ in range(reps):
        scores, units = _fleet(rng, 21)
        cal_s, cal_u = np.concatenate(scores[:-1]), np.concatenate(units[:-1])
        test = rng.choice(scores[-1])  # uniformly random window of a new unit
        q_pool = ScoreCalibrator(cal_s).quantile(alpha)
        q_unit = ScoreCalibrator(cal_s, units=cal_u).quantile(alpha)
        cov_pooled.append(test <= q_pool)
        cov_unit.append(test <= q_unit)
    se = np.sqrt(alpha * (1 - alpha) / reps)
    assert np.mean(cov_unit) >= 1 - alpha - 4 * se
    assert np.mean(cov_pooled) < 1 - alpha - 4 * se  # the naive method is invalid here


def test_mondrian_group_conditional_coverage():
    rng = np.random.default_rng(6)
    alpha, reps = 0.1, 2000
    hits = {0: [], 1: []}
    for _ in range(reps):
        g = rng.integers(0, 2, size=400)
        s = np.abs(rng.normal(scale=np.where(g == 0, 0.5, 3.0)))
        cal = ScoreCalibrator(s[:-2], groups=g[:-2])
        for j in (-2, -1):
            hits[int(g[j])].append(s[j] <= cal.quantile(alpha, int(g[j])))
    for k in (0, 1):
        se = np.sqrt(alpha * (1 - alpha) / len(hits[k]))
        assert np.mean(hits[k]) >= 1 - alpha - 4 * se


def test_bin_by_edges():
    assert list(bin_by_edges(np.array([0, 10, 25, 60, 200]), [20, 50, 100])) == [0, 0, 1, 2, 3]


# --------------------------------------------------------------------------- online methods
def _shifting_stream(rng, T):
    t = np.arange(T)
    scale = 1.0 + 3.0 * (t > T // 3) + 2.0 * np.sin(t / 150.0) ** 2
    y = rng.normal(scale=scale)
    return y, np.zeros(T)


@pytest.mark.parametrize("delay", [0, 5])
def test_aci_long_run_coverage_bound(delay):
    rng = np.random.default_rng(7)
    T, alpha, gamma = 6000, 0.1, 0.01
    y, yhat = _shifting_stream(rng, T)
    warm = np.abs(rng.normal(size=100))
    res = online.aci(y, yhat, alpha, gamma, delay=delay, cal_scores=warm, window=300)
    err = ~((y >= res.lower) & (y <= res.upper))
    m = T - delay
    bound = (max(alpha, 1 - alpha) + (delay + 1) * gamma) / (gamma * m)
    assert abs(err[:m].mean() - alpha) <= bound + 1e-12
    # static split CP under-covers badly on the same stream
    st = online.static_split(y, yhat, alpha, warm)
    assert np.mean((y >= st.lower) & (y <= st.upper)) < 0.75


def test_quantile_tracker_long_run_coverage():
    rng = np.random.default_rng(8)
    T, alpha, lr = 6000, 0.1, 0.05
    y, yhat = _shifting_stream(rng, T)
    res = online.quantile_tracker(y, yhat, alpha, lr=lr, cal_scores=np.abs(rng.normal(size=100)))
    err = ~((y >= res.lower) & (y <= res.upper))
    B = np.abs(y).max()
    assert abs(err.mean() - alpha) <= (B + lr) / (lr * T)


def test_online_methods_never_use_unrevealed_labels():
    rng = np.random.default_rng(9)
    T, d = 300, 4
    y, yhat = rng.normal(size=T), np.zeros(T)
    warm = np.abs(rng.normal(size=50))
    t_cut = 200
    y2 = y.copy()
    y2[t_cut:] = 1e6  # change the future
    for fn, kw in [(online.rolling_split, dict(window=50)), (online.nexcp, dict(rho=0.99)),
                   (online.aci, dict(gamma=0.01)), (online.quantile_tracker, dict(lr=0.05))]:
        a = fn(y, yhat, 0.1, delay=d, cal_scores=warm, **kw)
        b = fn(y2, yhat, 0.1, delay=d, cal_scores=warm, **kw)
        # intervals issued up to t_cut + d (inclusive) only depend on labels < t_cut
        np.testing.assert_allclose(a.q[: t_cut + d + 1], b.q[: t_cut + d + 1])


def test_nexcp_rho1_equals_growing_split():
    rng = np.random.default_rng(10)
    y, yhat = rng.normal(size=120), np.zeros(120)
    warm = np.abs(rng.normal(size=30))
    a = online.nexcp(y, yhat, 0.1, rho=1.0, cal_scores=warm)
    b = online.rolling_split(y, yhat, 0.1, window=10**9, cal_scores=warm)
    np.testing.assert_allclose(a.q, b.q)


# --------------------------------------------------------------------------- anomaly detection
def test_vovk_wang_aggregation_controls_false_alarms_under_dependence():
    rng = np.random.default_rng(11)
    alpha, reps, K = 0.05, 3000, 6
    rej = []
    for _ in range(reps):
        cal = rng.normal(size=300)
        # strongly dependent consecutive test windows (AR(1) with rho=0.95)
        z = np.empty(K)
        z[0] = rng.normal()
        for k in range(1, K):
            z[k] = 0.95 * z[k - 1] + np.sqrt(1 - 0.95 ** 2) * rng.normal()
        p = conformal_pvalues(cal, z)
        rej.append(aggregate_pvalues(p, K, "mean2")[-1] <= alpha)
    assert np.mean(rej) <= alpha + 4 * np.sqrt(alpha * (1 - alpha) / reps)


def test_recalibration_is_causal_and_excludes_known_failures():
    rng = np.random.default_rng(12)
    t = pd.date_range("2020-01-01", periods=24 * 60, freq="h")
    s = rng.normal(size=t.size)
    cal_t = pd.date_range("2019-12-01", periods=24 * 30, freq="h")
    cal_s = rng.normal(size=cal_t.size)
    ev = [FailureEvent(pd.Timestamp("2020-01-20"), pd.Timestamp("2020-01-21"))]
    s_fail = s.copy()
    s_fail[(t >= ev[0].start) & (t <= ev[0].end)] += 50
    kw = dict(events=ev, delay=pd.Timedelta(days=3), window=pd.Timedelta(days=14), min_cal=50)
    p1, _ = recalibrated_conformal_pvalues(t, s_fail, cal_t, cal_s, **kw)
    s_future = s_fail.copy()
    s_future[t >= pd.Timestamp("2020-02-10")] = 1e9
    p2, _ = recalibrated_conformal_pvalues(t, s_future, cal_t, cal_s, **kw)
    m = t < pd.Timestamp("2020-02-10")
    np.testing.assert_allclose(p1[m], p2[m])
    # Reported failure windows must never enter a calibration set: p-values of
    # every window outside the failure must be *identical* to those obtained on
    # a stream where the failure never happened.
    p_clean, _ = recalibrated_conformal_pvalues(t, s, cal_t, cal_s, **kw)
    outside = ~((t >= ev[0].start) & (t <= ev[0].end))
    np.testing.assert_allclose(p1[outside], p_clean[outside])
    # ...whereas ignoring the maintenance report lets the failure leak in
    kw_noev = dict(kw, events=[])
    p_leak, _ = recalibrated_conformal_pvalues(t, s_fail, cal_t, cal_s, **kw_noev)
    p_clean_noev, _ = recalibrated_conformal_pvalues(t, s, cal_t, cal_s, **kw_noev)
    assert not np.allclose(p_leak[outside], p_clean_noev[outside])


def test_alarm_censoring_is_causal_and_prevents_contamination():
    rng = np.random.default_rng(13)
    t = pd.date_range("2020-01-01", periods=24 * 6 * 90, freq="10min")
    s = rng.normal(size=t.size)
    cal_t = pd.date_range("2019-12-01", periods=24 * 6 * 30, freq="10min")
    cal_s = rng.normal(size=cal_t.size)
    # an *unreported* anomalous day, then a reported failure 10 days later
    unrep = (t >= "2020-02-01") & (t < "2020-02-02")
    fail = (t >= "2020-02-11") & (t < "2020-02-12")
    s[unrep] += 30
    s[fail] += 30
    ev = [FailureEvent(pd.Timestamp("2020-02-11"), pd.Timestamp("2020-02-12"))]
    kw = dict(events=ev, delay=pd.Timedelta(days=7), window=pd.Timedelta(days=28), min_cal=500)
    p_plain, _ = recalibrated_conformal_pvalues(t, s, cal_t, cal_s, **kw)
    p_cens, _ = recalibrated_conformal_pvalues(t, s, cal_t, cal_s, censor_alpha=0.001, **kw)
    # without censoring the unreported day contaminates the calibration set and
    # the failure p-values can no longer be small; with censoring they are minimal
    assert np.mean(p_plain[fail] <= 0.001) < 0.1     # failure essentially invisible at alpha = 0.001
    assert np.mean(p_cens[fail] <= 0.001) > 0.9      # failure clearly detected
    # causality: modifying the future does not change past p-values
    s2 = s.copy()
    s2[t >= "2020-03-01"] = -1e6
    p2, _ = recalibrated_conformal_pvalues(t, s2, cal_t, cal_s, censor_alpha=0.001, **kw)
    m = t < pd.Timestamp("2020-03-01")
    np.testing.assert_allclose(p_cens[m], p2[m])


def test_censoring_bound_remark8():
    """Remark 8: removing r calibration points lowers any p-value by at most r / (n + 1)."""
    rng = np.random.default_rng(17)
    for _ in range(200):
        n = int(rng.integers(20, 400))
        r = int(rng.integers(1, n // 4))
        cal = rng.standard_t(3, size=n)
        test = rng.standard_t(3, size=200)
        p = static_conformal_pvalues(cal, test)
        # worst case for the bound: censor the r largest scores; also try a random subset
        for keep in (np.sort(cal)[: n - r], np.delete(cal, rng.choice(n, r, replace=False))):
            p_cens = static_conformal_pvalues(keep, test)
            assert np.all(p_cens >= p - r / (n + 1) - 1e-12)
