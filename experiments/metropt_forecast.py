"""Online conformal forecasting under distribution shift (real metro APU data).

Task: forecast the compressor oil temperature 30 minutes ahead (3 steps of 10
minutes) from the recent history of the APU signals.  Oil temperature drifts
with the seasons (about 56 C in February, about 68 C in July on MetroPT-3)
and jumps during failures, which breaks exchangeability.

Protocol (MetroPT-3):  LightGBM trained on Feb 1-22, early stopping on
Feb 23-29, warm-start calibration Mar 1-7, online evaluation Mar 8 -> Sep 1.
Labels arrive 3 steps after the forecast is issued; every online method only
uses revealed residuals (delay = 3 rows; with gaps in the data the true delay
in time is never larger than 3 rows, so this is safe).

Methods (target miscoverage alpha = 0.1):
  static split CP | rolling split CP (1 week) | NexCP (rho = 0.999)
  ACI (gamma = 0.005, 1-week window) | quantile tracker (scale-adaptive)

Usage:  python experiments/metropt_forecast.py [--dataset metropt3|metropt2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railcp import metrics as M
from railcp.conformal import online
from railcp.data.metropt import (METROPT2_FAILURES, METROPT3_FAILURES, event_mask, load_metropt2, load_metropt3,
                                 window_features)

H = 3            # horizon in 10-min steps
LAGS = 6
ALPHA = 0.1
WEEK = 7 * 144
SIGNALS = ["Oil_temperature_mean", "Motor_current_mean", "duty", "TP3_mean", "TP2_mean", "load_starts", "H1_mean"]
CONFIG = {
    "metropt3": dict(train=("2020-02-01", "2020-02-23"), valid=("2020-02-23", "2020-03-01"),
                     warm=("2020-03-01", "2020-03-08"), test=("2020-03-08", "2020-09-02"), events=METROPT3_FAILURES),
    "metropt2": dict(train=("2022-04-28", "2022-05-12"), valid=("2022-05-12", "2022-05-16"),
                     warm=("2022-05-16", "2022-05-20"), test=("2022-05-20", "2022-07-29"), events=METROPT2_FAILURES),
}


def build_supervised(feats: pd.DataFrame) -> pd.DataFrame:
    """Lagged design matrix on a regular 10-min grid; rows need complete lags and target.

    The model is *invariant to the oil-temperature level*: it predicts the
    change ``T(t + 30 min) - T(t)`` from oil-temperature differences and the
    (stationary) operating signals.  Tree ensembles cannot extrapolate beyond
    the training range, so a level-based model trained in winter fails in
    summer; the difference formulation removes the seasonal level by design.
    """
    grid = feats[SIGNALS].resample("10min").mean()
    oil = grid["Oil_temperature_mean"]
    X = {}
    for c in SIGNALS:
        if c == "Oil_temperature_mean":
            continue
        for l in range(LAGS):
            X[f"{c}_lag{l}"] = grid[c].shift(l)
    for l in range(1, LAGS + 1):
        X[f"oil_diff{l}"] = oil - oil.shift(l)
    X = pd.DataFrame(X, index=grid.index)
    tod = grid.index.hour * 60 + grid.index.minute
    X["tod_sin"], X["tod_cos"] = np.sin(2 * np.pi * tod / 1440), np.cos(2 * np.pi * tod / 1440)
    X["dow"] = np.asarray(grid.index.dayofweek)
    X["oil_now"] = oil                      # used to rebuild the level forecast, not as a feature
    X["target"] = oil.shift(-H)
    X["target_time"] = grid.index + pd.Timedelta(minutes=10 * H)
    return X.dropna()


def run(dataset: str) -> dict:
    cfg = CONFIG[dataset]
    raw = load_metropt3(ROOT / "data/raw/metropt3") if dataset == "metropt3" else load_metropt2(ROOT / "data/raw/metropt2")
    data = build_supervised(window_features(raw, "10min"))
    sl = lambda a, b: data.loc[(data.index >= a) & (data.index < b)]
    tr, va, warm, te = (sl(*cfg[k]) for k in ("train", "valid", "warm", "test"))
    feat_cols = [c for c in data.columns if c not in ("target", "target_time", "oil_now")]
    model = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
    model.fit(tr[feat_cols], tr["target"] - tr["oil_now"], eval_set=[(va[feat_cols], va["target"] - va["oil_now"])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    persistence = te["oil_now"].to_numpy()
    yhat_warm = warm["oil_now"].to_numpy() + model.predict(warm[feat_cols])
    yhat = persistence + model.predict(te[feat_cols])
    y = te["target"].to_numpy()
    warm_scores = np.abs(warm["target"].to_numpy() - yhat_warm)
    print(f"[{dataset}] rows train {len(tr)} valid {len(va)} warm {len(warm)} test {len(te)}; "
          f"best_iter {model.best_iteration_}; test RMSE {M.rmse(y, yhat):.3f} (persistence {M.rmse(y, persistence):.3f})", flush=True)

    methods = {
        "Static split CP": online.static_split(y, yhat, ALPHA, warm_scores),
        "Rolling split CP (1 week)": online.rolling_split(y, yhat, ALPHA, window=WEEK, delay=H, cal_scores=warm_scores),
        "NexCP (rho=0.999)": online.nexcp(y, yhat, ALPHA, rho=0.999, delay=H, cal_scores=warm_scores),
        "ACI (gamma=0.005)": online.aci(y, yhat, ALPHA, gamma=0.005, delay=H, cal_scores=warm_scores, window=WEEK),
        "Quantile tracker (lr=0.01)": online.quantile_tracker(y, yhat, ALPHA, lr=0.01, delay=H, cal_scores=warm_scores,
                                                             scale_window=WEEK),
    }
    in_fail = event_mask(te.index, cfg["events"])
    weeks = te.index.to_period("W")
    out = {"dataset": dataset, "alpha": ALPHA, "horizon_minutes": 10 * H,
           "point_forecast": {"rmse": M.rmse(y, yhat), "mae": M.mae(y, yhat), "rmse_persistence": M.rmse(y, persistence),
                              "best_iteration": int(model.best_iteration_)},
           "n_test": int(len(te)), "methods": {}}
    series = {"time": te.index.astype(str).tolist(), "y": y.tolist(), "yhat": yhat.tolist()}
    for name, r in methods.items():
        cov = (y >= r.lower) & (y <= r.upper)
        wk = pd.Series(cov).groupby(np.asarray(weeks)).mean()
        wk = wk[pd.Series(cov).groupby(np.asarray(weeks)).size() >= 144]   # weeks with >= 1 day of data
        d = M.summarize_intervals(y, r.lower, r.upper, ALPHA)
        d.update({
            "weekly_coverage_min": float(wk.min()), "weekly_coverage_max": float(wk.max()),
            "frac_weeks_below_0.8": float((wk < 0.8).mean()),
            "coverage_normal": float(cov[~in_fail].mean()), "coverage_failures": float(cov[in_fail].mean()) if in_fail.any() else None,
            "long_run_error": float(1 - cov.mean()),
        })
        out["methods"][name] = d
        key = name.split(" (")[0].replace(" ", "_").lower()
        series[f"{key}_lo"] = r.lower.tolist()   # +-inf kept: unbounded intervals
        series[f"{key}_hi"] = r.upper.tolist()
        print(f"   {name:30s} cov {d['coverage']:.3f}  weekly [{d['weekly_coverage_min']:.2f}, {d['weekly_coverage_max']:.2f}]"
              f"  width {d['mean_width']:.2f}  IS {d['interval_score']:.2f}  cov@failures {d['coverage_failures']}", flush=True)
    od = ROOT / "results" / dataset
    od.mkdir(parents=True, exist_ok=True)
    (od / "forecast_evaluation.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame(series).to_parquet(od / "forecast_stream.parquet", index=False)
    pd.DataFrame({"warm_scores": warm_scores}).to_parquet(od / "forecast_warm_scores.parquet", index=False)
    model.booster_.save_model(str(ROOT / "models" / f"{dataset}_oil_forecaster.txt"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="metropt3", choices=list(CONFIG))
    run(ap.parse_args().dataset)


if __name__ == "__main__":
    main()
