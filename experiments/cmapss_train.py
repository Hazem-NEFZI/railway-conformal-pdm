"""Train the C-MAPSS RUL models and export their predictions.

For every subset (FD001-FD004):

1. split the NASA *training* engines at the unit level into
   model-train (60 %) / early-stopping validation (10 %) / calibration (30 %);
2. fit the preprocessing (per-condition z-scoring) on model-train units only;
3. train a deep ensemble of 5 heteroscedastic CNNs and one multi-quantile CNN;
   each member's mean is trained with MSE (early stopping on validation RMSE),
   then its variance head is fitted to convergence on the frozen features
   (Gaussian NLL, early stopping on validation NLL; ``fit_variance_head``);
4. export predictions for the calibration units (all windows), the official
   NASA test set (all windows of the truncated test trajectories, whose RUL is
   known from ``RUL_FDxxx.txt``) and the official last-window test points.

Hyper-parameters (window 50, EWM span 5, 32 channels, dropout 0.3,
weight decay 1e-3) were selected on the FD001 *validation* units only; the
calibration units and the official test set were never used for tuning.

Usage:  python experiments/cmapss_train.py [--subsets FD001 FD002 ...] [--refit-variance]

``--refit-variance`` reloads already trained bundles and only re-runs the
variance-head stage and the exports.  ``fit_variance_head`` re-initialises the head
and freezes the trunk, so this gives the same models as a full run (up to
floating-point round-off, which depends on the number of CPU threads).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railcp.data.cmapss import (N_CONDITIONS, RUL_CAP, SMOOTH_SPAN, SUBSETS, WINDOW, CMAPSSPreprocessor,
                                feature_columns, read_raw, split_units)
from railcp.models.registry import QUANTILES, RULBundle, load_bundle, save_bundle
from railcp.models.rul_nets import RULNet, TrainConfig, fit_variance_head, train_rul_net
from railcp import metrics as M

NET = dict(channels=32, dropout=0.3, hidden=64, dilations=[1, 2, 4])
N_MEMBERS = 5
SPLIT_SEED = 0


def refit_variance(bundle: RULBundle, w_tr, w_va, logs: dict) -> None:
    for k, m in enumerate(bundle.members):
        info = fit_variance_head(m, w_tr.X, w_tr.y, w_va.X, w_va.y, seed=300 + k)
        logs.setdefault(f"member_{k}", {})["variance_head"] = info
        print(f"[{bundle.subset}] member {k} variance head: val NLL {info['val_nll_init']:.3f} -> {info['val_nll']:.3f}, "
              f"val Gaussian-90% coverage {info['val_coverage_gauss90']:.3f}, mean sigma {info['val_mean_sigma_cycles']:.1f}", flush=True)


def run(subset: str, out_models: Path, out_preds: Path, refit_only: bool = False) -> dict:
    t0 = time.time()
    train, test, _ = read_raw(ROOT / "data/raw/cmapss", subset)
    u_tr, u_va, u_cal = split_units(train["unit"].to_numpy(), seed=SPLIT_SEED)
    if refit_only:
        bundle = load_bundle(out_models / subset)
        assert bundle.config["units"]["cal"] == u_cal.tolist(), "unit split changed"
        w_tr = bundle.windows(train[train["unit"].isin(u_tr)])
        w_va = bundle.windows(train[train["unit"].isin(u_va)])
        prev = json.loads((ROOT / "results/cmapss/train_summary.json").read_text()).get(subset, {})
        logs = prev.get("train_logs", {})
        refit_variance(bundle, w_tr, w_va, logs)
        save_bundle(out_models / subset, bundle)
        out = export(bundle, train, test, u_tr, u_va, u_cal, out_preds, logs, t0)
        out["refit_seconds"], out["seconds"] = out["seconds"], prev.get("seconds")
        return out
    pp = CMAPSSPreprocessor(N_CONDITIONS[subset]).fit(train[train["unit"].isin(u_tr)])
    feats = feature_columns(N_CONDITIONS[subset])
    cfg = dict(subset=subset, features=feats, window=WINDOW, smooth_span=SMOOTH_SPAN, rul_cap=RUL_CAP,
               net=NET, n_members=N_MEMBERS, quantiles=QUANTILES, split_seed=SPLIT_SEED,
               units={"train": u_tr.tolist(), "val": u_va.tolist(), "cal": u_cal.tolist()})
    bundle = RULBundle(subset, cfg, pp, [], None)
    w_tr = bundle.windows(train[train["unit"].isin(u_tr)])
    w_va = bundle.windows(train[train["unit"].isin(u_va)])
    logs = {}
    for k in range(N_MEMBERS):
        m = RULNet(len(feats), head="gauss", **NET)
        m, info = train_rul_net(m, w_tr.X, w_tr.y, w_va.X, w_va.y, TrainConfig(seed=100 + k, epochs=60, patience=15, weight_decay=1e-3))
        bundle.members.append(m)
        logs[f"member_{k}"] = {kk: v for kk, v in info.items() if kk != "history"}
        print(f"[{subset}] member {k}: val RMSE {info['best_val']:.2f} ({info['epochs_run']} ep, {info['seconds']:.0f}s)", flush=True)
    q = RULNet(len(feats), head="quantile", quantiles=QUANTILES, **NET)
    q, info = train_rul_net(q, w_tr.X, w_tr.y, w_va.X, w_va.y, TrainConfig(seed=200, epochs=60, patience=15, weight_decay=1e-3))
    bundle.qnet = q
    logs["qnet"] = {kk: v for kk, v in info.items() if kk != "history"}
    print(f"[{subset}] quantile net: val pinball {info['best_val']:.3f} ({info['epochs_run']} ep)", flush=True)
    refit_variance(bundle, w_tr, w_va, logs)
    save_bundle(out_models / subset, bundle)
    return export(bundle, train, test, u_tr, u_va, u_cal, out_preds, logs, t0)


def last_windows(test_all: pd.DataFrame) -> pd.DataFrame:
    """Last window of each test engine (the official NASA evaluation point), one row per unit."""
    return test_all.sort_values(["unit", "cycle"]).groupby("unit").tail(1).reset_index(drop=True)


def last_point_metrics(df: pd.DataFrame) -> dict:
    y_c, y_t = np.minimum(df.rul_true, RUL_CAP), df.rul_true
    return {
        "ensemble": {"rmse_capped": M.rmse(y_c, df.ens_mu), "rmse": M.rmse(y_t, df.ens_mu),
                     "mae": M.mae(y_t, df.ens_mu), "phm08_score": M.phm08_score(y_t, df.ens_mu)},
        "single_member": {"rmse_capped": M.rmse(y_c, df.mu_0), "rmse": M.rmse(y_t, df.mu_0),
                          "phm08_score": M.phm08_score(y_t, df.mu_0)},
        "mc_dropout": {"rmse_capped": M.rmse(y_c, df.mc_mu), "rmse": M.rmse(y_t, df.mc_mu),
                       "phm08_score": M.phm08_score(y_t, df.mc_mu)},
        "quantile_median": {"rmse_capped": M.rmse(y_c, df["q_0.5"]), "rmse": M.rmse(y_t, df["q_0.5"])},
    }


def export(bundle: RULBundle, train, test, u_tr, u_va, u_cal, out_preds: Path, logs: dict, t0: float) -> dict:
    subset = bundle.subset

    # ---- export predictions
    # test_last is taken from test_all rather than predicted again: MC dropout is random, and a second pass
    # would give the same window two different MC dropout predictions in the two files.
    sets = {
        "cal": bundle.windows(train[train["unit"].isin(u_cal)]),
        "test_all": bundle.windows(test),
    }
    out_preds.mkdir(parents=True, exist_ok=True)
    summary = {"subset": subset, "n_units": {"train": len(u_tr), "val": len(u_va), "cal": len(u_cal),
                                              "test": int(test["unit"].nunique())}, "train_logs": logs}
    for name, w in sets.items():
        df = bundle.predict(w.X)
        df.insert(0, "unit", w.unit)
        df.insert(1, "cycle", w.cycle)
        df.insert(2, "y", w.y)
        df.insert(3, "rul_true", w.rul_true)
        df.to_parquet(out_preds / f"{subset}_{name}.parquet", index=False)
    last = last_windows(pd.read_parquet(out_preds / f"{subset}_test_all.parquet"))
    last.to_parquet(out_preds / f"{subset}_test_last.parquet", index=False)
    summary["test_last_point_metrics"] = last_point_metrics(last)
    summary["seconds"] = time.time() - t0
    print(f"[{subset}] test last-window metrics: {json.dumps(summary['test_last_point_metrics']['ensemble'])}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    ap.add_argument("--refit-variance", action="store_true", help="only refit variance heads of saved bundles and re-export")
    args = ap.parse_args()
    torch.set_num_threads(4)
    out = {}
    for s in args.subsets:
        out[s] = run(s, ROOT / "models/cmapss", ROOT / "results/cmapss/predictions", refit_only=args.refit_variance)
        p = ROOT / "results/cmapss/train_summary.json"
        prev = json.loads(p.read_text()) if p.exists() else {}
        prev.update({s: out[s]})
        p.write_text(json.dumps(prev, indent=2, default=float))


if __name__ == "__main__":
    main()
