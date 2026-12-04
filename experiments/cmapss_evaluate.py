"""Evaluate uncertainty quantification methods for RUL on C-MAPSS.

Reads the predictions exported by ``cmapss_train.py`` and compares

* non-conformal baselines: MC dropout, deep ensemble (Gaussian intervals),
  raw quantile regression;
* conformal methods: split CP (pooled windows), unit-level split CP,
  normalized unit-level CP, CQR, and Mondrian unit-level CP by predicted-RUL bin;

for two-sided intervals on the (capped) RUL target and for one-sided *lower
confidence bounds* on the true (uncapped) RUL -- the quantity that matters for
maintenance planning.

Evaluation protocols
--------------------
E1  official NASA test set, last window of each engine (1 point per engine);
E2  official NASA test set, every window of the truncated test trajectories;
E3  200 random re-splits of the calibration engines into calibration / test
    halves (all windows), with coverage averaged per engine -- this is the
    setting covered by Theorem 3 of docs/theory.md.

Usage:  python experiments/cmapss_evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railcp import metrics as M
from railcp.data.cmapss import SUBSETS
from railcp.rul_uq import lower_bound_methods, two_sided_methods

ALPHAS = [0.05, 0.1, 0.2]
RUL_BINS = [0, 25, 50, 75, 100, 125, np.inf]
RUL_BIN_LABELS = ["0-25", "25-50", "50-75", "75-100", "100-125", ">=125"]
N_RESPLITS = 200

PRED = ROOT / "results/cmapss/predictions"
OUT = ROOT / "results/cmapss"


# --------------------------------------------------------------------------- metrics helpers
def unit_avg_coverage(units, covered) -> float:
    """Coverage of a uniformly random window of a uniformly random engine."""
    return float(pd.Series(np.asarray(covered, float)).groupby(np.asarray(units)).mean().mean())


def lower_metrics(y_true, lb, y_hat) -> dict:
    ok = y_true >= lb
    k, n = int(ok.sum()), ok.size
    lb_f = np.where(np.isfinite(lb), lb, np.nan)
    return {"n": n, "coverage": k / n, "coverage_ci95": M.binomial_ci(k, n),
            "mean_lower_bound": float(np.nanmean(np.maximum(lb_f, 0))),
            "mean_margin": float(np.nanmean(y_hat - lb_f)),      # how far below the point estimate
            "mean_conservatism": float(np.nanmean(y_true - np.maximum(lb_f, 0))),  # unused life given up
            "frac_infinite": float(np.mean(~np.isfinite(lb)))}


def evaluate_subset(subset: str, rng: np.random.Generator) -> dict:
    cal = pd.read_parquet(PRED / f"{subset}_cal.parquet")
    t_all = pd.read_parquet(PRED / f"{subset}_test_all.parquet")
    t_last = pd.read_parquet(PRED / f"{subset}_test_last.parquet")
    res = {"two_sided": {}, "lower": {}, "conditional": {}, "resplit": {}}
    for alpha in ALPHAS:
        a = str(alpha)
        res["two_sided"][a], res["lower"][a] = {}, {}
        for name, df in [("E1_test_last", t_last), ("E2_test_all", t_all)]:
            ints = two_sided_methods(cal, df, alpha)
            lbs = lower_bound_methods(cal, df, alpha)
            res["two_sided"][a][name] = {}
            res["lower"][a][name] = {}
            for m, (lo, hi) in ints.items():
                d = M.summarize_intervals(df.y.to_numpy(), lo, hi, alpha)
                d["unit_avg_coverage"] = unit_avg_coverage(df.unit, (df.y >= lo) & (df.y <= hi))
                res["two_sided"][a][name][m] = d
            for m, lb in lbs.items():
                d = lower_metrics(df.rul_true.to_numpy(), lb, df.ens_mu.to_numpy())
                d["unit_avg_coverage"] = unit_avg_coverage(df.unit, df.rul_true >= lb)
                res["lower"][a][name][m] = d
            if name == "E2_test_all" and alpha == 0.1:
                bins = np.digitize(df.y, RUL_BINS[1:-1], right=False)
                res["conditional"]["two_sided_by_true_rul"] = {
                    m: M.conditional_coverage(df.y, lo, hi, bins, RUL_BIN_LABELS).reset_index(names="bin").to_dict("records")
                    for m, (lo, hi) in ints.items()}
                bins_t = np.digitize(df.rul_true, RUL_BINS[1:-1], right=False)
                res["conditional"]["lower_by_true_rul"] = {
                    m: pd.DataFrame({"bin": [RUL_BIN_LABELS[b] for b in bins_t], "cov": df.rul_true >= lb})
                    .groupby("bin", sort=False)["cov"].agg(["size", "mean"]).reindex(RUL_BIN_LABELS).dropna()
                    .reset_index().rename(columns={"size": "n", "mean": "coverage"}).to_dict("records")
                    for m, lb in lbs.items()}

    # ---- E3: random re-splits of the calibration engines
    units = cal.unit.unique()
    for alpha in ALPHAS:
        rows = []
        for r in range(N_RESPLITS):
            perm = rng.permutation(units)
            cu, tu = perm[: len(units) // 2], perm[len(units) // 2:]
            c, t = cal[cal.unit.isin(cu)], cal[cal.unit.isin(tu)]
            ints = two_sided_methods(c, t, alpha)
            lbs = lower_bound_methods(c, t, alpha)
            row = {}
            for m, (lo, hi) in ints.items():
                cov = (t.y >= lo) & (t.y <= hi)
                row[("two_sided", m, "unit_avg_coverage")] = unit_avg_coverage(t.unit, cov)
                row[("two_sided", m, "pooled_coverage")] = float(cov.mean())
                row[("two_sided", m, "mean_width")] = M.mean_width(lo, hi)
                row[("two_sided", m, "frac_infinite")] = M.frac_infinite(lo, hi)
            for m, lb in lbs.items():
                row[("lower", m, "unit_avg_coverage")] = unit_avg_coverage(t.unit, t.rul_true >= lb)
            rows.append(row)
        df = pd.DataFrame(rows)
        agg = {}
        for (kind, m, metric) in df.columns:
            v = df[(kind, m, metric)].to_numpy()
            agg.setdefault(kind, {}).setdefault(m, {})[metric] = {
                "mean": float(np.nanmean(v)), "std": float(np.nanstd(v)),
                "q05": float(np.nanquantile(v, 0.05)), "q95": float(np.nanquantile(v, 0.95))}
        res["resplit"][str(alpha)] = agg
    return res


def main():
    rng = np.random.default_rng(2024)
    all_res = {}
    for s in SUBSETS:
        if not (PRED / f"{s}_cal.parquet").exists():
            print(f"skip {s}: no predictions")
            continue
        all_res[s] = evaluate_subset(s, rng)
        r = all_res[s]["two_sided"]["0.1"]["E1_test_last"]
        print(f"\n=== {s}  alpha=0.1  E1 (official test, last window) ===")
        for m, d in r.items():
            print(f"  {m:38s} cov {d['coverage']:.3f}  width {d['mean_width']:6.1f}  IS {d['interval_score']:6.1f}")
        r = all_res[s]["resplit"]["0.1"]["two_sided"]
        print(f"=== {s}  alpha=0.1  E3 (200 re-splits, engine-averaged coverage) ===")
        for m, d in r.items():
            print(f"  {m:38s} cov {d['unit_avg_coverage']['mean']:.3f} +/- {d['unit_avg_coverage']['std']:.3f}  width {d['mean_width']['mean']:6.1f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evaluation.json").write_text(json.dumps(all_res, indent=1, default=float))
    print(f"\nwrote {OUT / 'evaluation.json'}")


if __name__ == "__main__":
    main()
