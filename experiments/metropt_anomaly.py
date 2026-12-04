"""Conformal anomaly detection with false-alarm control on real metro-train APU data.

Protocol (fixed before looking at test results; per UCI: "the first month can
be used for training"):

MetroPT-3 (2020)  train Feb 1-29   | initial calibration Mar 1-31 | stream Apr 1 -> Sep 1
MetroPT2  (2022)  train Apr 28-May 18 | initial calibration May 18-31 | stream Jun 1 -> Jul 28
                  (shorter because the first failure is on June 4)

10-minute windows, 20 physically motivated features (railcp.data.metropt).
Three detectors x three alarm rules:

* ``train-quantile``  threshold = (1 - alpha) quantile of the *training* scores
                      (the usual heuristic, no guarantee)
* ``static CP``       conformal p-values against the initial calibration set
* ``recalibrated CP`` delayed-feedback recalibration: calibration scores from
                      [t - 7 d - 28 d, t - 7 d], excluding windows within 2 days of
                      failures reported (with a 1 day lag) before t
* ``censored recal. CP`` same, and windows within 12 h of an alarm (aggregated
                      p <= 0.01) never enter later calibration sets

Alarm at a window when the Vovk-Wang aggregated p-value of the last K=6 windows
(1 hour) is <= alpha.  Evaluation against the operator's failure reports:
window-level FAR on normal operation (more than 7 days before / 2 days after any
report), detection and lead time for horizons of 24 h, 72 h and 7 days.

Usage:  python experiments/metropt_anomaly.py [--dataset metropt3|metropt2]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railcp.conformal.anomaly import aggregate_pvalues, evaluate_alarms, recalibrated_conformal_pvalues, static_conformal_pvalues
from railcp.data.metropt import (FEATURES, METROPT2_FAILURES, METROPT3_FAILURES, event_mask, load_metropt2,
                                 load_metropt3, window_features)
from railcp.models.anomaly_detectors import DETECTORS

CONFIG = {
    "metropt3": dict(train=("2020-02-01", "2020-03-01"), cal=("2020-03-01", "2020-04-01"),
                     stream=("2020-04-01", "2020-09-02"), events=METROPT3_FAILURES),
    "metropt2": dict(train=("2022-04-28", "2022-05-18"), cal=("2022-05-18", "2022-06-01"),
                     stream=("2022-06-01", "2022-07-29"), events=METROPT2_FAILURES),
}
ALPHAS = [0.001, 0.01, 0.05]
AGG_K = 6
CENSOR_ALPHA = 0.01   # = alarm level: never learn "normal" from windows that raised an alarm
RECAL = dict(delay=pd.Timedelta(days=7), window=pd.Timedelta(days=28), report_lag=pd.Timedelta(days=1),
             exclusion_margin=pd.Timedelta(days=2), min_cal=500, refresh=pd.Timedelta(hours=6))
HORIZONS = {"24h": pd.Timedelta(hours=24), "72h": pd.Timedelta(hours=72), "7d": pd.Timedelta(days=7)}
NORMAL_BEFORE, NORMAL_AFTER = pd.Timedelta(days=7), pd.Timedelta(days=2)


def normal_mask(index, events):
    return ~event_mask(index, events, before=NORMAL_BEFORE, after=NORMAL_AFTER)


def run(dataset: str) -> dict:
    cfg = CONFIG[dataset]
    raw = load_metropt3(ROOT / "data/raw/metropt3") if dataset == "metropt3" else load_metropt2(ROOT / "data/raw/metropt2")
    feats = window_features(raw, "10min")
    sl = lambda a, b: feats.loc[(feats.index >= a) & (feats.index < b)]
    f_tr, f_cal, f_st = sl(*cfg["train"]), sl(*cfg["cal"]), sl(*cfg["stream"])
    events = cfg["events"]
    print(f"[{dataset}] windows: train {len(f_tr)}, cal {len(f_cal)}, stream {len(f_st)}", flush=True)

    out = {"dataset": dataset, "n_windows": {"train": len(f_tr), "cal": len(f_cal), "stream": len(f_st)},
           "events": [{"label": e.label, "start": str(e.start), "end": str(e.end)} for e in events],
           "config": {"alphas": ALPHAS, "agg_k": AGG_K, **{k: str(v) for k, v in RECAL.items()},
                      "normal_def": f"outside [start-{NORMAL_BEFORE}, end+{NORMAL_AFTER}]"},
           "detectors": {}}
    series = {"time": f_st.index.astype(str).tolist()}
    norm_st = normal_mask(f_st.index, events)
    no_sig = f_st["duty"].to_numpy() <= 0.9   # windows without the failure signature (secondary metric)
    for key, cls in DETECTORS.items():
        det = cls().fit(f_tr[FEATURES].to_numpy())
        s_tr = det.score(f_tr[FEATURES].to_numpy())
        s_cal = det.score(f_cal[FEATURES].to_numpy())
        s_st = det.score(f_st[FEATURES].to_numpy())
        p_static = static_conformal_pvalues(s_cal, s_st)
        p_recal, n_used = recalibrated_conformal_pvalues(f_st.index, s_st, f_cal.index, s_cal, events=events, **RECAL)
        p_cens, n_used_c = recalibrated_conformal_pvalues(f_st.index, s_st, f_cal.index, s_cal, events=events,
                                                          censor_alpha=CENSOR_ALPHA, censor_k=AGG_K, **RECAL)
        (ROOT / "models").mkdir(exist_ok=True)
        with open(ROOT / "models" / f"{dataset}_{key}_detector.pkl", "wb") as fh:
            pickle.dump({"detector": det, "features": FEATURES, "cal_scores": s_cal, "cal_times": f_cal.index,
                         "train_period": cfg["train"], "cal_period": cfg["cal"]}, fh)
        series[f"{key}_score"] = s_st.round(6).tolist()
        series[f"{key}_p_static"] = p_static.round(6).tolist()
        series[f"{key}_p_recal"] = p_recal.round(6).tolist()
        series[f"{key}_p_cens"] = p_cens.round(6).tolist()
        res = {"name": det.name, "rules": {}}
        for alpha in ALPHAS:
            thr = np.quantile(s_tr, 1 - alpha)
            agg_static = aggregate_pvalues(p_static, AGG_K, "mean2")
            agg_recal = aggregate_pvalues(p_recal, AGG_K, "mean2")
            agg_cens = aggregate_pvalues(p_cens, AGG_K, "mean2")
            rules = {
                "train-quantile (raw)": s_st > thr,
                "static CP (raw p)": p_static <= alpha,
                "recalibrated CP (raw p)": p_recal <= alpha,
                "static CP (1h Vovk-Wang)": agg_static <= alpha,
                "recalibrated CP (1h Vovk-Wang)": agg_recal <= alpha,
                "censored recal. CP (raw p)": p_cens <= alpha,
                "censored recal. CP (1h Vovk-Wang)": agg_cens <= alpha,
            }
            res["rules"][str(alpha)] = {}
            for rname, alarms in rules.items():
                ev = {h: evaluate_alarms(f_st.index, alarms, events, horizon=hv, normal_margin=pd.Timedelta(0))
                      for h, hv in HORIZONS.items()}
                far = float(alarms[norm_st].mean())
                far_nosig = float(alarms[norm_st & no_sig].mean())
                monthly = pd.Series(alarms[norm_st], index=f_st.index[norm_st]).groupby(f_st.index[norm_st].to_period("M")).mean()
                res["rules"][str(alpha)][rname] = {
                    "window_far_normal": far,
                    "window_far_normal_without_failure_signature": far_nosig,
                    "monthly_far_normal": {str(k): float(v) for k, v in monthly.items()},
                    "detection": {h: {"n_detected": e["n_detected"], "n_events": e["n_events"],
                                      "events": e["events"], "false_alarm_episodes": e["false_alarm_episodes"],
                                      "false_episodes_per_30d": e["false_episodes_per_30d"]} for h, e in ev.items()},
                }
        # p-value calibration diagnostics on normal stream windows (should be ~uniform if exchangeable)
        res["pvalue_uniformity_normal"] = {
            "static": {"frac_le_0.01": float((p_static[norm_st] <= 0.01).mean()), "frac_le_0.05": float((p_static[norm_st] <= 0.05).mean()),
                        "mean": float(p_static[norm_st].mean())},
            "recalibrated": {"frac_le_0.01": float((p_recal[norm_st] <= 0.01).mean()), "frac_le_0.05": float((p_recal[norm_st] <= 0.05).mean()),
                              "mean": float(p_recal[norm_st].mean())},
            "censored": {"frac_le_0.01": float((p_cens[norm_st] <= 0.01).mean()), "frac_le_0.05": float((p_cens[norm_st] <= 0.05).mean()),
                         "mean": float(p_cens[norm_st].mean())},
        }
        # Are "false" alarms really false?  Compare with the failure signature
        # (compressor loading > 90 % of the window), which characterises the reported failures.
        al = (aggregate_pvalues(p_static, AGG_K, "mean2") <= 0.01)
        sig = f_st["duty"].to_numpy() > 0.9
        in_ev = event_mask(f_st.index, events)
        res["failure_signature_check"] = {
            "signature": "duty > 0.9 (compressor loading > 90% of the 10-min window)",
            "frac_signature_in_reported_failure_windows": float(sig[in_ev].mean()),
            "frac_signature_in_normal_alarm_windows": float(sig[norm_st & al].mean()) if (norm_st & al).any() else None,
            "frac_signature_in_normal_nonalarm_windows": float(sig[norm_st & ~al].mean()),
            "n_normal_alarm_windows": int((norm_st & al).sum()),
        }
        res["median_cal_size_recal"] = float(np.median(n_used))
        res["median_cal_size_censored"] = float(np.median(n_used_c))
        if key == "mahalanobis":
            contrib = pd.DataFrame(det.contributions(f_st[FEATURES].to_numpy()), index=f_st.index, columns=FEATURES)
            in_ev = event_mask(f_st.index, events)
            res["top_contributions_during_failures"] = contrib[in_ev].mean().sort_values(ascending=False).head(6).round(2).to_dict()
        out["detectors"][key] = res
        r = res["rules"]["0.01"]
        print(f"[{dataset}] {det.name}: alpha=0.01")
        for rname, d in r.items():
            dd = d["detection"]["72h"]
            print(f"   {rname:32s} FAR(normal) {d['window_far_normal']:.4f}  detected {dd['n_detected']}/{dd['n_events']}"
                  f"  false episodes/30d {dd['false_episodes_per_30d']:.2f}", flush=True)
    sig_days = f_st["duty"].gt(0.9).resample("1D").mean()
    norm_days = pd.Series(normal_mask(sig_days.index, events), index=sig_days.index)
    out["unreported_signature_days"] = {str(k.date()): round(float(v), 3) for k, v in sig_days[(sig_days > 0.5) & norm_days].items()}
    feat_out = f_st[["duty", "TP3_mean", "Motor_current_mean", "Oil_temperature_mean", "load_starts", "DV_pressure_mean"]].round(4)
    for c in feat_out.columns:
        series[f"feat_{c}"] = feat_out[c].tolist()
    od = ROOT / "results" / dataset
    od.mkdir(parents=True, exist_ok=True)
    (od / "anomaly_evaluation.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame(series).to_parquet(od / "anomaly_stream.parquet", index=False)
    # calibration scores for the web dashboard / app
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="metropt3", choices=list(CONFIG))
    run(ap.parse_args().dataset)


if __name__ == "__main__":
    main()
