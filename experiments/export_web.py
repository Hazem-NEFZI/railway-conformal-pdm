"""Export compact real-data files for the static web dashboard (``web/``).

The dashboard recomputes every conformal procedure in the browser from these
model outputs; nothing in it is pre-baked except the headline numbers, which are
copied from the evaluation JSON files.

Usage:  python experiments/export_web.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railcp.data.cmapss import SUBSETS  # noqa: E402
from railcp.data.metropt import METROPT2_FAILURES, METROPT3_FAILURES  # noqa: E402

OUT = ROOT / "web/data"
PRED = ROOT / "results/cmapss/predictions"


def cmapss() -> dict:
    info = {}
    for s in SUBSETS:
        if not (PRED / f"{s}_cal.parquet").exists():
            continue
        cal = pd.read_parquet(PRED / f"{s}_cal.parquet").assign(split="c")
        tst = pd.read_parquet(PRED / f"{s}_test_all.parquet").assign(split="t")
        df = pd.concat([cal, tst], ignore_index=True)
        out = pd.DataFrame({
            "s": df["split"], "u": df["unit"].astype(int), "c": df["cycle"].astype(int),
            "y": df["y"].round(0).astype(int), "r": df["rul_true"].round(0).astype(int),
            "mu": df["ens_mu"].round(2), "sd": df["ens_sigma"].round(3),
            "mmu": df["mc_mu"].round(2), "msd": df["mc_sigma"].round(3),
        })
        out.to_csv(OUT / f"cmapss_{s}.csv", index=False)
        info[s] = {"cal_units": int(cal.unit.nunique()), "cal_windows": len(cal),
                   "test_units": int(tst.unit.nunique()), "test_windows": len(tst),
                   "bytes": (OUT / f"cmapss_{s}.csv").stat().st_size}
    return info


def metro() -> dict:
    info = {}
    for key, events in [("metropt3", METROPT3_FAILURES), ("metropt2", METROPT2_FAILURES)]:
        a = pd.read_parquet(ROOT / f"results/{key}/anomaly_stream.parquet")
        t = pd.to_datetime(a["time"]).dt.strftime("%Y-%m-%d %H:%M")
        cols = {"t": t}
        for det, short in [("mahalanobis", "ma"), ("autoencoder", "ae"), ("iforest", "if")]:
            for mode, m in [("static", "s"), ("recal", "r"), ("cens", "c")]:
                cols[f"{short}_{m}"] = a[f"{det}_p_{mode}"].map(lambda v: f"{v:.4g}")
        cols["duty"] = a["feat_duty"].round(3)
        cols["tp3"] = a["feat_TP3_mean"].round(3)
        cols["oil"] = a["feat_Oil_temperature_mean"].round(2)
        pd.DataFrame(cols).to_csv(OUT / f"anomaly_{key}.csv", index=False)

        f = pd.read_parquet(ROOT / f"results/{key}/forecast_stream.parquet")
        pd.DataFrame({"t": pd.to_datetime(f["time"]).dt.strftime("%Y-%m-%d %H:%M"),
                      "y": f["y"].map(lambda v: f"{v:.10g}"), "f": f["yhat"].map(lambda v: f"{v:.10g}")}).to_csv(OUT / f"forecast_{key}.csv", index=False)
        warm = pd.read_parquet(ROOT / f"results/{key}/forecast_warm_scores.parquet")["warm_scores"].tolist()
        ae = json.loads((ROOT / f"results/{key}/anomaly_evaluation.json").read_text())
        fe = json.loads((ROOT / f"results/{key}/forecast_evaluation.json").read_text())
        info[key] = {
            "events": [{"start": str(e.start)[:16], "end": str(e.end)[:16], "label": e.label} for e in events],
            "warm_scores": warm,
            "unreported_signature_days": ae.get("unreported_signature_days", {}),
            "forecast": {"point": fe["point_forecast"], "methods": {m: {k: v[k] for k in
                         ("coverage", "mean_width", "weekly_coverage_min", "weekly_coverage_max", "frac_infinite")}
                         for m, v in fe["methods"].items()}},
            "n_anomaly_windows": len(a), "n_forecast_steps": len(f),
            "mahalanobis": mahalanobis_params(key),
            "alarm_headline": {det: {
                "rule": "static CP (1h Vovk-Wang)", "alpha": 0.01,
                "n_detected_24h": r["detection"]["24h"]["n_detected"], "n_events": r["detection"]["24h"]["n_events"],
                "far_normal": r["window_far_normal"], "far_normal_without_signature": r["window_far_normal_without_failure_signature"],
                "false_episodes_per_30d": r["detection"]["24h"]["false_episodes_per_30d"]}
                for det, r in ((d, ae["detectors"][d]["rules"]["0.01"]["static CP (1h Vovk-Wang)"]) for d in ae["detectors"])},
        }
    return info


def mahalanobis_params(key: str) -> dict:
    """Everything needed to score a new APU recording in the browser (exact same computation)."""
    with open(ROOT / f"models/{key}_mahalanobis_detector.pkl", "rb") as fh:
        d = pickle.load(fh)
    det = d["detector"]
    return {"features": d["features"], "mean": det.scaler.mean_.tolist(), "scale": det.scaler.scale_.tolist(),
            "precision": np.asarray(det.precision).tolist(), "cal_scores": sorted(float(f"{v:.6g}") for v in d["cal_scores"]),
            "train_period": list(d["train_period"]), "cal_period": list(d["cal_period"])}


def headline() -> dict:
    if not (ROOT / "results/cmapss/evaluation.json").exists():
        print("warning: results/cmapss/evaluation.json missing; no C-MAPSS headline numbers")
        return {}
    ev = json.loads((ROOT / "results/cmapss/evaluation.json").read_text())
    tr = json.loads((ROOT / "results/cmapss/train_summary.json").read_text())
    out = {}
    for s, r in ev.items():
        e3 = r["resplit"]["0.1"]
        out[s] = {
            "e3_two_sided": {m: {"cov": d["unit_avg_coverage"]["mean"], "q05": d["unit_avg_coverage"]["q05"],
                                 "width": d["mean_width"]["mean"]} for m, d in e3["two_sided"].items()},
            "e3_lower": {m: {"cov": d["unit_avg_coverage"]["mean"], "q05": d["unit_avg_coverage"]["q05"]}
                         for m, d in e3["lower"].items()},
            "point": tr[s]["test_last_point_metrics"]["ensemble"],
        }
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sample = ROOT / "data/samples/metropt3_air_leak_2020-04-16_to_2020-04-19.csv"
    (OUT / "sample_metropt3_air_leak_2020-04-16.csv").write_bytes(sample.read_bytes())
    summary = {"cmapss": cmapss(), "metro": metro(), "headline": headline()}
    (OUT / "summary.json").write_text(json.dumps(summary, default=float))
    for p in sorted(OUT.iterdir()):
        print(f"{p.name:28s} {p.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
