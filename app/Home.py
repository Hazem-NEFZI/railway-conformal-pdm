"""railcp: trustworthy uncertainty for railway predictive maintenance (Streamlit app).

Run:  streamlit run app/Home.py
"""

import pandas as pd
import streamlit as st

from common import ROOT, available_subsets, fmt_pct, load_json, page_header

page_header("Trustworthy uncertainty for railway predictive maintenance",
            "Conformal prediction on real data: guaranteed coverage for RUL, forecasts and alarms")

st.markdown(
    """
This app runs the trained models of the project on **real data** and lets you test the uncertainty layer
interactively. Every interval and every alarm is computed live from the conformal procedures of the `railcp` package.

| Page | What you can do |
|---|---|
| **RUL Explorer** | Pick a test engine, see the predicted remaining useful life with a conformal band and a guaranteed lower bound |
| **Calibration Lab** | Compare MC dropout, deep ensembles, quantile regression and conformal methods: coverage, width, conditional coverage |
| **Metro Monitor** | Replay the metro air-production-unit stream with conformal alarms and the operator's failure reports |
| **Forecast Lab** | Online conformal forecasting under seasonal drift (ACI, quantile tracking, NexCP...) with delayed labels |
| **Test Your Data** | Upload your own engine trajectory or APU recording and get intervals / alarms from the trained models |
"""
)

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("MetroPT-3")
    st.markdown("Real metro-train APU, Porto, Feb-Aug 2020, 10 s sampling, 1,516,948 rows, 4 reported air leaks. "
                "UCI id 791, CC BY 4.0.")
with c2:
    st.subheader("MetroPT2")
    st.markdown("Real metro-train APU, Porto, Apr-Jul 2022, 1 Hz, 7,116,940 rows, air leak + oil leak. "
                "Zenodo 7766691, CC BY 4.0.")
with c3:
    st.subheader("NASA C-MAPSS")
    st.markdown("Standard simulated turbofan run-to-failure benchmark (FD001-FD004), the reference for RUL "
                "uncertainty methods. Public domain.")

st.divider()
st.subheader("Headline results")
ev = load_json("results/cmapss/evaluation.json")
if ev:
    rows = []
    for s, r in ev.items():
        e3 = r["resplit"]["0.1"]["two_sided"]
        e1 = r["two_sided"]["0.1"]["E1_test_last"]
        for m in ["Deep ensemble (Gaussian)", "MC dropout (Gaussian)", "Split CP (pooled windows)", "Unit-level CP", "Unit-level normalized CP"]:
            if m in e3:
                rows.append({"subset": s, "method": m,
                             "coverage, fleet re-splits (target 90 %)": fmt_pct(e3[m]["unit_avg_coverage"]["mean"]),
                             "coverage, NASA test (last window)": fmt_pct(e1[m]["coverage"]),
                             "mean width (cycles)": round(e1[m]["mean_width"], 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.info("Run `python experiments/cmapss_evaluate.py` to populate C-MAPSS results.")

fc = load_json("results/metropt3/forecast_evaluation.json")
if fc:
    st.markdown("**Online forecasting of compressor oil temperature (MetroPT-3, 30 min ahead, target 90 %)**")
    st.dataframe(pd.DataFrame([{"method": k, "coverage": fmt_pct(v["coverage"]),
                                "weekly coverage range": f"{100 * v['weekly_coverage_min']:.0f}-{100 * v['weekly_coverage_max']:.0f} %",
                                "mean width (deg C)": round(v["mean_width"], 2)} for k, v in fc["methods"].items()]),
                 hide_index=True, width="stretch")

st.caption(f"Trained C-MAPSS models available for: {', '.join(available_subsets()) or 'none yet'}. "
           f"Project root: {ROOT.name}. Source, theory and report: see README.md, docs/theory.md, REPORT.md.")
