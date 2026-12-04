"""Calibration Lab: compare UQ methods on the official NASA test sets, recomputed live."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import available_subsets, load_json, load_predictions, page_header
from railcp import metrics as M
from railcp.rul_uq import CONFORMAL_METHODS, NEEDS_TRAINED_QUANTILE, TWO_SIDED_METHODS, lower_bound_methods, two_sided_methods

page_header("Calibration Lab", "Are the intervals honest?  Coverage, sharpness and conditional coverage, computed live")

subsets = available_subsets()
if not subsets:
    st.warning("No predictions found. Run the training script first.")
    st.stop()

with st.sidebar:
    subset = st.selectbox("Subset", subsets)
    alpha = st.select_slider("Miscoverage alpha", options=[0.05, 0.1, 0.2], value=0.1)
    evalset = st.radio("Evaluation set", ["Official test, last window (1 per engine)", "Official test, all windows"])

cal = load_predictions(subset, "cal")
test = load_predictions(subset, "test_last" if evalset.startswith("Official test, last") else "test_all")
st.markdown(f"Calibration: **{cal.unit.nunique()} held-out training engines** ({len(cal)} windows). "
            f"Evaluation: **{test.unit.nunique()} NASA test engines** ({len(test)} points). Target coverage **{1 - alpha:.0%}**.")

tab1, tab2, tab3, tab4 = st.tabs(["Two-sided intervals", "Lower bounds (maintenance)", "Reliability curve", "Fleet re-splits (theory check)"])

with tab1:
    ints = two_sided_methods(cal, test, alpha)
    rows = []
    for m, (lo, hi) in ints.items():
        d = M.summarize_intervals(test.y.to_numpy(), lo, hi, alpha)
        rows.append({"method": m, "conformal": m in CONFORMAL_METHODS, "coverage": d["coverage"],
                     "95% CI low": d["coverage_ci95"][0], "95% CI high": d["coverage_ci95"][1],
                     "mean width (bounded)": d["mean_width"], "unbounded intervals": d["frac_infinite"],
                     "interval score": d["interval_score"]})
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df.method, y=df.coverage, marker_color=np.where(df.conformal, "#2563eb", "#9ca3af"),
                         error_y=dict(type="data", symmetric=False, array=df["95% CI high"] - df.coverage,
                                      arrayminus=df.coverage - df["95% CI low"])))
    fig.add_hline(y=1 - alpha, line_dash="dash", line_color="#dc2626", annotation_text=f"target {1 - alpha:.0%}")
    fig.update_layout(height=420, yaxis_title="empirical coverage", yaxis_range=[max(0, df.coverage.min() - 0.15), 1.0],
                      margin=dict(t=20), xaxis_tickangle=-20)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df.drop(columns="conformal").style.format({"coverage": "{:.3f}", "95% CI low": "{:.3f}", "95% CI high": "{:.3f}",
                                                             "mean width (bounded)": "{:.1f}", "unbounded intervals": "{:.1%}",
                                                             "interval score": "{:.1f}"}, na_rep="-"),
                 hide_index=True, width="stretch")
    st.caption("Blue: conformal methods (finite-sample guarantee under exchangeability of engines). Grey: model-based "
               "baselines. Error bars: Clopper-Pearson 95% intervals for the empirical coverage. An unbounded interval "
               "is the honest conformal answer when a calibration group holds fewer than (1 - alpha) / alpha engines "
               "(e.g. Mondrian bins at alpha = 0.05); its interval score is infinite.")

    st.subheader("Conditional coverage by true RUL")
    bins = [0, 25, 50, 75, 100, 125, np.inf]
    labels = ["0-25", "25-50", "50-75", "75-100", "100-125", ">=125"]
    b = np.digitize(test.y, bins[1:-1])
    cc = []
    for m, (lo, hi) in ints.items():
        ok = (test.y >= lo) & (test.y <= hi)
        g = pd.Series(ok.to_numpy()).groupby(b).mean()
        for k, v in g.items():
            cc.append({"method": m, "true RUL bin": labels[k], "coverage": v})
    cc = pd.DataFrame(cc).pivot(index="method", columns="true RUL bin", values="coverage")
    cc = cc[[l for l in labels if l in cc.columns]]
    st.plotly_chart(px.imshow(cc, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=0.5, zmax=1.0, aspect="auto"),
                    width="stretch")
    st.caption("Marginal guarantees can hide under-coverage near failure. Mondrian CP (bins of predicted RUL) targets "
               "coverage within each predicted-RUL bin.")

with tab2:
    lbs = lower_bound_methods(cal, test, alpha)
    rows = []
    for m, lb in lbs.items():
        ok = test.rul_true.to_numpy() >= lb
        ci = M.binomial_ci(int(ok.sum()), ok.size)
        rows.append({"method": m, "coverage of true RUL": ok.mean(), "95% CI": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                     "mean lower bound": np.mean(np.maximum(lb, 0)), "unbounded (bound = 0)": np.mean(~np.isfinite(lb)),
                     "mean unused life (true RUL - bound)": np.mean(test.rul_true - np.maximum(lb, 0))})
    st.dataframe(pd.DataFrame(rows).style.format({"coverage of true RUL": "{:.3f}", "mean lower bound": "{:.1f}",
                                                  "unbounded (bound = 0)": "{:.1%}",
                                                  "mean unused life (true RUL - bound)": "{:.1f}"}),
                 hide_index=True, width="stretch")
    st.caption("A lower bound is what a maintenance planner needs: 'the asset survives at least L cycles with probability "
               ">= 1 - alpha'. The trade-off is safety (coverage) vs. wasted life (unused life).")

with tab3:
    grid = np.round(np.arange(0.05, 0.51, 0.05), 2)
    rel = []
    for a in grid:
        for m, (lo, hi) in two_sided_methods(cal, test, float(a)).items():
            rel.append({"nominal coverage": 1 - a, "method": m, "empirical coverage": M.coverage(test.y, lo, hi)})
    rel = pd.DataFrame(rel)
    fig = px.line(rel, x="nominal coverage", y="empirical coverage", color="method", markers=True)
    fig.add_trace(go.Scatter(x=[0.5, 0.95], y=[0.5, 0.95], mode="lines", line=dict(dash="dash", color="black"), name="ideal"))
    fig.update_layout(height=480, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    st.caption("Quantile-based methods only appear at the quantile levels the network was trained for.")

with tab4:
    ev = load_json("results/cmapss/evaluation.json")
    if not ev or subset not in ev:
        st.info("Run `python experiments/cmapss_evaluate.py` to compute the 200 re-splits.")
    else:
        r = ev[subset]["resplit"][str(alpha)]["two_sided"]
        df = pd.DataFrame([{"method": m, "engine-averaged coverage (mean)": d["unit_avg_coverage"]["mean"],
                            "std over 200 splits": d["unit_avg_coverage"]["std"],
                            "5th pct": d["unit_avg_coverage"]["q05"], "pooled-window coverage": d["pooled_coverage"]["mean"],
                            "mean width (bounded)": d["mean_width"]["mean"],
                            "unbounded intervals": d.get("frac_infinite", {}).get("mean", np.nan)} for m, d in r.items()])
        st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c != "method"}, na_rep="-"), hide_index=True, width="stretch")
        st.caption("Protocol E3: the held-out calibration engines are split 200 times into calibration / test halves. "
                   "Theorem 3 (docs/theory.md) guarantees mean engine-averaged coverage >= 1 - alpha for unit-level CP. "
                   "When a half holds few engines (15 on FD001 and FD003), Mondrian bins below 90 predicted cycles hold "
                   "too few of them and return unbounded intervals; the mean width averages the bounded ones.")
