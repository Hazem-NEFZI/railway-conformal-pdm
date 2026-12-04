"""RUL Explorer: live inference on NASA test engines with conformal intervals and lower bounds."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, available_subsets, load_bundle, load_predictions, load_raw_cmapss, page_header
from railcp.rul_uq import CONFORMAL_METHODS, TWO_SIDED_METHODS, lower_bound_methods, two_sided_methods

page_header("RUL Explorer", "Live inference with the trained deep ensemble on the official NASA C-MAPSS test engines")

subsets = available_subsets()
if not subsets:
    st.warning("No trained models found. Run `python experiments/cmapss_train.py` first.")
    st.stop()

with st.sidebar:
    subset = st.selectbox("Subset", subsets, help="FD001/FD003: one operating condition; FD002/FD004: six conditions.")
    alpha = st.select_slider("Miscoverage alpha", options=[0.05, 0.1, 0.2], value=0.1,
                             help="Intervals target coverage 1 - alpha. The quantile network was trained for these three levels.")
    method = st.selectbox("Two-sided interval method", TWO_SIDED_METHODS, index=TWO_SIDED_METHODS.index("Unit-level normalized CP"))
    lb_method = st.selectbox("Lower-bound method", TWO_SIDED_METHODS, index=TWO_SIDED_METHODS.index("Unit-level normalized CP"))

train, test, rul_file = load_raw_cmapss(subset)
units = sorted(test["unit"].unique())
unit = st.selectbox(f"Test engine ({len(units)} in {subset})", units, index=0)

bundle = load_bundle(subset)
raw_u = test[test["unit"] == unit]
with st.spinner("Running the 5-member ensemble, MC dropout and the quantile network..."):
    w = bundle.windows(raw_u)
    pred = bundle.predict(w.X, mc_samples=30)
pred.insert(0, "unit", w.unit)
pred.insert(1, "cycle", w.cycle)
pred.insert(2, "y", w.y)
pred.insert(3, "rul_true", w.rul_true)

cal = load_predictions(subset, "cal")
ints = two_sided_methods(cal, pred, alpha)
lbs = lower_bound_methods(cal, pred, alpha)
lo, hi = ints[method]
lb = lbs[lb_method]

last = pred.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Observed cycles", int(last.cycle))
c2.metric("True RUL at last cycle (NASA)", int(last.rul_true))
c3.metric("Predicted RUL (ensemble)", f"{last.ens_mu:.0f}")
c4.metric(f"Guaranteed lower bound ({int(100 * (1 - alpha))} %)", f"{max(lb[-1], 0):.0f} cycles",
          delta="covers the truth" if last.rul_true >= lb[-1] else "missed", delta_color="normal" if last.rul_true >= lb[-1] else "inverse")

st.info(f"**Maintenance decision.** With probability at least {1 - alpha:.0%} (over the fleet), engine {unit} "
        f"survives at least **{max(lb[-1], 0):.0f} more cycles**: schedule the intervention before cycle "
        f"**{int(last.cycle + max(lb[-1], 0))}**. Two-sided {1 - alpha:.0%} interval on the capped RUL: "
        f"[{max(lo[-1], 0):.0f}, {hi[-1]:.0f}].")

fig = go.Figure()
fig.add_trace(go.Scatter(x=pred.cycle, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=pred.cycle, y=lo, fill="tonexty", fillcolor=COLORS["band"], line=dict(width=0),
                         name=f"{method} ({1 - alpha:.0%})"))
fig.add_trace(go.Scatter(x=pred.cycle, y=pred.ens_mu, name="Predicted RUL (ensemble mean)", line=dict(color=COLORS["pred"], width=2)))
fig.add_trace(go.Scatter(x=pred.cycle, y=lb, name=f"Lower bound: {lb_method}", line=dict(color=COLORS["lower"], dash="dot")))
fig.add_trace(go.Scatter(x=pred.cycle, y=pred.y, name="True RUL (capped at 125)", line=dict(color=COLORS["truth"], dash="dash")))
fig.add_trace(go.Scatter(x=pred.cycle, y=pred.rul_true, name="True RUL", line=dict(color="#6b7280", width=1)))
fig.update_layout(height=480, xaxis_title="cycle", yaxis_title="remaining useful life (cycles)",
                  legend=dict(orientation="h", y=-0.2), margin=dict(t=30))
st.plotly_chart(fig, width="stretch")

cov = np.mean((pred.y >= lo) & (pred.y <= hi))
cov_lb = np.mean(pred.rul_true >= lb)
st.markdown(f"On this engine: two-sided coverage **{cov:.1%}** of its {len(pred)} windows, lower-bound coverage "
            f"**{cov_lb:.1%}**, mean width **{np.mean(hi - lo):.1f}** cycles. Coverage is guaranteed on average over "
            f"engines, not for each engine; use the Calibration Lab for fleet-level statistics.")

with st.expander("Uncertainty decomposition (epistemic vs total)"):
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=pred.cycle, y=pred.ens_sigma, name="ensemble total sigma"))
    f2.add_trace(go.Scatter(x=pred.cycle, y=pred.ens_sigma_epi, name="ensemble epistemic sigma (member disagreement)"))
    f2.add_trace(go.Scatter(x=pred.cycle, y=pred.mc_sigma, name="MC dropout total sigma"))
    f2.update_layout(height=320, xaxis_title="cycle", yaxis_title="cycles", margin=dict(t=20))
    st.plotly_chart(f2, width="stretch")
    st.caption("Normalized CP rescales the ensemble sigma so that the intervals get a finite-sample coverage guarantee; "
               "the raw Gaussian intervals have no such guarantee.")

with st.expander("Data: model outputs for this engine"):
    show = pred[["cycle", "y", "rul_true", "ens_mu", "ens_sigma", "mc_mu", "mc_sigma"]].copy()
    show["lower"], show["upper"], show["lower_bound"] = lo, hi, lb
    st.dataframe(show.round(2), hide_index=True, width="stretch")
    st.download_button("Download CSV", show.to_csv(index=False), file_name=f"{subset}_engine{unit}_rul.csv")
