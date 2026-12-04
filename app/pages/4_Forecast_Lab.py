"""Forecast Lab: online conformal prediction intervals for compressor oil temperature under drift."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, METRO, fmt_pct, load_json, load_parquet, page_header, shade_events
from railcp import metrics as M
from railcp.conformal import online

page_header("Forecast Lab", "Online conformal intervals for 30-min-ahead oil temperature forecasts, with delayed labels")

METHODS = ["ACI", "Quantile tracker", "NexCP", "Rolling split CP", "Static split CP"]

with st.sidebar:
    ds_name = st.selectbox("Dataset", list(METRO))
    ds = METRO[ds_name]
    method = st.selectbox("Online method", METHODS)
    alpha = st.select_slider("Miscoverage alpha", options=[0.02, 0.05, 0.1, 0.2], value=0.1)
    delay = st.number_input("Label delay (10-min steps)", min_value=3, max_value=144, value=3,
                            help="A 30-min forecast is only scored 3 steps later; larger values simulate slower feedback.")
    if method == "ACI":
        gamma = st.select_slider("Step size gamma", options=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05], value=0.005)
        win = st.select_slider("Score window (weeks)", options=[1, 2, 4], value=1)
    elif method == "Quantile tracker":
        lr = st.select_slider("Learning rate (x recent score scale)", options=[0.001, 0.003, 0.01, 0.03, 0.1], value=0.01)
    elif method == "NexCP":
        rho = st.select_slider("Decay rho", options=[0.99, 0.995, 0.999], value=0.999,
                               help="0.999 is the report's setting (about 1,000 steps, one week, of effective "
                                    "history); it takes about 10 s to compute.")
    elif method == "Rolling split CP":
        win = st.select_slider("Window (weeks)", options=[1, 2, 4, 8], value=1)
    compare = st.checkbox("Overlay static split CP", value=True)

stream = load_parquet(f"results/{ds['key']}/forecast_stream.parquet")
warm = load_parquet(f"results/{ds['key']}/forecast_warm_scores.parquet")
if stream is None or warm is None:
    st.warning(f"Run `python experiments/metropt_forecast.py --dataset {ds['key']}` first.")
    st.stop()
info = load_json(f"results/{ds['key']}/forecast_evaluation.json") or {}
WEEK = 7 * 144


@st.cache_data(show_spinner="Running the online conformal procedure on the full stream...")
def run(key: str, method: str, alpha: float, delay: int, param: float | None, win: int | None):
    s = load_parquet(f"results/{key}/forecast_stream.parquet")
    w = load_parquet(f"results/{key}/forecast_warm_scores.parquet")["warm_scores"].to_numpy()
    y, yh = s["y"].to_numpy(), s["yhat"].to_numpy()
    if method == "ACI":
        r = online.aci(y, yh, alpha, gamma=param, delay=delay, cal_scores=w, window=win * WEEK)
    elif method == "Quantile tracker":
        r = online.quantile_tracker(y, yh, alpha, lr=param, delay=delay, cal_scores=w, scale_window=WEEK)
    elif method == "NexCP":
        r = online.nexcp(y, yh, alpha, rho=param, delay=delay, cal_scores=w)
    elif method == "Rolling split CP":
        r = online.rolling_split(y, yh, alpha, window=win * WEEK, delay=delay, cal_scores=w)
    else:
        r = online.static_split(y, yh, alpha, w)
    return r.lower, r.upper, r.alpha_t


param = {"ACI": locals().get("gamma"), "Quantile tracker": locals().get("lr"), "NexCP": locals().get("rho")}.get(method)
lo, hi, alpha_t = run(ds["key"], method, alpha, int(delay), param, locals().get("win"))
slo, shi, _ = run(ds["key"], "Static split CP", alpha, int(delay), None, None)

times = pd.DatetimeIndex(stream["time"])
y, yh = stream["y"].to_numpy(), stream["yhat"].to_numpy()
hit = (y >= lo) & (y <= hi)
fin = np.isfinite(hi - lo) & (hi >= lo)
week = times.to_period("W")
weekly = pd.Series(hit).groupby(week).agg(["mean", "size"])
weekly = weekly[weekly["size"] >= 144]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Coverage (whole stream)", fmt_pct(hit.mean()), delta=f"target {1 - alpha:.0%}", delta_color="off")
c2.metric("Worst / best week", f"{fmt_pct(weekly['mean'].min(), 0)} / {fmt_pct(weekly['mean'].max(), 0)}")
c3.metric("Mean width (deg C)", f"{np.mean((hi - lo)[fin]):.2f}")
c4.metric("Static split CP: coverage / width", f"{fmt_pct(np.mean((y >= slo) & (y <= shi)))} / {np.mean(shi - slo):.2f}")
pf = info.get("point_forecast", {})
if pf:
    st.caption(f"Point forecaster: LightGBM on the 30-min change of oil temperature. Test RMSE {pf.get('rmse', float('nan')):.3f} "
               f"deg C vs persistence {pf.get('rmse_persistence', float('nan')):.3f} deg C. {len(y):,} test steps.")

t_min, t_max = times.min().to_pydatetime(), times.max().to_pydatetime()
default_end = min(t_max, (times.min() + pd.Timedelta(days=14)).to_pydatetime())
rng = st.slider("Zoom", min_value=t_min, max_value=t_max, value=(t_min, default_end), format="YYYY-MM-DD")
m = (times >= rng[0]) & (times <= rng[1])

fig = go.Figure()
if compare:
    fig.add_trace(go.Scattergl(x=times[m], y=shi[m], line=dict(width=1, color="#9ca3af", dash="dot"), name="Static split CP"))
    fig.add_trace(go.Scattergl(x=times[m], y=slo[m], line=dict(width=1, color="#9ca3af", dash="dot"), showlegend=False))
fig.add_trace(go.Scatter(x=times[m], y=np.where(fin, hi, np.nan)[m], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=times[m], y=np.where(fin, lo, np.nan)[m], fill="tonexty", fillcolor=COLORS["band"], line=dict(width=0),
                         name=f"{method} ({1 - alpha:.0%})"))
fig.add_trace(go.Scattergl(x=times[m], y=yh[m], line=dict(width=1, color=COLORS["pred"]), name="forecast"))
fig.add_trace(go.Scattergl(x=times[m], y=y[m], line=dict(width=1, color=COLORS["truth"]), name="observed"))
miss = m & ~hit
fig.add_trace(go.Scattergl(x=times[miss], y=y[miss], mode="markers", marker=dict(color=COLORS["lower"], size=4), name="miss"))
shade_events(fig, ds["events"], rng[0], rng[1])
fig.update_layout(height=460, yaxis_title="oil temperature (deg C)", margin=dict(t=20), legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    f2 = go.Figure(go.Bar(x=weekly.index.astype(str), y=weekly["mean"], marker_color=np.where(
        np.abs(weekly["mean"] - (1 - alpha)) <= 0.05, COLORS["ok"], COLORS["alarm"])))
    f2.add_hline(y=1 - alpha, line_dash="dash", line_color=COLORS["lower"])
    f2.update_layout(height=320, title="Weekly coverage", yaxis_range=[max(0, weekly["mean"].min() - 0.05), 1], margin=dict(t=40))
    st.plotly_chart(f2, width="stretch")
with c2:
    roll = pd.Series(hit.astype(float)).rolling(WEEK, min_periods=144).mean()
    roll_s = pd.Series(((y >= slo) & (y <= shi)).astype(float)).rolling(WEEK, min_periods=144).mean()
    f3 = go.Figure()
    f3.add_trace(go.Scattergl(x=times, y=roll, name=method, line=dict(color=COLORS["pred"])))
    f3.add_trace(go.Scattergl(x=times, y=roll_s, name="Static split CP", line=dict(color="#9ca3af")))
    f3.add_hline(y=1 - alpha, line_dash="dash", line_color=COLORS["lower"])
    f3.update_layout(height=320, title="Rolling 1-week coverage", margin=dict(t=40), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(f3, width="stretch")

if method == "ACI":
    f4 = go.Figure(go.Scattergl(x=times, y=alpha_t, line=dict(width=1)))
    f4.add_hline(y=alpha, line_dash="dash")
    f4.update_layout(height=260, title="ACI working level alpha_t", margin=dict(t=40))
    st.plotly_chart(f4, width="stretch")

st.caption("All methods only use scores whose labels have been revealed (t - delay). ACI and the quantile tracker have "
           "deterministic long-run coverage bounds that hold for any sequence, including drift (docs/theory.md, Prop. 6-7); "
           "the static interval calibrated on the first week over-covers as summer variability changes.")
