"""Metro Monitor: replay the real APU stream with conformal alarms vs. the operator's failure reports."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import COLORS, METRO, fmt_pct, load_json, load_parquet, page_header, shade_events
from railcp.conformal.anomaly import aggregate_pvalues, evaluate_alarms
from railcp.data.metropt import event_mask

page_header("Metro Monitor", "Conformal anomaly detection on the air production unit of Porto metro trains (real data)")

with st.sidebar:
    ds_name = st.selectbox("Dataset", list(METRO))
    ds = METRO[ds_name]
    detector = st.selectbox("Detector", ["mahalanobis", "autoencoder", "iforest"],
                            format_func={"mahalanobis": "Mahalanobis (Ledoit-Wolf)", "autoencoder": "Autoencoder",
                                         "iforest": "Isolation Forest"}.get)
    mode = st.radio("Calibration", ["static", "recal", "cens"], format_func={
        "static": "Static (initial month)", "recal": "Delayed-feedback recalibration",
        "cens": "Recalibration + alarm censoring"}.get)
    alpha = st.select_slider("False-alarm level alpha (per window)", options=[0.001, 0.005, 0.01, 0.02, 0.05], value=0.01)
    k = st.slider("Aggregation (Vovk-Wang, number of 10-min windows)", 1, 18, 6)
    horizon_h = st.select_slider("Early-warning horizon (hours)", options=[24, 72, 168], value=24)

stream = load_parquet(f"results/{ds['key']}/anomaly_stream.parquet")
if stream is None:
    st.warning(f"Run `python experiments/metropt_anomaly.py --dataset {ds['key']}` first.")
    st.stop()
events = ds["events"]
times = pd.DatetimeIndex(stream["time"])
p = stream[f"{detector}_p_{mode}"].to_numpy()
agg = aggregate_pvalues(p, k, "mean2")
alarms = agg <= alpha
res = evaluate_alarms(times, alarms, events, horizon=pd.Timedelta(hours=horizon_h), normal_margin=pd.Timedelta(0))
normal = ~event_mask(times, events, before=pd.Timedelta(days=7), after=pd.Timedelta(days=2))
far = alarms[normal].mean()
sig = stream["feat_duty"].to_numpy() > 0.9

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reported failures detected", f"{res['n_detected']} / {res['n_events']}")
c2.metric("Alarm rate in normal periods", fmt_pct(far, 2), delta=f"target <= {alpha:.1%}", delta_color="off")
c3.metric("False-alarm episodes / 30 days", f"{res['false_episodes_per_30d']:.2f}")
c4.metric("'False' alarms with failure signature", fmt_pct(sig[normal & alarms].mean() if (normal & alarms).any() else np.nan),
          help="Share of alarm windows in 'normal' periods where the compressor loads > 90 % of the time, the signature "
               "of 99 % of the reported-failure windows: most of these are likely unreported episodes.")

t_min, t_max = times.min().to_pydatetime(), times.max().to_pydatetime()
rng = st.slider("Time range", min_value=t_min, max_value=t_max, value=(t_min, t_max), format="YYYY-MM-DD")
m = (times >= rng[0]) & (times <= rng[1])
tt = times[m]

fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                    subplot_titles=("Aggregated conformal p-value (log scale)", "Compressor loading fraction (duty)",
                                    "Reservoir pressure TP3 (bar)", "Oil temperature (deg C)"))
fig.add_trace(go.Scattergl(x=tt, y=np.maximum(agg[m], 1e-4), mode="lines", line=dict(width=1, color=COLORS["pred"]), name="p-value"), row=1, col=1)
fig.add_hline(y=alpha, line_dash="dash", line_color=COLORS["lower"], row=1, col=1)
fig.add_trace(go.Scattergl(x=tt[alarms[m]], y=np.maximum(agg[m][alarms[m]], 1e-4), mode="markers",
                           marker=dict(color=COLORS["alarm"], size=4), name="alarm"), row=1, col=1)
for r, col in [(2, "feat_duty"), (3, "feat_TP3_mean"), (4, "feat_Oil_temperature_mean")]:
    fig.add_trace(go.Scattergl(x=tt, y=stream[col].to_numpy()[m], mode="lines", line=dict(width=1, color="#374151"), showlegend=False), row=r, col=1)
for r in range(1, 5):
    shade_events(fig, events, rng[0], rng[1], row=r, col=1, label=(r == 1))
fig.update_yaxes(type="log", row=1, col=1)
fig.update_layout(height=900, margin=dict(t=40), legend=dict(orientation="h", y=1.04))
st.plotly_chart(fig, width="stretch")

st.subheader("Reported failures")
st.dataframe(pd.DataFrame([{"event": e["label"], "start": e["start"], "end": e["end"], "detected": e["detected"],
                            "first alarm": e["first_alarm"],
                            "lead time (h, + = before start)": None if e["lead_time_hours"] is None else round(e["lead_time_hours"], 1),
                            "alarm fraction during event": None if e["alarm_fraction_during_event"] is None else round(e["alarm_fraction_during_event"], 2)}
                           for e in res["events"]]), hide_index=True, width="stretch")
st.caption("Alarm rule: aggregated p-value = min(1, 2 x mean of the last k conformal p-values), valid under arbitrary "
           "dependence between windows (Vovk & Wang, 2020). Normal periods exclude [start - 7 days, end + 2 days] around reports.")

info = load_json(f"results/{ds['key']}/anomaly_evaluation.json")
if info and "unreported_signature_days" in info and info["unreported_signature_days"]:
    st.warning("Days outside the reported failures where the compressor ran > 90 % of the time for most of the day "
               f"(failure signature): {', '.join(info['unreported_signature_days'])}. The maintenance log is incomplete, "
               "so part of the 'false' alarms are probably real.")
