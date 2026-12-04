"""Test Your Data: run the trained models + conformal layer on an uploaded file (or a real-data sample)."""

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import COLORS, ROOT, available_subsets, fmt_pct, load_bundle, load_detector, load_predictions, page_header, shade_events
from railcp.conformal import conformal_pvalues
from railcp.conformal.anomaly import aggregate_pvalues, alarm_events
from railcp.data.cmapss import COLUMNS, SENSORS
from railcp.data.metropt import ANALOG, DIGITAL, FEATURES, METROPT3_FAILURES, window_features
from railcp.rul_uq import TWO_SIDED_METHODS, lower_bound_methods, two_sided_methods

page_header("Test Your Data", "Upload a run-to-failure trajectory or an APU recording and get calibrated predictions")
SAMPLES = ROOT / "data/samples"

tab_rul, tab_apu = st.tabs(["Engine trajectory (C-MAPSS format)", "Air production unit recording (MetroPT format)"])


def sample_picker(pattern: str, key: str):
    files = sorted(p for p in SAMPLES.glob(pattern) if not p.name.endswith("_RUL.txt"))
    if not files:
        return None
    choice = st.selectbox("...or use a real-data sample", ["(none)"] + [p.name for p in files], key=key)
    return None if choice == "(none)" else SAMPLES / choice


# --------------------------------------------------------------------------------------------- RUL
with tab_rul:
    st.markdown(
        "Format: whitespace-separated text, **26 columns, no header**, exactly as NASA distributes C-MAPSS: "
        "`unit cycle setting1 setting2 setting3 s1 ... s21`, one row per cycle. Several engines per file are allowed. "
        "Optionally add a ground-truth file with one RUL value per engine (NASA `RUL_FDxxx.txt` format) to score the output.")
    subsets = available_subsets()
    if not subsets:
        st.warning("No trained models yet.")
    else:
        up = st.file_uploader("Trajectory file (.txt / .csv)", type=["txt", "csv"], key="rul_up")
        up_rul = st.file_uploader("Optional ground-truth RUL file", type=["txt", "csv"], key="rul_truth")
        sample = sample_picker("cmapss_*.txt", "rul_sample")
        guess = sample.name.split("_")[1] if sample is not None and up is None else None
        c1, c2, c3 = st.columns(3)
        subset = c1.selectbox("Model (training fleet)", subsets, index=subsets.index(guess) if guess in subsets else 0,
                              help="FD001/FD003 models: one operating condition. FD002/FD004: six conditions.")
        alpha = c2.select_slider("Miscoverage alpha", options=[0.05, 0.1, 0.2], value=0.1, key="rul_alpha")
        method = c3.selectbox("Interval method", TWO_SIDED_METHODS, index=TWO_SIDED_METHODS.index("Unit-level normalized CP"))
        raw, truth = None, None
        try:
            if up is not None:
                raw = pd.read_csv(io.BytesIO(up.getvalue()), sep=r"[\s,;]+", header=None, engine="python")
                if up_rul is not None:
                    truth = pd.read_csv(io.BytesIO(up_rul.getvalue()), header=None, sep=r"\s+", engine="python")[0].to_numpy()
            elif sample is not None:
                raw = pd.read_csv(sample, sep=r"\s+", header=None, engine="python")
                tp = sample.with_name(sample.stem + "_RUL.txt")
                truth = pd.read_csv(tp, header=None)[0].to_numpy() if tp.exists() else None
                if guess != subset:
                    st.info(f"This sample comes from {guess}; the {subset} model was trained on another fleet "
                            "(a distribution-shift test).")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not parse the file: {e}")
        if raw is not None:
            raw = raw.dropna(axis=1, how="all")
            if raw.shape[1] != len(COLUMNS):
                st.error(f"Expected {len(COLUMNS)} columns, got {raw.shape[1]}.")
            else:
                raw.columns = COLUMNS
                raw = raw.sort_values(["unit", "cycle"]).reset_index(drop=True)
                units = sorted(raw["unit"].unique())
                raw["rul"] = np.nan
                if truth is not None:
                    if len(truth) != len(units):
                        st.warning(f"Ground truth has {len(truth)} values for {len(units)} engines; ignoring it.")
                    else:
                        last = raw.groupby("unit")["cycle"].transform("max")
                        raw["rul"] = raw["unit"].map(dict(zip(units, truth))) + (last - raw["cycle"])
                bundle = load_bundle(subset)
                with st.spinner(f"Running the {subset} ensemble on {len(units)} engine(s)..."):
                    w = bundle.windows(raw)
                    pred = bundle.predict(w.X, mc_samples=30)
                # out-of-distribution check on the standardized sensor channels (training engines: < 0.01 % beyond 5 sigma)
                z_out = float(np.mean(np.abs(w.X[:, :, :len(SENSORS)]) > 5))
                if z_out > 0.10:
                    st.error(f"Out of distribution: {z_out:.0%} of the standardized sensor values are beyond 5 sigma of the "
                             f"{subset} training fleet (usually a different operating regime, e.g. multi-condition data on a "
                             "single-condition model). The predictions below are meaningless; choose a matching model.")
                elif z_out > 0.005:
                    st.warning(f"Distribution shift: {z_out:.1%} of the standardized sensor values are beyond 5 sigma of the "
                               f"{subset} training fleet. The coverage guarantee assumes exchangeable engines and may not hold.")
                pred.insert(0, "unit", w.unit)
                pred.insert(1, "cycle", w.cycle)
                pred.insert(2, "y", w.y)
                pred.insert(3, "rul_true", w.rul_true)
                cal = load_predictions(subset, "cal")
                lo, hi = two_sided_methods(cal, pred, alpha)[method]
                lb = lower_bound_methods(cal, pred, alpha)[method]
                pred["lower"], pred["upper"], pred["lower_bound"] = lo, hi, lb

                lastrows = pred.groupby("unit").tail(1)
                summary = pd.DataFrame({
                    "engine": lastrows.unit, "cycles observed": lastrows.cycle,
                    "predicted RUL": lastrows.ens_mu.round(1),
                    f"{1 - alpha:.0%} interval (capped RUL)": [f"[{max(a, 0):.0f}, {b:.0f}]" for a, b in zip(lastrows.lower, lastrows.upper)],
                    f"{1 - alpha:.0%} lower bound (cycles)": np.maximum(lastrows.lower_bound, 0).round(0),
                    "service before cycle": (lastrows.cycle + np.maximum(lastrows.lower_bound, 0)).astype(int),
                })
                if truth is not None and np.isfinite(lastrows.rul_true).all():
                    summary["true RUL"] = lastrows.rul_true.astype(int).to_numpy()
                    summary["interval covers truth"] = ((lastrows.y >= lastrows.lower) & (lastrows.y <= lastrows.upper)).to_numpy()
                    summary["bound is safe"] = (lastrows.rul_true >= lastrows.lower_bound).to_numpy()
                st.dataframe(summary, hide_index=True, width="stretch")
                u = st.selectbox("Engine to plot", units, key="rul_unit")
                p = pred[pred.unit == u]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=p.cycle, y=p.upper, line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=p.cycle, y=p.lower, fill="tonexty", fillcolor=COLORS["band"], line=dict(width=0), name=method))
                fig.add_trace(go.Scatter(x=p.cycle, y=p.ens_mu, name="predicted RUL", line=dict(color=COLORS["pred"])))
                fig.add_trace(go.Scatter(x=p.cycle, y=p.lower_bound, name="lower bound", line=dict(color=COLORS["lower"], dash="dot")))
                if np.isfinite(p.y).all():
                    fig.add_trace(go.Scatter(x=p.cycle, y=p.y, name="true RUL (capped)", line=dict(color=COLORS["truth"], dash="dash")))
                fig.update_layout(height=420, xaxis_title="cycle", yaxis_title="RUL (cycles)", margin=dict(t=20))
                st.plotly_chart(fig, width="stretch")
                out = pred[["unit", "cycle", "ens_mu", "ens_sigma", "lower", "upper", "lower_bound", "rul_true"]]
                st.download_button("Download predictions (CSV)", out.to_csv(index=False), file_name="rul_predictions.csv")
                st.caption("Guarantee: if your engines are exchangeable with the training fleet's held-out engines, each "
                           "interval / bound covers the truth with probability >= 1 - alpha. Data from another fleet or "
                           "condition (shift) voids the guarantee; the coverage check above tells you how far off it is.")

# --------------------------------------------------------------------------------------------- APU
with tab_apu:
    st.markdown(
        "Format: CSV with a `timestamp` column and the 15 MetroPT signals "
        f"`{', '.join(ANALOG + DIGITAL)}` (any constant sampling period, e.g. 1 s or 10 s). "
        "The file is cut into 10-minute windows, scored by a detector trained on healthy data, converted to conformal "
        "p-values against the detector's calibration month, aggregated over 1 h and thresholded.")
    c1, c2, c3, c4 = st.columns(4)
    ref = c1.selectbox("Reference fleet (trained detector)", ["metropt3", "metropt2"],
                       format_func={"metropt3": "MetroPT-3 (2020)", "metropt2": "MetroPT2 (2022)"}.get)
    det_key = c2.selectbox("Detector", ["mahalanobis", "autoencoder", "iforest"])
    a_alpha = c3.select_slider("alpha", options=[0.001, 0.005, 0.01, 0.05], value=0.01, key="apu_alpha")
    k = c4.slider("Aggregation k (windows)", 1, 18, 6)
    up = st.file_uploader("APU recording (.csv)", type=["csv"], key="apu_up")
    sample = sample_picker("metropt*.csv", "apu_sample")
    df = None
    try:
        if up is not None:
            df = pd.read_csv(io.BytesIO(up.getvalue()))
        elif sample is not None:
            df = pd.read_csv(sample)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not parse the file: {e}")
    if df is not None:
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        missing = [c for c in ["timestamp"] + ANALOG + DIGITAL if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp").sort_index()[ANALOG + DIGITAL].astype("float64")
            feats = window_features(df)
            det = load_detector(ref, det_key)
            if det is None:
                st.error("Detector not found; run experiments/metropt_anomaly.py.")
            elif len(feats) == 0:
                st.error("No complete 10-minute window in the file.")
            else:
                X = feats[det["features"]].to_numpy()
                s = det["detector"].score(X)
                p = conformal_pvalues(det["cal_scores"], s)
                agg = aggregate_pvalues(p, k, "mean2")
                alarms = agg <= a_alpha
                ep = alarm_events(feats.index, alarms, merge_gap=pd.Timedelta(hours=2))
                c1, c2, c3 = st.columns(3)
                c1.metric("10-min windows", f"{len(feats):,}")
                c2.metric("Alarm windows", f"{alarms.sum()} ({fmt_pct(alarms.mean())})")
                c3.metric("Alarm episodes", len(ep))
                if len(ep):
                    st.error("Alarm episodes: " + "; ".join(f"{a:%Y-%m-%d %H:%M} -> {b:%Y-%m-%d %H:%M}" for a, b in ep))
                else:
                    st.success(f"No alarm at level {a_alpha}: the recording is consistent with the healthy calibration data.")
                fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                                    subplot_titles=("Aggregated conformal p-value", "Compressor loading fraction (duty)",
                                                    "Reservoir pressure TP3 (bar)"))
                fig.add_trace(go.Scatter(x=feats.index, y=np.maximum(agg, 1e-4), line=dict(color=COLORS["pred"]), name="p-value"), row=1, col=1)
                fig.add_trace(go.Scatter(x=feats.index[alarms], y=np.maximum(agg[alarms], 1e-4), mode="markers",
                                         marker=dict(color=COLORS["alarm"], size=5), name="alarm"), row=1, col=1)
                fig.add_hline(y=a_alpha, line_dash="dash", line_color=COLORS["lower"], row=1, col=1)
                fig.add_trace(go.Scatter(x=feats.index, y=feats["duty"], line=dict(color="#374151"), showlegend=False), row=2, col=1)
                fig.add_trace(go.Scatter(x=feats.index, y=feats["TP3_mean"], line=dict(color="#374151"), showlegend=False), row=3, col=1)
                fig.update_yaxes(type="log", row=1, col=1)
                if feats.index.min().year == 2020:  # MetroPT-3 period: show the operator's reports
                    for r in range(1, 4):
                        shade_events(fig, METROPT3_FAILURES, feats.index.min(), feats.index.max(), row=r, col=1, label=(r == 1))
                fig.update_layout(height=700, margin=dict(t=40))
                st.plotly_chart(fig, width="stretch")
                if det_key == "mahalanobis" and alarms.any():
                    contrib = pd.DataFrame(det["detector"].contributions(X[alarms]), columns=det["features"]).mean()
                    top = contrib.sort_values(ascending=False).head(6)
                    st.markdown("**Why the alarms? Mean contribution of each feature to the Mahalanobis score on alarm windows**")
                    st.plotly_chart(go.Figure(go.Bar(x=top.values, y=top.index, orientation="h")).update_layout(
                        height=260, margin=dict(t=10), yaxis_autorange="reversed"), width="stretch")
                out = feats.assign(score=s, p_value=p, p_aggregated=agg, alarm=alarms)
                st.download_button("Download window scores (CSV)", out.to_csv(), file_name="apu_scores.csv")
