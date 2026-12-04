"""Shared loaders and helpers for the Streamlit app (cached)."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railcp.data.cmapss import SUBSETS, read_raw  # noqa: E402
from railcp.data.metropt import METROPT2_FAILURES, METROPT3_FAILURES  # noqa: E402

PRED = ROOT / "results/cmapss/predictions"
COLORS = {
    "truth": "#1f2937", "pred": "#2563eb", "band": "rgba(37, 99, 235, 0.18)", "lower": "#dc2626",
    "failure": "rgba(220, 38, 38, 0.15)", "alarm": "#f59e0b", "ok": "#16a34a",
}
METRO = {
    "MetroPT-3 (2020, UCI)": {"key": "metropt3", "events": METROPT3_FAILURES},
    "MetroPT2 (2022, Zenodo)": {"key": "metropt2", "events": METROPT2_FAILURES},
}


def page_header(title: str, subtitle: str) -> None:
    st.set_page_config(page_title=f"{title} - railcp", layout="wide")
    st.title(title)
    st.caption(subtitle)


@st.cache_data(show_spinner=False)
def available_subsets() -> list[str]:
    return [s for s in SUBSETS if (PRED / f"{s}_cal.parquet").exists() and (ROOT / "models/cmapss" / s / "config.json").exists()]


@st.cache_data(show_spinner=False)
def load_predictions(subset: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(PRED / f"{subset}_{split}.parquet")


@st.cache_resource(show_spinner="Loading trained models...")
def load_bundle(subset: str):
    from railcp.models.registry import load_bundle as _lb
    return _lb(ROOT / "models/cmapss" / subset)


@st.cache_data(show_spinner=False)
def load_raw_cmapss(subset: str):
    return read_raw(ROOT / "data/raw/cmapss", subset)


@st.cache_data(show_spinner=False)
def load_json(rel: str) -> dict | None:
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_parquet(rel: str) -> pd.DataFrame | None:
    p = ROOT / rel
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
    return df


@st.cache_resource(show_spinner=False)
def load_detector(dataset: str, key: str):
    p = ROOT / "models" / f"{dataset}_{key}_detector.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def shade_events(fig, events, t0=None, t1=None, row=None, col=None, label=True):
    """Shade reported failure windows on a plotly figure."""
    for ev in events:
        if t0 is not None and (ev.end < t0 or ev.start > t1):
            continue
        kw = dict(row=row, col=col) if row is not None else {}
        if label:  # annotation settings without a text make plotly draw its placeholder "new text"
            kw.update(annotation_text=ev.label, annotation_position="top left", annotation_font_size=10)
        fig.add_vrect(x0=ev.start, x1=ev.end, fillcolor=COLORS["failure"], line_width=0, layer="below", **kw)


def fmt_pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{digits}f} %"
