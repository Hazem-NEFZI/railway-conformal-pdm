"""MetroPT-3 and MetroPT2: air production unit (APU) of Metro do Porto trains.

Real operational data with failure reports from the operator.

* MetroPT-3 (UCI id 791, DOI 10.24432/C5VW3R, CC BY 4.0): Feb-Aug 2020, 10 s sampling,
  15 signals, 1,516,948 rows.  Davari et al. (2021), DSAA.
* MetroPT2 (Zenodo 7766691, DOI 10.5281/zenodo.7766691, CC BY 4.0): Apr-Jul 2022,
  1 Hz, 7,116,940 rows (+ flowmeter and GPS).  Veloso et al. (2022), Scientific Data.

Physics used for feature engineering (verified on the data, see DATA.md):
``COMP == 0`` means the compressor is *loading* (motor current ~5.6 A, TP2 and
DV_pressure high, H1 low).  An air leak makes the reservoir pressure drop
faster, so the compressor loads more often and for longer, the oil heats up,
and in severe cases the compressor runs continuously.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..conformal.anomaly import FailureEvent

ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]

# Failure reports exactly as published on the UCI page (accessed 2026-12-04).  The UCI
# table numbers the first two rows "#1" and the second report says "Maintenance on
# 30Apr" although the event is in May; we keep the official timestamps unchanged.
METROPT3_FAILURES = [
    FailureEvent(pd.Timestamp("2020-04-18 00:00"), pd.Timestamp("2020-04-18 23:59"), "Air leak #1"),
    FailureEvent(pd.Timestamp("2020-05-29 23:30"), pd.Timestamp("2020-05-30 06:00"), "Air leak #2"),
    FailureEvent(pd.Timestamp("2020-06-05 10:00"), pd.Timestamp("2020-06-07 14:30"), "Air leak #3"),
    FailureEvent(pd.Timestamp("2020-07-15 14:30"), pd.Timestamp("2020-07-15 19:00"), "Air leak #4"),
]

# Failure reports as published in the Zenodo record of MetroPT2.
METROPT2_FAILURES = [
    FailureEvent(pd.Timestamp("2022-06-04 10:19:24.300"), pd.Timestamp("2022-06-04 14:22:39.188"), "Air leak"),
    FailureEvent(pd.Timestamp("2022-07-11 10:10:18.948"), pd.Timestamp("2022-07-14 10:22:08.046"), "Oil leak"),
]

FEATURES = [
    "duty", "load_starts", "TP3_mean", "TP3_min", "TP3_std", "Reservoirs_mean", "TP2_mean", "H1_mean",
    "DV_pressure_mean", "Motor_current_mean", "Motor_current_max", "Oil_temperature_mean",
    "Oil_temperature_std", "DV_eletric_mean", "Towers_mean", "MPG_mean", "LPS_mean",
    "Pressure_switch_mean", "Oil_level_mean", "Caudal_impulses_mean",
]


def load_metropt3(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    pq = root / "metropt3.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    df = pd.read_csv(root / "MetroPT3(AirCompressor).csv", parse_dates=["timestamp"])
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")]).set_index("timestamp").sort_index()
    df.to_parquet(pq)
    return df


def load_metropt2(root: str | Path) -> pd.DataFrame:
    """Load MetroPT2 (1 Hz, 1.2 GB CSV); cached as parquet with float32 signals."""
    root = Path(root)
    pq = root / "metropt2.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    cols = ["timestamp"] + ANALOG + DIGITAL
    dtypes = {c: "float32" for c in ANALOG + DIGITAL}
    df = pd.read_csv(root / "MetroPT2.csv", usecols=cols, dtype=dtypes, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    df.to_parquet(pq)
    return df


def window_features(df: pd.DataFrame, freq: str = "10min", sample_period: str | None = None,
                    min_fill: float = 0.5) -> pd.DataFrame:
    """Physically motivated features per window of length ``freq``.

    Windows with less than ``min_fill`` of the expected number of samples
    (data gaps, train out of service) are dropped.
    """
    if sample_period is None:
        sample_period = pd.Series(df.index).diff().median()
    expected = pd.Timedelta(freq) / pd.Timedelta(sample_period)
    comp = df["COMP"].round()
    loading = 1.0 - comp
    starts = ((comp.shift(1) == 1) & (comp == 0)).astype(float)
    g = df.resample(freq)
    out = pd.DataFrame({
        "n": g["TP3"].count(),
        "duty": loading.resample(freq).mean(),
        "load_starts": starts.resample(freq).sum(),
        "TP3_mean": g["TP3"].mean(),
        "TP3_min": g["TP3"].min(),
        "TP3_std": g["TP3"].std(),
        "Reservoirs_mean": g["Reservoirs"].mean(),
        "TP2_mean": g["TP2"].mean(),
        "H1_mean": g["H1"].mean(),
        "DV_pressure_mean": g["DV_pressure"].mean(),
        "Motor_current_mean": g["Motor_current"].mean(),
        "Motor_current_max": g["Motor_current"].max(),
        "Oil_temperature_mean": g["Oil_temperature"].mean(),
        "Oil_temperature_std": g["Oil_temperature"].std(),
    })
    for c in ["DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]:
        out[f"{c}_mean"] = g[c].mean()
    out = out[out["n"] >= min_fill * expected].drop(columns="n")
    return out.astype("float64").fillna(0.0)


def event_mask(index: pd.DatetimeIndex, events, before: pd.Timedelta = pd.Timedelta(0),
               after: pd.Timedelta = pd.Timedelta(0)) -> np.ndarray:
    m = np.zeros(len(index), dtype=bool)
    for ev in events:
        m |= (index >= ev.start - before) & (index <= ev.end + after)
    return m
