"""NASA C-MAPSS turbofan degradation benchmark (Saxena et al., 2008).

Standard preprocessing used throughout the RUL literature:

* 14 informative sensors (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21);
  the others are constant within an operating condition.
* Piecewise-linear RUL target capped at ``RUL_CAP = 125`` cycles.
* FD002 / FD004 have six operating conditions: they are identified with
  k-means on the three operational settings and sensors are z-scored per
  condition (statistics from the model-training units only, no leakage).
* Causal exponential smoothing (span ``SMOOTH_SPAN``) of the normalised sensors.
* Sliding windows of ``WINDOW`` cycles; trajectories shorter than the window
  are front-padded with their first observation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SENSORS = [f"s{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
COLUMNS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
RUL_CAP = 125
WINDOW = 50
SMOOTH_SPAN = 5
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


def read_raw(root: str | Path, subset: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Read ``train_FDxxx``, ``test_FDxxx`` and ``RUL_FDxxx`` exactly as distributed by NASA."""
    root = Path(root)
    read = lambda f: pd.read_csv(root / f, sep=r"\s+", header=None, names=COLUMNS, engine="python")
    train = read(f"train_{subset}.txt")
    test = read(f"test_{subset}.txt")
    rul = pd.read_csv(root / f"RUL_{subset}.txt", sep=r"\s+", header=None, engine="python")[0].to_numpy()
    if test["unit"].nunique() != rul.size:
        raise ValueError(f"{subset}: {test['unit'].nunique()} test units but {rul.size} RUL values")
    train = train.copy()
    train["rul"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    test = test.copy()
    last = test.groupby("unit")["cycle"].transform("max")
    rul_map = dict(zip(sorted(test["unit"].unique()), rul))
    test["rul"] = test["unit"].map(rul_map) + (last - test["cycle"])
    return train, test, rul


@dataclass
class CMAPSSPreprocessor:
    """Fit on model-training units only; transform any split."""

    n_conditions: int = 1
    kmeans: KMeans | None = None
    stats: dict = field(default_factory=dict)

    def _condition(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_conditions == 1:
            return np.zeros(len(df), dtype=int)
        return self.kmeans.predict(df[["set1", "set2", "set3"]].to_numpy())

    def fit(self, df: pd.DataFrame) -> "CMAPSSPreprocessor":
        if self.n_conditions > 1:
            self.kmeans = KMeans(self.n_conditions, n_init=10, random_state=0).fit(df[["set1", "set2", "set3"]].to_numpy())
        cond = self._condition(df)
        for c in range(self.n_conditions):
            x = df.loc[cond == c, SENSORS]
            self.stats[c] = (x.mean().to_numpy(), x.std().replace(0, 1).to_numpy())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["unit", "cycle", "rul"]].copy()
        cond = self._condition(df)
        x = df[SENSORS].to_numpy(dtype=float)
        z = np.empty_like(x)
        for c in range(self.n_conditions):
            m, s = self.stats[c]
            z[cond == c] = (x[cond == c] - m) / s
        out[SENSORS] = z
        if self.n_conditions > 1:
            for c in range(self.n_conditions):
                out[f"cond{c}"] = (cond == c).astype(float)
        out["condition"] = cond
        return out


def ewm_smooth(df: pd.DataFrame, span: int = 5) -> pd.DataFrame:
    """Causal exponential smoothing of the sensors within each unit (past values only)."""
    if span <= 1:
        return df
    df = df.copy()
    df[SENSORS] = df.groupby("unit", sort=False)[SENSORS].transform(lambda x: x.ewm(span=span, adjust=False).mean())
    return df


def feature_columns(n_conditions: int) -> list[str]:
    return SENSORS + ([f"cond{c}" for c in range(n_conditions)] if n_conditions > 1 else [])


@dataclass
class Windows:
    X: np.ndarray        # (n, window, features), float32
    y: np.ndarray        # capped RUL at window end
    rul_true: np.ndarray  # uncapped RUL at window end
    unit: np.ndarray
    cycle: np.ndarray    # cycle index at window end


def make_windows(df: pd.DataFrame, features: list[str], window: int = WINDOW, last_only: bool = False,
                 rul_cap: int = RUL_CAP) -> Windows:
    Xs, ys, rs, us, cs = [], [], [], [], []
    for unit, g in df.groupby("unit", sort=True):
        x = g[features].to_numpy(dtype=np.float32)
        r = g["rul"].to_numpy(dtype=float)
        c = g["cycle"].to_numpy()
        if len(x) < window:
            pad = np.repeat(x[:1], window - len(x), axis=0)
            xp = np.concatenate([pad, x])
            offset = window - len(x)
        else:
            xp, offset = x, 0
        ends = [len(x) - 1] if last_only else range(len(x))
        for e in ends:
            pe = e + offset  # end index in padded array
            if pe + 1 < window:  # early cycles: pad with first observation
                w = np.concatenate([np.repeat(xp[:1], window - pe - 1, axis=0), xp[: pe + 1]])
            else:
                w = xp[pe + 1 - window: pe + 1]
            Xs.append(w)
            rs.append(r[e])
            us.append(unit)
            cs.append(c[e])
    rul_true = np.asarray(rs, dtype=float)
    return Windows(np.stack(Xs).astype(np.float32), np.minimum(rul_true, rul_cap), rul_true,
                   np.asarray(us), np.asarray(cs))


def split_units(units: np.ndarray, fractions=(0.6, 0.1, 0.3), seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random unit-level split into model-train / early-stopping validation / calibration."""
    rng = np.random.default_rng(seed)
    u = rng.permutation(np.unique(units))
    n_tr = int(round(fractions[0] * u.size))
    n_va = int(round(fractions[1] * u.size))
    return np.sort(u[:n_tr]), np.sort(u[n_tr:n_tr + n_va]), np.sort(u[n_tr + n_va:])
