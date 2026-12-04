"""Write small real-data sample files used by the app's "Test your data" page.

Every sample is an unmodified excerpt of the official raw files, so a user can
see the expected upload format and reproduce the app's output offline.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from railcp.data.cmapss import COLUMNS, read_raw
from railcp.data.metropt import ANALOG, DIGITAL, load_metropt3

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/samples"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # C-MAPSS: NASA test engines, written in the original whitespace format (26 columns, no header).
    for subset, units in [("FD001", [24, 31, 34, 35, 42]), ("FD004", [5, 17, 40])]:
        _, test, rul = read_raw(ROOT / "data/raw/cmapss", subset)
        sel = test[test["unit"].isin(units)][COLUMNS]
        name = f"cmapss_{subset}_test_engines_{'-'.join(map(str, units))}"
        sel.to_csv(OUT / f"{name}.txt", sep=" ", header=False, index=False, float_format="%.4f")
        # matching ground truth (one RUL per engine at its last cycle, NASA RUL_ format)
        r = pd.Series(rul, index=sorted(test["unit"].unique())).loc[units]
        r.to_csv(OUT / f"{name}_RUL.txt", header=False, index=False)
        print(subset, len(sel), "rows ->", name)

    # MetroPT-3: raw 10 s excerpts (timestamp + 15 signals).
    df = load_metropt3(ROOT / "data/raw/metropt3")
    for name, (a, b) in {
        "metropt3_air_leak_2020-04-16_to_2020-04-19": ("2020-04-16", "2020-04-19 06:00"),
        "metropt3_air_leak_2020-07-13_to_2020-07-16": ("2020-07-13", "2020-07-16"),
        "metropt3_normal_2020-08-03_to_2020-08-06": ("2020-08-03", "2020-08-06"),
    }.items():
        ex = df.loc[a:b, ANALOG + DIGITAL]
        ex.index.name = "timestamp"
        ex.to_csv(OUT / f"{name}.csv", float_format="%.4f")
        print(name, len(ex), "rows")


if __name__ == "__main__":
    main()
