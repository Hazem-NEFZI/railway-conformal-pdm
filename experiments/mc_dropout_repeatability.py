"""How much do MC dropout intervals change from one run to the next?

MC dropout draws random dropout masks, so two runs on the same window give different
means and standard deviations.  This script repeats the MC dropout prediction
(30 passes, as in ``cmapss_train.py``) with 5 seeds on the last window of every
official test engine and reports

* the spread of sigma across seeds, per window (median and 90th percentile of max/min);
* the E1 coverage of the Gaussian 90 % interval for each seed.

The ensemble and the conformal methods are deterministic given the trained models.

Usage:  python experiments/mc_dropout_repeatability.py
Writes: results/cmapss/mc_dropout_repeatability.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railcp.data.cmapss import RUL_CAP, SUBSETS, read_raw  # noqa: E402
from railcp.models.registry import load_bundle  # noqa: E402
from railcp.models.rul_nets import predict_mc_dropout  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
Z90 = 1.6448536269514722  # standard normal 0.95 quantile


def main() -> None:
    torch.set_num_threads(4)
    out = {}
    for s in SUBSETS:
        if not (ROOT / "models/cmapss" / s).exists():
            continue
        bundle = load_bundle(ROOT / "models/cmapss" / s)
        _, test, _ = read_raw(ROOT / "data/raw/cmapss", s)
        w = bundle.windows(test, last_only=True)
        y = np.minimum(w.rul_true, RUL_CAP)
        sig, cov = [], []
        for seed in SEEDS:
            mu, sd, _ = predict_mc_dropout(bundle.members[0], w.X, n_samples=30, seed=seed)
            sig.append(sd)
            cov.append(float(np.mean(np.abs(y - mu) <= Z90 * sd)))
        sig = np.stack(sig)
        ratio = sig.max(0) / sig.min(0)
        out[s] = {"n_windows": int(len(y)), "seeds": SEEDS, "e1_coverage_by_seed": cov,
                  "sigma_ratio_max_over_min": {"median": float(np.median(ratio)), "q90": float(np.quantile(ratio, 0.9)),
                                                "max": float(ratio.max())},
                  "sigma_median_cycles": float(np.median(sig))}
        print(f"[{s}] E1 coverage by seed {[round(c, 3) for c in cov]}; sigma max/min per window: "
              f"median {np.median(ratio):.2f}, 90th pct {np.quantile(ratio, 0.9):.2f}, max {ratio.max():.1f}", flush=True)
    p = ROOT / "results/cmapss/mc_dropout_repeatability.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
