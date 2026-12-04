"""Save / load trained C-MAPSS model bundles (used by experiments and the app)."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.cmapss import CMAPSSPreprocessor, ewm_smooth, make_windows, Windows
from .rul_nets import RULNet, ensemble_gauss, predict_gauss, predict_mc_dropout, predict_quantiles

QUANTILES = [0.025, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.975]


@dataclass
class RULBundle:
    subset: str
    config: dict
    preprocessor: CMAPSSPreprocessor
    members: list[RULNet]
    qnet: RULNet

    @property
    def features(self) -> list[str]:
        return self.config["features"]

    def windows(self, raw: pd.DataFrame, last_only: bool = False) -> Windows:
        df = ewm_smooth(self.preprocessor.transform(raw), self.config["smooth_span"])
        return make_windows(df, self.features, window=self.config["window"], last_only=last_only,
                            rul_cap=self.config["rul_cap"])

    def predict(self, X: np.ndarray, mc_samples: int = 30) -> pd.DataFrame:
        """All model outputs needed by the conformal layer, one row per window."""
        out = {}
        member_preds = [predict_gauss(m, X) for m in self.members]
        for k, (mu, sd) in enumerate(member_preds):
            out[f"mu_{k}"], out[f"sigma_{k}"] = mu, sd
        mean, sd_tot, sd_epi = ensemble_gauss(member_preds)
        out["ens_mu"], out["ens_sigma"], out["ens_sigma_epi"] = mean, sd_tot, sd_epi
        mc_mu, mc_sd, mc_epi = predict_mc_dropout(self.members[0], X, n_samples=mc_samples)
        out["mc_mu"], out["mc_sigma"], out["mc_sigma_epi"] = mc_mu, mc_sd, mc_epi
        q = predict_quantiles(self.qnet, X)
        for j, tau in enumerate(self.config["quantiles"]):
            out[f"q_{tau}"] = q[:, j]
        return pd.DataFrame(out)


def save_bundle(path: str | Path, bundle: RULBundle) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(bundle.config, indent=2))
    with open(path / "preprocessor.pkl", "wb") as f:
        pickle.dump(bundle.preprocessor, f)
    for k, m in enumerate(bundle.members):
        torch.save(m.state_dict(), path / f"member_{k}.pt")
    torch.save(bundle.qnet.state_dict(), path / "qnet.pt")


def load_bundle(path: str | Path) -> RULBundle:
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    with open(path / "preprocessor.pkl", "rb") as f:
        pp = pickle.load(f)
    nf = len(cfg["features"])
    members = []
    for k in range(cfg["n_members"]):
        m = RULNet(nf, head="gauss", **cfg["net"])
        m.load_state_dict(torch.load(path / f"member_{k}.pt", map_location="cpu", weights_only=True))
        m.eval()
        members.append(m)
    q = RULNet(nf, head="quantile", quantiles=cfg["quantiles"], **cfg["net"])
    q.load_state_dict(torch.load(path / "qnet.pt", map_location="cpu", weights_only=True))
    q.eval()
    return RULBundle(cfg["subset"], cfg, pp, members, q)
