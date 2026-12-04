"""Unsupervised anomaly detectors producing nonconformity scores (higher = more anomalous).

All detectors are fitted on presumed-normal data only.  They are deliberately
standard: the contribution of this project is the conformal layer on top of
them, which turns any score into a p-value with false-alarm guarantees.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class MahalanobisDetector:
    """Squared Mahalanobis distance with Ledoit-Wolf shrinkage covariance.

    Also exposes per-feature contributions ``z_j * (Sigma^-1 z)_j`` that sum to
    the score -- a simple, exact explanation of each alarm.
    """

    name = "Mahalanobis (Ledoit-Wolf)"

    def fit(self, X: np.ndarray) -> "MahalanobisDetector":
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        self.cov = LedoitWolf().fit(Z)
        self.precision = self.cov.precision_
        return self

    def contributions(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X)
        return Z * (Z @ self.precision)

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.contributions(X).sum(axis=1)


class IsolationForestDetector:
    name = "Isolation Forest"

    def __init__(self, n_estimators: int = 300, seed: int = 0):
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self.scaler = StandardScaler().fit(X)
        self.model = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed).fit(self.scaler.transform(X))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(self.scaler.transform(X))


class _AE(nn.Module):
    def __init__(self, d: int, h: int = 16, z: int = 6):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, z))
        self.dec = nn.Sequential(nn.GELU(), nn.Linear(z, h), nn.GELU(), nn.Linear(h, d))

    def forward(self, x):
        return self.dec(self.enc(x))


class AutoencoderDetector:
    """Dense autoencoder; score = mean squared reconstruction error (standardised features)."""

    name = "Autoencoder"

    def __init__(self, epochs: int = 200, seed: int = 0, val_frac: float = 0.2, patience: int = 20):
        self.epochs, self.seed, self.val_frac, self.patience = epochs, seed, val_frac, patience

    def fit(self, X: np.ndarray) -> "AutoencoderDetector":
        torch.manual_seed(self.seed)
        self.scaler = StandardScaler().fit(X)
        Z = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        n_val = int(len(Z) * self.val_frac)          # chronological hold-out for early stopping
        Ztr, Zva = Z[:-n_val], Z[-n_val:]
        self.net = _AE(Z.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Ztr), generator=g)
            for i in range(0, len(Ztr), 256):
                b = Ztr[perm[i:i + 256]]
                opt.zero_grad()
                loss = ((self.net(b) - b) ** 2).mean()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(((self.net(Zva) - Zva) ** 2).mean())
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.val_loss = best
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        with torch.no_grad():
            return ((self.net(Z) - Z) ** 2).mean(dim=1).numpy()


DETECTORS = {
    "mahalanobis": MahalanobisDetector,
    "iforest": IsolationForestDetector,
    "autoencoder": AutoencoderDetector,
}
