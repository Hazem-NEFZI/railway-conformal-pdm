"""Neural RUL regressors with uncertainty heads (PyTorch).

``RULNet`` is a dilated residual 1-D CNN over a window of sensor readings
followed by an MLP head.  Two heads are available:

* ``gauss``    -- heteroscedastic Gaussian head ``(mu, log sigma^2)``.  Trained
                  with ``MSE(mu) + NLL(y; stopgrad(mu), sigma^2)`` so that the
                  mean stays MSE-optimal while sigma learns the residual scale
                  (avoids the known pathologies of joint NLL training, cf.
                  Seitzer et al., 2022).
* ``quantile`` -- monotone multi-quantile head trained with the pinball loss
                  (non-crossing by construction: q_1 + cumsum(softplus(.))).

Dropout layers make the network usable for MC dropout (Gal & Ghahramani, 2016).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(channels)
        self.norm2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class RULNet(nn.Module):
    def __init__(self, n_features: int, head: str = "gauss", quantiles: Optional[Sequence[float]] = None,
                 channels: int = 64, dilations: Sequence[int] = (1, 2, 4), dropout: float = 0.2,
                 hidden: int = 128, var_detach: bool = True):
        super().__init__()
        self.var_detach = var_detach
        if head not in ("gauss", "quantile"):
            raise ValueError(head)
        self.head_type = head
        self.quantiles = list(quantiles) if quantiles is not None else None
        self.inp = nn.Conv1d(n_features, channels, 5, padding=2)
        self.blocks = nn.ModuleList([ResBlock(channels, d, dropout) for d in dilations])
        self.mlp = nn.Sequential(
            nn.Linear(2 * channels, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
        )
        n_out = 1 if head == "gauss" else len(self.quantiles)
        self.out = nn.Linear(hidden // 2, n_out)
        # variance head; with var_detach the trunk is shaped by the MSE loss only
        self.var_out = nn.Linear(hidden // 2, 1) if head == "gauss" else None

    def embed(self, x):  # x: (batch, window, features) -> penultimate features z
        h = F.gelu(self.inp(x.transpose(1, 2)))
        for b in self.blocks:
            h = b(h)
        h = torch.cat([h.mean(dim=2), h[:, :, -1]], dim=1)
        return self.mlp(h)

    def forward(self, x):  # x: (batch, window, features)
        z = self.embed(x)
        o = self.out(z)
        if self.head_type == "gauss":
            mu = o[:, 0]
            logvar = self.var_out(z.detach() if self.var_detach else z)[:, 0].clamp(-12.0, 6.0)
            return mu, logvar
        first = o[:, :1]
        inc = F.softplus(o[:, 1:])
        return torch.cat([first, first + torch.cumsum(inc, dim=1)], dim=1)


def gauss_loss(mu, logvar, y):
    mse = F.mse_loss(mu, y)
    nll = 0.5 * (logvar + (y - mu.detach()) ** 2 * torch.exp(-logvar)).mean()
    return mse + nll


def pinball_loss(q, y, quantiles):
    tau = torch.as_tensor(quantiles, dtype=q.dtype, device=q.device).unsqueeze(0)
    d = y.unsqueeze(1) - q
    return torch.maximum(tau * d, (tau - 1) * d).mean()


@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 12
    seed: int = 0
    y_scale: float = 125.0
    verbose: bool = False


def train_rul_net(model: RULNet, X_tr, y_tr, X_va, y_va, cfg: TrainConfig) -> tuple[RULNet, dict]:
    """Train with AdamW + cosine schedule, early stopping on validation loss."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    Xt = torch.from_numpy(np.asarray(X_tr, np.float32))
    yt = torch.from_numpy(np.asarray(y_tr, np.float32) / cfg.y_scale)
    Xv = torch.from_numpy(np.asarray(X_va, np.float32))
    yv = torch.from_numpy(np.asarray(y_va, np.float32) / cfg.y_scale)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    g = torch.Generator().manual_seed(cfg.seed)

    def loss_fn(out, y):
        if model.head_type == "gauss":
            return gauss_loss(out[0], out[1], y)
        return pinball_loss(out, y, model.quantiles)

    def val_metric():
        model.eval()
        with torch.no_grad():
            out = batched_forward(model, Xv)
            if model.head_type == "gauss":
                return float(torch.sqrt(F.mse_loss(out[0], yv))) * cfg.y_scale
            return float(pinball_loss(out, yv, model.quantiles)) * cfg.y_scale

    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if idx.numel() < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * idx.numel()
        sched.step()
        v = val_metric()
        hist.append({"epoch": ep, "train_loss": tot / len(Xt), "val": v})
        if cfg.verbose:
            print(f"ep {ep:3d} train {tot / len(Xt):.4f} val {v:.3f}")
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val": best, "epochs_run": len(hist), "seconds": time.time() - t0, "history": hist}


def fit_variance_head(model: RULNet, X_tr, y_tr, X_va, y_va, y_scale: float = 125.0, lr: float = 1e-2,
                      max_steps: int = 5000, patience: int = 200, seed: int = 0) -> dict:
    """Fit the variance head of a trained Gaussian ``RULNet`` to convergence.

    With ``var_detach`` the trunk and the mean are trained by the MSE term only, so
    the variance head is a linear model of the frozen features ``z``:
    ``log sigma^2 = w.z + b``.  Its Gaussian NLL, given the residuals of the frozen
    mean, is convex in ``(w, b)``.  Early stopping on the mean RMSE (which
    selects the trunk) halts training long before this head converges, so it is
    fitted here in a second stage: full-batch Adam from ``w = 0`` and ``b = log``
    of the mean squared training residual, early-stopped on the validation NLL.
    The trunk and the mean are unchanged.
    """
    if model.head_type != "gauss":
        raise ValueError("variance head only exists for the gauss head")
    torch.manual_seed(seed)
    model.eval()

    def feats(X, y):
        Xt = torch.from_numpy(np.asarray(X, np.float32))
        with torch.no_grad():
            z = torch.cat([model.embed(Xt[i:i + 4096]) for i in range(0, len(Xt), 4096)])
            mu = model.out(z)[:, 0]
        r2 = (torch.from_numpy(np.asarray(y, np.float32) / y_scale) - mu) ** 2
        return z, r2

    z_tr, r2_tr = feats(X_tr, y_tr)
    z_va, r2_va = feats(X_va, y_va)
    head = model.var_out
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(float(torch.log(r2_tr.mean())))
    for p in model.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(), lr=lr)

    def nll(z, r2):
        lv = head(z)[:, 0].clamp(-12.0, 6.0)
        return 0.5 * (lv + r2 * torch.exp(-lv)).mean()

    with torch.no_grad():
        best, init_val = float(nll(z_va, r2_va)), float(nll(z_va, r2_va))
    best_state, bad, step = copy.deepcopy(head.state_dict()), 0, 0
    for step in range(max_steps):
        opt.zero_grad()
        loss = nll(z_tr, r2_tr)
        loss.backward()
        opt.step()
        with torch.no_grad():
            v = float(nll(z_va, r2_va))
        if v < best - 1e-6:
            best, best_state, bad = v, copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    for p in model.parameters():
        p.requires_grad_(True)
    model.eval()
    with torch.no_grad():
        sd_va = torch.exp(0.5 * head(z_va)[:, 0].clamp(-12.0, 6.0))
        z90 = float((r2_va.sqrt() <= 1.6449 * sd_va).float().mean())
    return {"val_nll_init": init_val, "val_nll": best, "train_nll": float(nll(z_tr, r2_tr).detach()), "steps": step + 1,
            "val_coverage_gauss90": z90, "val_mean_sigma_cycles": float(sd_va.mean()) * y_scale}


def batched_forward(model: RULNet, X: torch.Tensor, batch: int = 4096):
    outs = [model(X[i:i + batch]) for i in range(0, len(X), batch)]
    if isinstance(outs[0], tuple):
        return tuple(torch.cat([o[k] for o in outs]) for k in range(len(outs[0])))
    return torch.cat(outs)


@torch.no_grad()
def predict_gauss(model: RULNet, X, y_scale: float = 125.0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic forward pass: (mu, sigma) in cycles."""
    model.eval()
    mu, logvar = batched_forward(model, torch.from_numpy(np.asarray(X, np.float32)))
    return mu.numpy() * y_scale, np.exp(0.5 * logvar.numpy()) * y_scale


@torch.no_grad()
def predict_quantiles(model: RULNet, X, y_scale: float = 125.0) -> np.ndarray:
    model.eval()
    return batched_forward(model, torch.from_numpy(np.asarray(X, np.float32))).numpy() * y_scale


@torch.no_grad()
def predict_mc_dropout(model: RULNet, X, n_samples: int = 30, y_scale: float = 125.0, seed: int = 0):
    """MC dropout (Gal & Ghahramani, 2016) with aleatoric head (Kendall & Gal, 2017).

    Dropout is active, batch-norm uses running statistics.  Returns
    ``(mean, total_sigma, epistemic_sigma)`` in cycles.
    """
    torch.manual_seed(seed)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    Xt = torch.from_numpy(np.asarray(X, np.float32))
    mus, vars_ = [], []
    for _ in range(n_samples):
        mu, logvar = batched_forward(model, Xt)
        mus.append(mu.numpy())
        vars_.append(np.exp(logvar.numpy()))
    model.eval()
    mus, vars_ = np.stack(mus), np.stack(vars_)
    mean = mus.mean(0)
    epi = mus.var(0)
    total = epi + vars_.mean(0)
    return mean * y_scale, np.sqrt(total) * y_scale, np.sqrt(epi) * y_scale


def ensemble_gauss(preds: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deep-ensemble mixture moments (Lakshminarayanan et al., 2017).

    Returns ``(mean, total_sigma, epistemic_sigma)``.
    """
    mus = np.stack([p[0] for p in preds])
    sig = np.stack([p[1] for p in preds])
    mean = mus.mean(0)
    total_var = (sig ** 2 + mus ** 2).mean(0) - mean ** 2
    return mean, np.sqrt(np.maximum(total_var, 1e-12)), mus.std(0)
