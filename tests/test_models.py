"""Tests of the RUL network utilities used by the experiments."""

import numpy as np
import torch

from railcp.models.rul_nets import RULNet, fit_variance_head, predict_gauss


def test_fit_variance_head_keeps_mean_and_learns_scale():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n, win, f = 3000, 10, 3
    X = rng.normal(size=(n, win, f)).astype(np.float32)
    model = RULNet(f, head="gauss", channels=8, hidden=16, dilations=(1,), dropout=0.0).eval()
    mu, _ = predict_gauss(model, X)
    # heteroscedastic noise whose scale is a function of the input (through the last value of feature 0)
    scale = 3.0 + 2.0 * (X[:, -1, 0] > 0)
    y = mu + scale * rng.normal(size=n)
    tr, va = slice(0, 2000), slice(2000, n)
    info = fit_variance_head(model, X[tr], y[tr], X[va], y[va], lr=0.02, max_steps=3000)
    mu2, sd2 = predict_gauss(model, X)
    assert np.allclose(mu, mu2)                                # the mean is untouched
    assert info["val_nll"] < info["val_nll_init"]              # NLL improves on held-out data
    assert abs(np.mean(sd2[va]) - np.mean(scale[va])) / np.mean(scale[va]) < 0.25
    hi = scale[va] > 4
    assert np.mean(sd2[va][hi]) > np.mean(sd2[va][~hi])       # sigma follows the noise level
