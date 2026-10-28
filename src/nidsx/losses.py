"""Classification losses (CE, logit-adjusted CE), domain-alignment losses (MMD, CORAL) and the DANN parts
(gradient reversal, domain classifier, GRL schedule)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedCE(nn.Module):
    """CE(logits + tau * log(prior), y) (Menon et al., ICLR 2021). Prediction uses the raw logits.
    tau = 0 gives plain cross-entropy."""

    def __init__(self, prior: np.ndarray, tau: float):
        super().__init__()
        self.register_buffer("adj", tau * torch.log(torch.as_tensor(prior, dtype=torch.float32)))

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float() + self.adj, y)


def mmd(xs: torch.Tensor, xt: torch.Tensor, multipliers=(0.25, 0.5, 1.0, 2.0, 4.0)) -> torch.Tensor:
    """Biased multi-kernel Gaussian MMD^2; bandwidths = multipliers x mean pairwise squared distance (no grad)."""
    xs, xt = xs.float(), xt.float()
    z = torch.cat([xs, xt])
    d2 = torch.cdist(z, z).pow(2)
    base = d2.detach().mean().clamp_min(1e-8)
    k = sum(torch.exp(-d2 / (base * m)) for m in multipliers)
    n = xs.shape[0]
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def coral(xs: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    """||C_s - C_t||_F^2 / (4 d^2) (Sun & Saenko, 2016)."""
    xs, xt = xs.float(), xt.float()
    d = xs.shape[1]

    def cov(x):
        x = x - x.mean(0, keepdim=True)
        return x.T @ x / (x.shape[0] - 1)

    return (cov(xs) - cov(xt)).pow(2).sum() / (4 * d * d)


ALIGN = {"mmd": mmd, "coral": coral}


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Identity forward; gradient times -lam backward (Ganin et al., JMLR 2016)."""
    return _GradReverse.apply(x, lam)


def grl_lambda(p: float, gamma: float = 10.0) -> float:
    """GRL coefficient for training progress p in [0, 1]: 2 / (1 + exp(-gamma p)) - 1 (Ganin et al., 2016)."""
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0


class DomainClassifier(nn.Module):
    """Source (0) vs target (1) from the embedding: Linear(d, hidden) -> ReLU -> Linear(hidden, 1)."""

    def __init__(self, d: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(1)
