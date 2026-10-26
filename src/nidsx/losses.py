"""Classification losses (CE, logit-adjusted CE) and domain-alignment losses (MMD, CORAL)."""
from __future__ import annotations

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
