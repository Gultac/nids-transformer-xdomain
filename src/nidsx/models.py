"""Models: the lightweight tabular transformer (ours) and the MLP / CNN-LSTM baselines.

Every model maps (B, F) float features to (B, C) logits and exposes `embed(x)`, the representation that the
domain-alignment losses act on.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------- transformer


class FeatureTokenizer(nn.Module):
    """One token per feature: x_j * w_j + b_j (FT-Transformer style), plus a learned CLS token."""

    def __init__(self, n_features: int, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d))
        self.bias = nn.Parameter(torch.empty(n_features, d))
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        for p in (self.weight, self.bias, self.cls):
            nn.init.uniform_(p, -1 / math.sqrt(d), 1 / math.sqrt(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight + self.bias           # (B, F, d)
        return torch.cat([self.cls.expand(x.shape[0], -1, -1), tokens], dim=1)


class SelfAttention(nn.Module):
    """Multi-head self-attention. `use_sdpa=False` runs the explicit matmul path (identical maths), which the
    FLOP counter can see; training uses the fused kernel."""

    use_sdpa = True
    record = False          # post-hoc attention rollout: keep the attention weights of the last forward pass

    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.h = n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        p = self.dropout if self.training else 0.0
        if self.use_sdpa and not self.record:
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        else:
            w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d // self.h), dim=-1)
            if self.record:
                self.last = w.detach()
            a = F.dropout(w, p) @ v
        return self.out(a.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = SelfAttention(d, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.n1(x)))
        return x + self.drop(self.ff(self.n2(x)))


class TabTransformer(nn.Module):
    """Lightweight transformer over feature tokens; classification from the CLS token (pre-norm encoder)."""

    def __init__(self, n_features: int, n_classes: int, d_model: int = 64, n_layers: int = 3, n_heads: int = 4,
                 d_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.tok = FeatureTokenizer(n_features, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        z = self.tok(x)
        for blk in self.blocks:
            z = blk(z)
        return self.norm(z[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


# --------------------------------------------------------------------------------------------- baselines


class MLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden=(256, 128, 64), dropout: float = 0.2):
        super().__init__()
        layers, d = [], n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def _conv_block(in_ch: int, out_ch: int, k: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(in_ch, out_ch, k, padding=k // 2), nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True))


class CNNLSTM(nn.Module):
    """Hybrid CNN-LSTM from the earlier paper (~/Projects/nids-cnn-lstm, src/nids/models/cnn_lstm.py),
    unchanged: 1-D convolutions over the feature vector, an LSTM over the feature-map positions, dense head."""

    def __init__(self, n_features: int, n_classes: int, conv_channels=(64, 128), kernel_size: int = 3,
                 lstm_hidden: int = 128, dense: int = 64, dropout: float = 0.3):
        super().__init__()
        chans = [1, *conv_channels]
        self.conv = nn.Sequential(*[_conv_block(chans[i], chans[i + 1], kernel_size) for i in range(len(conv_channels))])
        self.pool = nn.MaxPool1d(2)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(conv_channels[-1], lstm_hidden, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(lstm_hidden, dense), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.head = nn.Linear(dense, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        z = self.drop(self.pool(self.conv(x.unsqueeze(1))))         # (B, C, F/2)
        _, (h, _) = self.lstm(z.transpose(1, 2))
        return self.fc(h[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def build(name: str, n_features: int, n_classes: int, cfg: dict, overrides: dict | None = None) -> nn.Module:
    """Model from configs/train.yaml `models.<name>`, with optional hyperparameter overrides (tuning grids)."""
    p = {**cfg["models"][name], **(overrides or {})}
    if name == "transformer":
        return TabTransformer(n_features, n_classes, **p)
    if name == "mlp":
        return MLP(n_features, n_classes, hidden=tuple(p["hidden"]), dropout=p["dropout"])
    if name == "cnn_lstm":
        return CNNLSTM(n_features, n_classes, conv_channels=tuple(p["conv_channels"]), kernel_size=p["kernel_size"],
                       lstm_hidden=p["lstm_hidden"], dense=p["dense"], dropout=p["dropout"])
    raise ValueError(f"unknown model {name!r}")
