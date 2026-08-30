"""Pairwise conjunction head and feature builder (Phase-2 / Phase-3)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GAT


class ResidualGATEncoder(nn.Module):
    """One-shot GAT on the last residual frame (no trajectory unroll)."""

    def __init__(self, in_dim=6, gat_hid=32, gat_out=16, nheads=2, dropout=0.1, alpha=0.2):
        super().__init__()
        self.gat = GAT(
            nfeat=in_dim, nhid=gat_hid, nclass=gat_out,
            dropout=dropout, alpha=alpha, nheads=nheads,
        )

    def forward(self, x, adj):
        """
        x: (B, N, F) last residual frame
        adj: (N, N) or (B, N, N)
        returns h (B, N, gat_out), attn (B, N, N), logit (B, N, N)
        """
        if adj.dim() == 2:
            adj = adj.unsqueeze(0).expand(x.size(0), -1, -1)
        h = self.gat(x, adj)
        attn = self.gat.attn_out
        logit = None
        if hasattr(self.gat.out_att, "attn_logit"):
            logit = self.gat.out_att.attn_logit
        return h, attn, logit


class EdgeEncoder(nn.Module):
    def __init__(self, hid_dim: int, edge_dim: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * hid_dim, 64),
            nn.ReLU(),
            nn.Linear(64, edge_dim),
            nn.ReLU(),
        )

    def forward(self, hi, hj):
        x = torch.cat([hi, hj, hi - hj, hi * hj], dim=-1)
        return self.mlp(x)


class PairwiseConjunctionHead(nn.Module):
    """Predict time-to-TCA, min-range, and screening logit from pair features."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, z):
        out = self.mlp(z)
        tau = out[..., 0]
        dmin = F.softplus(out[..., 1])
        logit = out[..., 2]
        return tau, dmin, logit


def physics_pair_features(pv: torch.Tensor, pair_i: torch.Tensor, pair_j: torch.Tensor) -> torch.Tensor:
    """pv: (B, N, 6) km / km/s at forecast origin. returns (B, P, 8)."""
    pi = pv[:, pair_i, :3]
    pj = pv[:, pair_j, :3]
    vi = pv[:, pair_i, 3:]
    vj = pv[:, pair_j, 3:]
    dr = pi - pj
    dv = vi - vj
    ndr = torch.linalg.norm(dr, dim=-1, keepdim=True)
    ndv = torch.linalg.norm(dv, dim=-1, keepdim=True)
    return torch.cat([dr, dv, ndr, ndv], dim=-1)


def gather_pair(x: torch.Tensor, pair_i: torch.Tensor, pair_j: torch.Tensor):
    """x: (B, N, C) -> hi, hj (B, P, C)."""
    return x[:, pair_i, :], x[:, pair_j, :]


def gather_attn(attn: torch.Tensor, pair_i: torch.Tensor, pair_j: torch.Tensor) -> torch.Tensor:
    """attn: (B, N, N) -> (B, P, 2) as [α_ij, α_ji]."""
    a_ij = attn[:, pair_i, pair_j]
    a_ji = attn[:, pair_j, pair_i]
    return torch.stack([a_ij, a_ji], dim=-1)


class PairwiseModel(nn.Module):
    """Configurable ablation wrapper around encoder + pair head."""

    def __init__(
        self,
        variant: str,
        hid_dim: int = 16,
        edge_dim: int = 16,
        head_hidden: int = 64,
        gat_hid: int = 32,
        nheads: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.variant = variant
        self.use_physics = True
        self.use_hidden = variant in ("hidden", "physics_hidden", "full")
        self.use_attn = variant in ("attn", "physics_attn", "full")
        self.use_edge = variant in ("edge", "physics_edge", "full")
        self.need_encoder = self.use_hidden or self.use_attn or self.use_edge

        in_dim = 8 if self.use_physics else 0
        if self.need_encoder:
            self.encoder = ResidualGATEncoder(
                in_dim=6, gat_hid=gat_hid, gat_out=hid_dim, nheads=nheads, dropout=dropout,
            )
        else:
            self.encoder = None
        if self.use_hidden:
            in_dim += 2 * hid_dim
        if self.use_attn:
            in_dim += 2
        if self.use_edge:
            self.edge_enc = EdgeEncoder(hid_dim, edge_dim)
            in_dim += edge_dim
        else:
            self.edge_enc = None
        self.head = PairwiseConjunctionHead(in_dim, hidden=head_hidden)

    def forward(self, pv, residual_last, adj, pair_i, pair_j):
        parts = []
        if self.use_physics:
            parts.append(physics_pair_features(pv, pair_i, pair_j))
        h = attn = None
        if self.need_encoder:
            h, attn, _ = self.encoder(residual_last, adj)
        if self.use_hidden:
            hi, hj = gather_pair(h, pair_i, pair_j)
            parts.append(torch.cat([hi, hj], dim=-1))
        if self.use_attn:
            parts.append(gather_attn(attn, pair_i, pair_j))
        if self.use_edge:
            hi, hj = gather_pair(h, pair_i, pair_j)
            parts.append(self.edge_enc(hi, hj))
        z = torch.cat(parts, dim=-1)
        return self.head(z)
