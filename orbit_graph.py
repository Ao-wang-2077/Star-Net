"""
Trend Gaussian prior graph + residual-driven sparsification.

1) Prior: Gaussian affinity on slow orbital elements (a, e, i, Omega)
   estimated as a time-median "trend" from PV — no true anomaly.
2) Sparse select: residual-window node embeddings score edges only inside
   the prior candidate mask (Gumbel-Hard + row top-k).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MU_EARTH = 398600.4418
TWO_PI = 2.0 * np.pi


def orbital_elements_trend(pv: np.ndarray, mu: float = MU_EARTH) -> np.ndarray:
    """
    Per-satellite trend elements [a, e, i, Omega] via time-median.

    pv: (N, T, 6) km, km/s → (N, 4)
    """
    pv = np.asarray(pv, dtype=np.float64)
    r = pv[..., :3]
    v = pv[..., 3:]
    rn = np.linalg.norm(r, axis=-1)
    vn = np.linalg.norm(v, axis=-1)
    eps = 0.5 * vn**2 - mu / np.maximum(rn, 1e-8)
    a = -mu / (2.0 * eps)

    h = np.cross(r, v)
    hn = np.linalg.norm(h, axis=-1)
    # eccentricity vector
    # e_vec = ((v^2 - mu/r) r - (r·v) v) / mu
    rv = np.sum(r * v, axis=-1, keepdims=True)
    e_vec = ((vn[..., None] ** 2 - mu / np.maximum(rn[..., None], 1e-8)) * r - rv * v) / mu
    e = np.linalg.norm(e_vec, axis=-1)

    # inclination
    i = np.arccos(np.clip(h[..., 2] / np.maximum(hn, 1e-12), -1.0, 1.0))

    # ascending node
    zx = np.zeros_like(h)
    zx[..., 2] = 1.0
    nvec = np.cross(zx, h)
    nn = np.linalg.norm(nvec, axis=-1)
    Omega = np.arctan2(nvec[..., 1], nvec[..., 0])  # (-pi, pi]
    Omega = np.where(nn < 1e-10, 0.0, Omega)

    # median over time → trend
    a_t = np.nanmedian(a, axis=1)
    e_t = np.nanmedian(e, axis=1)
    i_t = np.nanmedian(i, axis=1)
    # circular median for Omega
    Omega_t = np.arctan2(
        np.nanmedian(np.sin(Omega), axis=1),
        np.nanmedian(np.cos(Omega), axis=1),
    )
    return np.stack([a_t, e_t, i_t, Omega_t], axis=1)


def _circ_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = (a[..., None] - b[None, ...] + np.pi) % TWO_PI - np.pi
    return np.abs(d)


def gaussian_trend_prior(
    elements: np.ndarray,
    k_cand: int = 12,
    weights: Optional[Tuple[float, float, float, float]] = None,
    self_loop: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Product-of-Gaussians affinity on [a,e,i,Omega], keep top-k_cand per row.

    Returns
    -------
    prior_w : (N, N) float affinity (0 outside candidates; diagonal 1 if self_loop)
    prior_mask : (N, N) bool candidate support (symmetric)
    """
    el = np.asarray(elements, dtype=np.float64)
    N = el.shape[0]
    a, e, inc, Om = el[:, 0], el[:, 1], el[:, 2], el[:, 3]
    if weights is None:
        weights = (1.0, 0.5, 1.0, 1.0)
    wa, we, wi, wO = weights

    da = np.abs(a[:, None] - a[None, :])
    de = np.abs(e[:, None] - e[None, :])
    di = np.abs(inc[:, None] - inc[None, :])
    dO = _circ_abs_diff(Om, Om)

    def _gauss(d):
        v = np.var(d)
        if not np.isfinite(v) or v < 1e-18:
            v = 1.0
        return np.exp(-(d ** 2) / v)

    S = (
        _gauss(da) ** wa
        * _gauss(de) ** we
        * _gauss(di) ** wi
        * _gauss(dO) ** wO
    )
    np.fill_diagonal(S, 0.0)

    k = int(min(max(k_cand, 1), max(N - 1, 1)))
    mask = np.zeros((N, N), dtype=bool)
    prior_w = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        idx = np.argpartition(-S[i], kth=min(k, N - 1) - 1)[:k]
        # keep only true top-k
        idx = idx[np.argsort(-S[i, idx])]
        mask[i, idx] = True
        prior_w[i, idx] = S[i, idx]

    # symmetrize support (union) and average weights on kept edges
    mask = mask | mask.T
    prior_w = np.where(mask, 0.5 * (S + S.T), 0.0)
    if self_loop:
        np.fill_diagonal(mask, True)
        np.fill_diagonal(prior_w, 1.0)
    return prior_w.astype(np.float32), mask


def euclidean_prior(pv: np.ndarray, k_cand: int = 12, self_loop: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Distance-kernel prior (ablation): time-mean positions → Gaussian → top-k."""
    pos = np.mean(pv[:, :, :3], axis=1)  # (N, 3)
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    d2 = np.maximum(d2, 0.0)
    var = np.var(d2)
    if var < 1e-18:
        var = 1.0
    S = np.exp(-d2 / var)
    np.fill_diagonal(S, 0.0)
    N = S.shape[0]
    k = int(min(max(k_cand, 1), max(N - 1, 1)))
    mask = np.zeros((N, N), dtype=bool)
    for i in range(N):
        idx = np.argpartition(-S[i], kth=min(k, N - 1) - 1)[:k]
        mask[i, idx] = True
    mask = mask | mask.T
    prior_w = np.where(mask, 0.5 * (S + S.T), 0.0).astype(np.float32)
    if self_loop:
        np.fill_diagonal(mask, True)
        np.fill_diagonal(prior_w, 1.0)
    return prior_w, mask


class ResidualEdgeSelector(nn.Module):
    """
    Learn a sparse support inside a fixed prior mask from residual windows.

    Input x: (B, N, T, F) residual features (already z-scored is fine).
    prior_mask: (N, N) bool/float — non-candidates forced off.
    """

    def __init__(
        self,
        feat_dim: int = 6,
        hid: int = 64,
        topk: int = 4,
        temperature: float = 0.5,
        undirected: bool = True,
    ):
        super().__init__()
        self.topk = int(topk)
        self.temperature = float(temperature)
        self.undirected = bool(undirected)
        self.node_mlp = nn.Sequential(
            nn.Linear(feat_dim, hid),
            nn.LeakyReLU(0.2),
            nn.Linear(hid, hid),
        )
        self.edge_pred = nn.Linear(hid * 2, 2)

    def forward(self, x: torch.Tensor, prior_mask: torch.Tensor) -> torch.Tensor:
        """
        Returns adj (B, N, N) in {0,1} (straight-through Gumbel), with self-loops.
        """
        B, N, T, feat_dim = x.shape
        del feat_dim
        # pool time
        h = self.node_mlp(x.mean(dim=2))  # (B, N, hid)
        if self.undirected:
            # pair feat: [|hu-hv|, hu*hv]
            hu = h[:, :, None, :].expand(B, N, N, h.size(-1))
            hv = h[:, None, :, :].expand(B, N, N, h.size(-1))
            pair = torch.cat([torch.abs(hu - hv), hu * hv], dim=-1)
        else:
            hu = h[:, :, None, :].expand(B, N, N, h.size(-1))
            hv = h[:, None, :, :].expand(B, N, N, h.size(-1))
            pair = torch.cat([hu, hv], dim=-1)
        logits = self.edge_pred(pair)  # (B, N, N, 2)

        mask = prior_mask.to(dtype=torch.bool, device=x.device)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).expand(B, -1, -1)
        # forbid non-candidates and diagonal from being sampled as "edge exist"
        eye = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
        allow = mask & ~eye

        # suppress non-allowed: force class0
        logits = logits.clone()
        logits[..., 1] = logits[..., 1].masked_fill(~allow, -1e4)
        logits[..., 0] = logits[..., 0].masked_fill(~allow, 1e4)

        # row-wise top-k among allowed before Gumbel
        if self.topk > 0 and self.topk < N:
            score = logits[..., 1] - logits[..., 0]
            # set disallowed to -inf for topk
            score = score.masked_fill(~allow, -1e9)
            kk = min(self.topk, int(allow[0].sum(dim=-1).max().item()) if B > 0 else self.topk)
            kk = max(kk, 1)
            _, top_idx = torch.topk(score, k=min(kk, N - 1), dim=-1)
            keep = torch.zeros_like(score, dtype=torch.bool)
            keep.scatter_(-1, top_idx, True)
            keep = keep & allow
            if self.undirected:
                keep = keep | keep.transpose(1, 2)
            logits[..., 1] = logits[..., 1].masked_fill(~keep, -1e4)
            logits[..., 0] = logits[..., 0].masked_fill(~keep, 1e4)

        # Gumbel-Softmax hard on last dim
        sample = F.gumbel_softmax(logits, tau=self.temperature, hard=True, dim=-1)
        adj = sample[..., 1]  # (B, N, N)
        if self.undirected:
            adj = torch.maximum(adj, adj.transpose(1, 2))
        # self loops
        adj = adj.masked_fill(eye, 1.0)
        return adj


def prior_density(mask: np.ndarray) -> float:
    n = mask.shape[0]
    if n <= 1:
        return 0.0
    off = mask.copy()
    np.fill_diagonal(off, False)
    return float(off.sum()) / (n * (n - 1))
