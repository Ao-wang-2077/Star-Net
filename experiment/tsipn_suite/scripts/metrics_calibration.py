"""Uncertainty calibration metrics for 3D Gaussian position forecasts."""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch

CHI2_3 = {
    0.50: 2.365973,
    0.68: 3.526741,
    0.90: 6.251389,
    0.95: 7.814728,
    0.99: 11.344867,
}


def mahalanobis_sq(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """y, mean: (..., 3); cov: (..., 3, 3) -> (...,)."""
    res = (y[..., :3] - mean[..., :3]).unsqueeze(-1)
    eye = torch.eye(3, device=cov.device, dtype=cov.dtype)
    shape = [1] * (cov.dim() - 2) + [3, 3]
    c = cov + eps * eye.view(*shape)
    inv = torch.linalg.inv(c)
    left = torch.matmul(inv, res)
    return torch.matmul(res.transpose(-1, -2), left).squeeze(-1).squeeze(-1)


def nll_gaussian(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    eye = torch.eye(3, device=cov.device, dtype=cov.dtype)
    shape = [1] * (cov.dim() - 2) + [3, 3]
    c = cov + eps * eye.view(*shape)
    md2 = mahalanobis_sq(y, mean, cov, eps=eps)
    log_det = torch.log(torch.linalg.det(c).clamp_min(1e-12))
    return 0.5 * (3 * np.log(2 * np.pi) + log_det + md2)


def empirical_coverage(md2: torch.Tensor, levels: Iterable[float] = None) -> Dict[str, float]:
    if levels is None:
        levels = CHI2_3.keys()
    out = {}
    md = md2.reshape(-1)
    for lv in levels:
        q = CHI2_3[float(lv)]
        out[f"coverage_{int(lv * 100)}"] = float((md <= q).float().mean())
    return out


def coverage_ece(md2: torch.Tensor, levels: Iterable[float] = None) -> float:
    if levels is None:
        levels = CHI2_3.keys()
    errs = []
    cov = empirical_coverage(md2, levels)
    for lv in levels:
        key = f"coverage_{int(float(lv) * 100)}"
        errs.append(abs(cov[key] - float(lv)))
    return float(np.mean(errs))


def sharpness(cov: torch.Tensor, eps: float = 1e-6) -> Dict[str, float]:
    eye = torch.eye(3, device=cov.device, dtype=cov.dtype)
    shape = [1] * (cov.dim() - 2) + [3, 3]
    c = cov + eps * eye.view(*shape)
    det = torch.linalg.det(c).clamp_min(1e-12)
    # volume-equivalent radius for ellipsoid ~ det^{1/6}
    r = det.pow(1.0 / 6.0)
    tr = c.diagonal(dim1=-2, dim2=-1).sum(-1)
    return {
        "sharpness_radius_mean": float(r.mean()),
        "det_mean": float(det.mean()),
        "trace_mean": float(tr.mean()),
    }


def position_errors_m(y: torch.Tensor, mean: torch.Tensor) -> Dict[str, float]:
    # data in km
    d = torch.sqrt(((y[..., :3] - mean[..., :3]) ** 2).sum(-1)) * 1000.0
    out = {
        "mean_error_m": float(d.mean()),
        "step12_error_m": float(d[..., -1].mean()) if d.dim() >= 1 else float(d.mean()),
    }
    if d.dim() >= 3:
        per = d.mean(dim=tuple(range(d.dim() - 1)))
        for i, v in enumerate(per.tolist()):
            out[f"step{i+1}_error_m"] = float(v)
    return out


def summarize_forecast(
    labels: torch.Tensor,
    mean: torch.Tensor,
    var_p: torch.Tensor,
) -> Dict[str, float]:
    md2 = mahalanobis_sq(labels, mean, var_p)
    nll = nll_gaussian(labels, mean, var_p)
    out = {}
    out.update(position_errors_m(labels, mean))
    out["nll"] = float(nll.mean())
    out["md2_mean"] = float(md2.mean())
    out.update(empirical_coverage(md2))
    out["coverage_ece"] = coverage_ece(md2)
    out.update(sharpness(var_p))
    # per-step coverage_95
    if md2.dim() >= 3:
        for s in range(md2.shape[-1]):
            out[f"coverage_95_step{s+1}"] = float(
                (md2[..., s].reshape(-1) <= CHI2_3[0.95]).float().mean()
            )
            out[f"nll_step{s+1}"] = float(nll_gaussian(labels[..., s, :], mean[..., s, :], var_p[..., s, :, :]).mean())
    return out


def reliability_curve(md2: torch.Tensor, n_bins: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Return nominal chi2 CDF levels and empirical CDF of md2."""
    md = md2.reshape(-1).detach().cpu().numpy()
    # theoretical CDF via chi2_3 survival is expensive; use empirical vs sorted thresholds
    qs = np.linspace(0.05, 0.99, n_bins)
    # approximate chi2_3 quantiles via interpolation of known points + linear
    known_x = np.array(sorted(CHI2_3.keys()))
    known_y = np.array([CHI2_3[k] for k in known_x])
    thresholds = np.interp(qs, known_x, known_y)
    emp = np.array([(md <= t).mean() for t in thresholds])
    return qs, emp
