"""Gaussian NLL used by STAR-Net stage-2 (GATLSTMunc)."""
import math

import torch


def MSE(labels, mean):
    x = (labels - mean) ** 2
    eu = torch.sqrt(torch.sum(x[..., :3], axis=-1) + torch.sum(0.01 * x[..., 3:], axis=-1))
    return torch.mean(eu)


def _spd_nll(res, cov, eps: float = 1e-6):
    """Mean  k-D Gaussian NLL for residual ``res`` (..., k) and SPD ``cov`` (..., k, k)."""
    k = res.shape[-1]
    eye = torch.eye(k, device=cov.device, dtype=cov.dtype)
    shape = [1] * (cov.dim() - 2) + [k, k]
    c = cov + eps * eye.view(*shape)
    res_col = res.unsqueeze(-1)
    md2 = torch.matmul(res_col.transpose(-1, -2), torch.linalg.solve(c, res_col))
    md2 = md2.squeeze(-1).squeeze(-1)
    logdet = torch.log(torch.linalg.det(c).clamp_min(1e-12))
    nll = 0.5 * (k * math.log(2.0 * math.pi) + logdet + md2)
    return torch.mean(nll)


def NLLloss_new(y, mean, var_p, eps: float = 1e-6):
    """3D Gaussian NLL on position. Do not wrap in abs — that flips the gradient when NLL < 0."""
    return _spd_nll(y[..., :3] - mean[..., :3], var_p, eps=eps)


def NLLloss(y, mean, var_p, var_v, eps: float = 1e-6):
    nll_p = _spd_nll(y[..., :3] - mean[..., :3], var_p, eps=eps)
    nll_v = _spd_nll(y[..., 3:] - mean[..., 3:], var_v, eps=eps)
    return nll_p + nll_v


def NLLloss_new_1d(y, mean, var_p, eps=1e-6, reduce="mean"):
    y = torch.as_tensor(y)
    mean = torch.as_tensor(mean)
    var = torch.clamp(torch.as_tensor(var_p), min=eps)
    loss = 0.5 * (math.log(2.0 * math.pi) + torch.log(var) + (y - mean) ** 2 / var)
    loss = torch.where(torch.isfinite(loss), loss, torch.zeros_like(loss))
    if reduce == "mean":
        return loss.mean()
    if reduce == "sum":
        return loss.sum()
    if reduce == "none":
        return loss
    raise ValueError("reduce must be one of: 'mean', 'sum', 'none'")
