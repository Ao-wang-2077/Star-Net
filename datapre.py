"""Minimal residual / Euler-decode helpers used by STAR-Net training."""
import torch


def res(speed_matrix, dt=5.0):
    """Position residual vs constant-velocity Euler step of length dt (seconds)."""
    new = speed_matrix[:, :, :3] + dt * speed_matrix[:, :, 3:]
    return speed_matrix[:, 1:, :3] - new[:, :-1, :]


def res_v(speed_matrix):
    a = speed_matrix[:, 1:, 3:] - speed_matrix[:, :-1, 3:]
    new = speed_matrix[:, 1:, 3:] + a
    return speed_matrix[:, 2:, 3:] - new[:, :-1, :]


def pertotrue_gatlstm(res, true, dt=5.0, res_mean=None, res_std=None):
    """Decode residual forecast back to absolute PV via Euler integration."""
    true = true.clone()
    batch_size, num_node, pre_len, num_fea = res.shape
    if res_mean is not None and res_std is not None:
        mean = res_mean.to(device=res.device, dtype=res.dtype).view(1, 1, 1, -1)
        std = res_std.to(device=res.device, dtype=res.dtype).view(1, 1, 1, -1)
        res = res * std + mean
    out_mean = torch.zeros((batch_size, num_node, pre_len, num_fea), device=res.device)
    for i in range(pre_len):
        new_p = true[:, :, -1, :3] + dt * true[:, :, -1, 3:] + res[:, :, i, :3]
        new_v = true[:, :, -1, 3:] + true[:, :, -1, 3:] - true[:, :, -2, 3:] + res[:, :, i, 3:]
        out_mean[..., i, :3] = new_p
        out_mean[..., i, 3:] = new_v
        tmp = true[:, :, 1, :]
        true[:, :, 0, :] = tmp
        true[:, :, 1, :] = out_mean[:, :, i, :]
    return out_mean


def var_rev(data):
    """Undo original residual-variance scale (normal() used *3)."""
    return data / 9.0


def denorm_residual_cov(cov, res_std=None, normal_scale=3.0, which="p"):
    """Undo residual-space covariance normalization (legacy /scale^2 or z-score DΣD)."""
    if res_std is None:
        return cov / (normal_scale ** 2)
    std = res_std.to(device=cov.device, dtype=cov.dtype).reshape(-1)
    d = std[:3] if which == "p" else (std[3:6] if std.numel() >= 6 else std[:3])
    outer = torch.outer(d, d)
    while outer.dim() < cov.dim():
        outer = outer.unsqueeze(0)
    return cov * outer


def _sym(x):
    return 0.5 * (x + x.transpose(-1, -2))


def pertotrue_unc_euler(var_p, var_v, dt=5.0, res_std=None, normal_scale=3.0):
    """Euler covariance unroll matching pertotrue_gatlstm (p'=p+dt v+r_p, v'=2v-v_prev+r_v)."""
    qp = denorm_residual_cov(var_p, res_std=res_std, normal_scale=normal_scale, which="p")
    qv = denorm_residual_cov(var_v, res_std=res_std, normal_scale=normal_scale, which="v")
    batch, n_node, pre_len, n_fea, _ = qp.shape
    z = torch.zeros((batch, n_node, n_fea, n_fea), device=qp.device, dtype=qp.dtype)
    sp, sv, spv = z.clone(), z.clone(), z.clone()
    sv_prev, cvv, dpv = z.clone(), z.clone(), z.clone()
    out_p = torch.zeros_like(qp)
    out_v = torch.zeros_like(qv)
    dt2 = dt * dt
    for i in range(pre_len):
        sp_new = sp + dt2 * sv + dt * (spv + spv.transpose(-1, -2)) + qp[:, :, i]
        sv_new = 4.0 * sv + sv_prev - 2.0 * (cvv + cvv.transpose(-1, -2)) + qv[:, :, i]
        spv_new = 2.0 * spv - dpv + 2.0 * dt * sv - dt * cvv
        cvv_new = 2.0 * sv - cvv.transpose(-1, -2)
        dpv_new = spv + dt * sv
        sp_new, sv_new = _sym(sp_new), _sym(sv_new)
        out_p[:, :, i] = sp_new
        out_v[:, :, i] = sv_new
        dpv, cvv, sv_prev = dpv_new, cvv_new, sv
        sp, sv, spv = sp_new, sv_new, spv_new
    return out_p, out_v


def pertotrue_unc(var_p, var_v, dt=5.0, res_std=None, normal_scale=3.0):
    return pertotrue_unc_euler(var_p, var_v, dt=dt, res_std=res_std, normal_scale=normal_scale)


def pertotrue_unc_ac(var_p, var_v, dt=5.0, res_std=None, normal_scale=3.0):
    """Deprecated name; CA unroll was inconsistent with stage-1 Euler."""
    return pertotrue_unc_euler(var_p, var_v, dt=dt, res_std=res_std, normal_scale=normal_scale)
