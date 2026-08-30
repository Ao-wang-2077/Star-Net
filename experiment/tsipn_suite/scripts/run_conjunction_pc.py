#!/usr/bin/env python3
"""Collision screening and Foster 2D Pc from STAR-Net stage-1/2 test dumps.

Uses frozen means + unrolled position Σ (raw and val-only s_t). Ground truth is
HPOP PV in the same pickle. Optional STK AdvCAT events on 2024-05-10 test hours.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite" / "scripts"))
from data_split import build_sample_index  # noqa: E402

AFS = Path("/L202500176/starnet")
OUT = AFS / "results" / "conjunction"
DT = 5.0
SEQ = 24
PRED = 12
HBR_M = 10.0  # STK 5 m + 5 m combined hard-body radius
HBR_KM = HBR_M / 1000.0
D_SCREEN_KM = (1.0, 5.0, 10.0, 25.0)
PC_ALERT = (1e-10, 1e-7, 1e-5, 1e-4)
VREL_MIN_KMS = 1e-6

# Val-only per-step variance scales (val pickle + unc_model_best, 2026-08-28).
S_T = {
    "2024-05-10": np.array(
        [0.9970, 0.2683, 0.3825, 0.4958, 0.5780, 0.6428, 0.7009, 0.7596, 0.8290, 0.9168, 1.0297, 1.1829],
        dtype=np.float64,
    ),
    "2023-11-02": np.array(
        [0.0678, 0.0230, 0.0316, 0.0463, 0.0649, 0.0870, 0.1126, 0.1421, 0.1753, 0.2110, 0.2466, 0.2823],
        dtype=np.float64,
    ),
    "2024-10-07": np.array(
        [0.1207, 0.0117, 0.0140, 0.0193, 0.0264, 0.0342, 0.0419, 0.0495, 0.0587, 0.0704, 0.0840, 0.1029],
        dtype=np.float64,
    ),
}

RUNS = [
    {
        "name": "2024-05-10",
        "unc": AFS / "results/runs/starnet_unc_stk5s_20240510_d1_n163_seed0_nllfix",
        "stage1": AFS / "results/runs/starnet_stk5s_20240510_d1_n163_seed0_strict",
        "data": ROOT / "data/stk_hpop_5s_prepared_d1/event_20240510_0512_data_all.pkl",
        "meta": ROOT / "data/stk_hpop_5s_prepared_d1/event_20240510_0512_meta.json",
        "t0": "2024-05-10T04:00:00Z",
        "match_stk": True,
    },
    {
        "name": "2023-11-02",
        "unc": AFS / "results/runs/starnet_unc_stk5s_20231102_d1_n163_seed0_nllfix",
        "stage1": AFS / "results/runs/starnet_stk5s_20231102_d1_n163_seed0_strict",
        "data": ROOT / "data/stk_hpop_5s_prepared_d1/event_20231102_1109_data_all.pkl",
        "meta": ROOT / "data/stk_hpop_5s_prepared_d1/event_20231102_1109_meta.json",
        "t0": "2023-11-02T04:00:00Z",
        "match_stk": False,
    },
    {
        "name": "2024-10-07",
        "unc": AFS / "results/runs/starnet_unc_stk5s_20241007_d1_n161_seed0_nllfix",
        "stage1": AFS / "results/runs/starnet_stk5s_20241007_d1_n161_seed0_strict",
        "data": ROOT / "data/stk_hpop_5s_prepared_d1/event_20241007_1015_data_all.pkl",
        "meta": ROOT / "data/stk_hpop_5s_prepared_d1/event_20241007_1015_meta.json",
        "t0": "2024-10-07T04:00:00Z",
        "match_stk": False,
    },
]


def _load_pkl_tensor(path: Path) -> np.ndarray:
    obj = pickle.load(open(path, "rb"))
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu().numpy()
    return np.asarray(obj, dtype=np.float64)


def test_start_indices(time_len: int) -> np.ndarray:
    metas = build_sample_index(time_len, SEQ, PRED, event_id="x")
    return np.asarray([m.start_t for m in metas if m.split == "test"], dtype=np.int32)


def euler_cv(p0: np.ndarray, v0: np.ndarray, v_prev: np.ndarray, pred_len: int, dt: float) -> np.ndarray:
    """p0,v0,v_prev: (N,3) at last history frame. Returns (N, pred, 6)."""
    n = p0.shape[0]
    out = np.zeros((n, pred_len, 6), dtype=np.float64)
    p, v, vp = p0.copy(), v0.copy(), v_prev.copy()
    for t in range(pred_len):
        p = p + dt * v
        v_new = 2.0 * v - vp
        vp = v
        v = v_new
        out[:, t, :3] = p
        out[:, t, 3:] = v
    return out


def pair_min_range(pos: np.ndarray, ii: np.ndarray, jj: np.ndarray, chunk: int = 30):
    """pos (B,N,T,3) km -> dmin (B,P), tca (B,P), rel at tca (B,P,3)."""
    b, _, t, _ = pos.shape
    p = ii.shape[0]
    dmin = np.empty((b, p), dtype=np.float64)
    tca = np.empty((b, p), dtype=np.int16)
    rel_tca = np.empty((b, p, 3), dtype=np.float64)
    for s in range(0, b, chunk):
        sl = slice(s, min(s + chunk, b))
        rel = pos[sl][:, ii] - pos[sl][:, jj]  # (b,P,T,3)
        dist = np.linalg.norm(rel, axis=-1)
        k = dist.argmin(axis=-1)
        tca[sl] = k.astype(np.int16)
        b_idx = np.arange(dist.shape[0])[:, None]
        p_idx = np.arange(p)[None, :]
        dmin[sl] = dist[b_idx, p_idx, k]
        rel_tca[sl] = rel[b_idx, p_idx, k]
    return dmin, tca, rel_tca


def gather_at_tca(arr: np.ndarray, tca: np.ndarray, ii: np.ndarray, jj: np.ndarray):
    """arr (B,N,T,...) gather pair objects at tca. Returns ai, aj (B,P,...)."""
    b, _, _, *rest = arr.shape
    p = tca.shape[1]
    b_idx = np.arange(b)[:, None]
    t = tca.astype(np.int64)
    ai = arr[b_idx, ii[None, :], t]
    aj = arr[b_idx, jj[None, :], t]
    return ai, aj


def project_bplane(r: np.ndarray, v: np.ndarray):
    """r,v (P,3) -> miss_2d (P,2), basis (P,3,2), speed (P,)."""
    speed = np.linalg.norm(v, axis=-1)
    ez = v / np.clip(speed, VREL_MIN_KMS, None)[:, None]
    tmp = np.where(np.abs(ez[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    ey = np.cross(ez, tmp)
    ey = ey / np.clip(np.linalg.norm(ey, axis=-1, keepdims=True), 1e-12, None)
    ex = np.cross(ey, ez)
    basis = np.stack([ex, ey], axis=-1)  # (P,3,2)
    r_b = r - (np.sum(r * ez, axis=-1, keepdims=True) * ez)
    miss = np.einsum("pi,pik->pk", r_b, basis)
    return miss, basis, speed


def pc_disk_2d(mu: np.ndarray, cov: np.ndarray, radius: float, n_r: int = 12, n_th: int = 24) -> np.ndarray:
    """P(||x|| < R) for x ~ N(mu, cov) in 2D. mu (P,2), cov (P,2,2)."""
    p = mu.shape[0]
    eye = np.eye(2)[None] * 1e-18
    c = cov + eye
    sign, logdet = np.linalg.slogdet(c)
    inv = np.linalg.inv(c)
    rg, wg = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * radius * (rg + 1.0)
    wr = 0.5 * radius * wg * r  # include jacobian r
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    wth = 2.0 * math.pi / n_th
    xs = (r[:, None] * np.cos(th)[None, :]).ravel()
    ys = (r[:, None] * np.sin(th)[None, :]).ravel()
    w = np.repeat(wr, n_th) * wth
    xy = np.stack([xs, ys], axis=-1)  # (G,2)
    d = xy[None, :, :] - mu[:, None, :]
    q = np.einsum("pgi,pij,pgj->pg", d, inv, d)
    log_norm = -math.log(2.0 * math.pi) - 0.5 * logdet
    dens = np.exp(log_norm[:, None] - 0.5 * q)
    dens = np.where(np.isfinite(dens), dens, 0.0)
    pc = (dens * w[None, :]).sum(axis=-1)
    return np.clip(pc, 0.0, 1.0)


def pc_ball_3d_mc(mu: np.ndarray, cov: np.ndarray, radius: float, n: int = 4096, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    p = mu.shape[0]
    if p == 0:
        return np.zeros(0)
    eye = np.eye(3)[None] * 1e-18
    c = cov + eye
    try:
        l = np.linalg.cholesky(c)
    except np.linalg.LinAlgError:
        ev, evec = np.linalg.eigh(c)
        l = evec * np.sqrt(np.clip(ev, 1e-18, None))[:, None, :]
        l = np.transpose(l, (0, 2, 1))
    z = rng.standard_normal((p, n, 3))
    x = mu[:, None, :] + np.einsum("pij,pnj->pni", l, z)
    return (np.linalg.norm(x, axis=-1) < radius).mean(axis=-1)


def binary_prf(y: np.ndarray, pred: np.ndarray) -> dict:
    y = y.astype(bool)
    pred = pred.astype(bool)
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "recall": rec, "precision": prec, "f1": f1, "n_pos": int(y.sum()), "n_flag": int(pred.sum())}


def auprc(y: np.ndarray, score: np.ndarray) -> float:
    y = y.astype(np.int32)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    order = np.argsort(-score)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    rec = tp / y.sum()
    prec = tp / np.clip(tp + fp, 1, None)
    rec = np.concatenate([[0.0], rec])
    prec = np.concatenate([[1.0], prec])
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(prec, rec))


def screen_table(d_true: np.ndarray, d_pred: np.ndarray) -> dict:
    out = {}
    for d in D_SCREEN_KM:
        y = d_true < d
        p = d_pred < d
        rec = binary_prf(y, p)
        rec["mae_m_on_pos"] = float(np.mean(np.abs(d_true[y] - d_pred[y]) * 1000.0)) if y.any() else float("nan")
        rec["threshold_km"] = d
        out[f"d<{d:g}km"] = rec
    mask = d_true < 25.0
    out["mae_m_true_d<25km"] = float(np.mean(np.abs(d_true[mask] - d_pred[mask]) * 1000.0)) if mask.any() else float("nan")
    out["auprc_true_d<5km"] = auprc((d_true < 5.0).ravel(), (-d_pred).ravel())
    out["auprc_true_d<1km"] = auprc((d_true < 1.0).ravel(), (-d_pred).ravel())
    out["auprc_true_d<25km"] = auprc((d_true < 25.0).ravel(), (-d_pred).ravel())
    return out


def pc_for_pairs(r, vi, vj, ci, cj, radius):
    v = vj - vi
    miss, basis, speed = project_bplane(r, v)
    c = ci + cj
    c2 = np.einsum("pik,pij,pjl->pkl", basis, c, basis)
    slow = speed < 1e-3
    pc = np.zeros(r.shape[0], dtype=np.float64)
    if (~slow).any():
        pc[~slow] = pc_disk_2d(miss[~slow], c2[~slow], radius)
    if slow.any():
        pc[slow] = pc_ball_3d_mc(r[slow], c[slow], radius)
    md2 = np.einsum("pi,pij,pj->p", miss, np.linalg.inv(c2 + 1e-18 * np.eye(2)), miss)
    r1 = np.prod(np.clip(np.linalg.eigvalsh(c2), 1e-18, None), axis=-1) ** (1.0 / 4.0)
    return pc, speed, md2, r1, np.linalg.norm(miss, axis=-1)


def run_storm(cfg: dict) -> dict:
    print(f"\n==== {cfg['name']} ====", flush=True)
    mean = _load_pkl_tensor(cfg["unc"] / "1stageresult_0_test.pkl")
    cov = _load_pkl_tensor(cfg["unc"] / "2stageresult_0_test.pkl")[..., :3, :3]
    y = _load_pkl_tensor(cfg["unc"] / "2stageresult_0_label.pkl")
    meta = json.loads(cfg["meta"].read_text())
    norad = np.asarray(meta["norad_ids"], dtype=np.int32)
    node_idx = np.asarray(json.loads((cfg["stage1"] / "metrics.json").read_text())["node_indices"], dtype=np.int32)
    norad = norad[node_idx]
    with open(cfg["data"], "rb") as f:
        eph = pickle.load(f)[node_idx]
    starts = test_start_indices(eph.shape[1])
    n_win = mean.shape[0]
    if len(starts) != n_win:
        print(f"  warn start count {len(starts)} vs windows {n_win}, truncating")
        n = min(len(starts), n_win)
        starts, mean, cov, y = starts[:n], mean[:n], cov[:n], y[:n]
        n_win = n
    n = mean.shape[1]
    ii, jj = np.triu_indices(n, k=1)
    n_pair = ii.shape[0]
    print(f"  windows={n_win} nodes={n} pairs={n_pair} cov={cov.shape}", flush=True)

    d_true, t_true, rel_true = pair_min_range(y[..., :3], ii, jj)
    d_pred, t_pred, rel_pred = pair_min_range(mean[..., :3], ii, jj)

    # CV Euler from last two history frames (raw i+24, i+25)
    cv = np.empty_like(mean)
    for b, i0 in enumerate(starts):
        cv[b] = euler_cv(eph[:, i0 + 25, :3], eph[:, i0 + 25, 3:], eph[:, i0 + 24, 3:], PRED, DT)
    d_cv, _, _ = pair_min_range(cv[..., :3], ii, jj)

    scr_star = screen_table(d_true, d_pred)
    scr_cv = screen_table(d_true, d_cv)

    s_t = S_T.get(cfg["name"])
    cov_cal = cov * s_t.reshape(1, 1, 12, 1, 1) if s_t is not None else None

    close = d_true < 50.0
    n_close = int(close.sum())
    print(f"  true dmin km: min={d_true.min():.4f} p50={np.median(d_true):.1f} n<1={int((d_true<1).sum())} n<5={int((d_true<5).sum())} n<25={int((d_true<25).sum())} n<50={n_close}", flush=True)

    def pcs_on_mask(mask, cov_use):
        wb, pb = np.where(mask)
        if wb.size == 0:
            return {}
        tca = t_pred[wb, pb]
        r = rel_pred[wb, pb]
        vi, vj = gather_at_tca(mean[..., 3:], t_pred, ii, jj)
        ci, cj = gather_at_tca(cov_use, t_pred, ii, jj)
        vi, vj = vi[wb, pb], vj[wb, pb]
        ci, cj = ci[wb, pb], cj[wb, pb]
        pc, speed, md2, r1, miss_b = pc_for_pairs(r, vi, vj, ci, cj, HBR_KM)
        # STK-like inflated isotropic 500 m for reference
        c_stk = np.eye(3)[None] * (0.5 ** 2)
        pc_stk, _, _, _, _ = pc_for_pairs(r, vi, vj, np.broadcast_to(c_stk, ci.shape), np.zeros_like(ci), HBR_KM)
        return {
            "n": int(wb.size),
            "pc": pc,
            "pc_stk500m": pc_stk,
            "speed_kms": speed,
            "md2_bplane": md2,
            "r1_bplane_km": r1,
            "miss_b_km": miss_b,
            "d_pred_km": d_pred[wb, pb],
            "d_true_km": d_true[wb, pb],
            "win": wb,
            "pair": pb,
            "tca": tca,
            "ii": ii[pb],
            "jj": jj[pb],
        }

    pack_raw = pcs_on_mask(close, cov)
    pack_cal = pcs_on_mask(close, cov_cal) if cov_cal is not None else None

    def pack_metrics(pack, y_true_d, prefix):
        if not pack:
            return {}
        pc = pack["pc"]
        y5 = pack["d_true_km"] < 5.0
        y1 = pack["d_true_km"] < 1.0
        out = {
            f"{prefix}_pc_mean_on_true_d<5km": float(pc[y5].mean()) if y5.any() else float("nan"),
            f"{prefix}_pc_max": float(pc.max()),
            f"{prefix}_pc_p99": float(np.percentile(pc, 99)),
            f"{prefix}_auprc_pc_vs_true_d<5km": auprc(y5.astype(np.int32), pc),
            f"{prefix}_auprc_pc_vs_true_d<1km": auprc(y1.astype(np.int32), pc) if y1.any() else float("nan"),
        }
        for thr in PC_ALERT:
            flag = np.zeros_like(d_true, dtype=bool)
            flag[pack["win"], pack["pair"]] = pack["pc"] >= thr
            out[f"{prefix}_alert_pc>={thr:g}"] = binary_prf(d_true < 5.0, flag)
        return out

    metrics = {
        "storm": cfg["name"],
        "n_windows": n_win,
        "n_nodes": n,
        "n_pairs": n_pair,
        "n_pair_windows": int(n_win * n_pair),
        "hbr_m": HBR_M,
        "true_dmin_km_min": float(d_true.min()),
        "true_dmin_km_p50": float(np.median(d_true)),
        "counts": {f"true_d<{d:g}km": int((d_true < d).sum()) for d in D_SCREEN_KM},
        "starnet_screen": scr_star,
        "euler_cv_screen": scr_cv,
        "pc_raw": pack_metrics(pack_raw, d_true, "raw"),
        "pc_cal": pack_metrics(pack_cal, d_true, "cal") if pack_cal else {"note": "no val s_t (11-02)"},
        "has_s_t": s_t is not None,
    }

    # Top true close approaches
    flat = np.argsort(d_true.ravel())[:25]
    rows = []
    for k in flat:
        b, p = np.unravel_index(k, d_true.shape)
        rec = {
            "storm": cfg["name"],
            "win": int(b),
            "start_t": int(starts[b]),
            "norad_i": int(norad[ii[p]]),
            "norad_j": int(norad[jj[p]]),
            "tca_step": int(t_true[b, p]),
            "d_true_m": float(d_true[b, p] * 1000),
            "d_pred_m": float(d_pred[b, p] * 1000),
            "d_cv_m": float(d_cv[b, p] * 1000),
            "tca_pred_step": int(t_pred[b, p]),
        }
        # map into close pack
        if pack_raw:
            m = (pack_raw["win"] == b) & (pack_raw["pair"] == p)
            if m.any():
                rec["pc_raw"] = float(pack_raw["pc"][m][0])
                rec["pc_stk500m"] = float(pack_raw["pc_stk500m"][m][0])
                rec["vrel_mps"] = float(pack_raw["speed_kms"][m][0] * 1000)
        if pack_cal:
            m = (pack_cal["win"] == b) & (pack_cal["pair"] == p)
            if m.any():
                rec["pc_cal"] = float(pack_cal["pc"][m][0])
        rows.append(rec)

    stk_rows = []
    if cfg.get("match_stk"):
        t0 = pd.Timestamp(cfg["t0"])
        df = pd.read_csv(ROOT / "STK_reference_dataset/labels/full_constellation_20240510_0512_labels.csv")
        df["tca"] = pd.to_datetime(df["tca_ref"], utc=True, errors="coerce")
        # test forecast coverage ~ last 46 min
        t_lo = t0 + pd.Timedelta(seconds=int(starts.min() + SEQ + 2) * DT)
        t_hi = t0 + pd.Timedelta(seconds=int(starts.max() + SEQ + PRED + 1) * DT)
        sub = df[(df.tca >= t_lo) & (df.tca < t_hi)].copy()
        n2i = {int(n): i for i, n in enumerate(norad)}
        pair_id = {(int(ii[k]), int(jj[k])): k for k in range(n_pair)}
        metrics["stk_t_lo"] = str(t_lo)
        metrics["stk_t_hi"] = str(t_hi)
        metrics["stk_n_events"] = int(len(sub))
        for _, ev in sub.iterrows():
            a, b = int(ev.primary_id), int(ev.secondary_id)
            if a not in n2i or b not in n2i:
                continue
            ia, ib = n2i[a], n2i[b]
            if ia > ib:
                ia, ib = ib, ia
            pid = pair_id.get((ia, ib))
            if pid is None:
                continue
            tca = ev.tca
            frame = int(round((tca - t0).total_seconds() / DT))
            # windows whose label span contains this frame
            # labels occupy raw [start+26, start+37]
            ok = (starts + SEQ + 2 <= frame) & (frame <= starts + SEQ + PRED + 1)
            if not ok.any():
                continue
            # pick window whose origin is nearest before TCA
            cand = np.where(ok)[0]
            recs_pc = []
            for w in cand:
                recs_pc.append(
                    {
                        "norad_i": min(a, b),
                        "norad_j": max(a, b),
                        "stk_tca": str(tca),
                        "stk_dmin_m": float(ev.min_range_ref_m),
                        "stk_pc": float(ev.pc_ref_analytic),
                        "stk_vrel_mps": float(ev.relative_velocity_ref_mps),
                        "win": int(w),
                        "d_true_m": float(d_true[w, pid] * 1000),
                        "d_pred_m": float(d_pred[w, pid] * 1000),
                        "d_cv_m": float(d_cv[w, pid] * 1000),
                    }
                )
            # keep closest-origin window (last start still covering TCA)
            best = recs_pc[int(np.argmax([r["win"] for r in recs_pc]))]
            if pack_raw:
                m = (pack_raw["win"] == best["win"]) & (pack_raw["pair"] == pid)
                if m.any():
                    best["pc_raw"] = float(pack_raw["pc"][m][0])
                    best["pc_stk500m"] = float(pack_raw["pc_stk500m"][m][0])
            if pack_cal:
                m = (pack_cal["win"] == best["win"]) & (pack_cal["pair"] == pid)
                if m.any():
                    best["pc_cal"] = float(pack_cal["pc"][m][0])
            stk_rows.append(best)
        if stk_rows:
            sd = np.array([r["d_pred_m"] - r["stk_dmin_m"] for r in stk_rows])
            metrics["stk_n_matched"] = len(stk_rows)
            metrics["stk_pred_minus_stk_dmin_mae_m"] = float(np.mean(np.abs([r["d_pred_m"] - r["d_true_m"] for r in stk_rows])))
            metrics["stk_hpop_minus_stk_dmin_mae_m"] = float(np.mean(np.abs([r["d_true_m"] - r["stk_dmin_m"] for r in stk_rows])))
            metrics["stk_closest_m"] = float(min(r["stk_dmin_m"] for r in stk_rows))

    print(f"  screen d<5km STAR-Net {scr_star['d<5km']}", flush=True)
    print(f"  screen d<25km STAR-Net {scr_star['d<25km']}", flush=True)
    return metrics, rows, stk_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    all_rows = []
    all_stk = []
    for cfg in RUNS:
        m, rows, stk = run_storm(cfg)
        all_metrics.append(m)
        all_rows.extend(rows)
        all_stk.extend(stk)
    (OUT / "conjunction_summary.json").write_text(json.dumps(all_metrics, indent=2, default=float))
    pd.DataFrame(all_rows).to_csv(OUT / "top_true_close_approaches.csv", index=False)
    if all_stk:
        pd.DataFrame(all_stk).to_csv(OUT / "stk_matched_20240510_test.csv", index=False)
    workspace_out = ROOT / "docs" / "conjunction_summary.json"
    workspace_out.write_text(json.dumps(all_metrics, indent=2, default=float))
    print("wrote", OUT)
    print("wrote", workspace_out)


if __name__ == "__main__":
    main()
