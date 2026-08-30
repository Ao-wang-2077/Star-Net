#!/usr/bin/env python3
"""Category-1 analyses from STAR-Net_现有数据可直接开展的分析清单.md.

No training. Adjacent-window metrics are recomputed from attn NPZ
(do not use CSV frobenius_to_previous / topk5_jaccard_to_previous).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/workspace")
AFS = Path("/L202500176/starnet")
GRAPH = AFS / "results" / "graphs"
CAL = AFS / "results" / "calibration"
RUNS = AFS / "results" / "runs"
DATA = ROOT / "data" / "stk_hpop_5s_prepared_d1"
OUT = Path("/workspace/analysis_export")
FIG = OUT / "figures"
TAB = OUT / "tables"
EPS = 1e-12

EVENTS = [
    {
        "event_id": "2024-05-10",
        "npz": GRAPH / "attention_test_lastframe_2024-05-10.npz",
        "snap": GRAPH / "attention_snapshots_2024-05-10.npz",
        "meta": DATA / "event_20240510_0512_meta.json",
        "pkl": DATA / "event_20240510_0512_data_all.pkl",
        "cal": CAL / "2024-05-10_calibration.json",
        "short": "05-10",
    },
    {
        "event_id": "2023-11-02",
        "npz": GRAPH / "attention_test_lastframe_2023-11-02.npz",
        "snap": GRAPH / "attention_snapshots_2023-11-02.npz",
        "meta": DATA / "event_20231102_1109_meta.json",
        "pkl": DATA / "event_20231102_1109_data_all.pkl",
        "cal": CAL / "2023-11-02_calibration.json",
        "short": "11-02",
    },
    {
        "event_id": "2024-10-07",
        "npz": GRAPH / "attention_test_lastframe_2024-10-07.npz",
        "snap": GRAPH / "attention_snapshots_2024-10-07.npz",
        "meta": DATA / "event_20241007_1015_meta.json",
        "pkl": DATA / "event_20241007_1015_data_all.pkl",
        "cal": CAL / "2024-10-07_calibration.json",
        "short": "10-07",
    },
]

ORBIT_DATES = [
    ("2023-11-02", DATA / "event_20231102_1109_data_all.pkl", DATA / "event_20231102_1109_meta.json"),
    ("2024-05-10", DATA / "event_20240510_0512_data_all.pkl", DATA / "event_20240510_0512_meta.json"),
    ("2024-05-11", DATA / "event_20240511_data_all.pkl", DATA / "event_20240511_meta.json"),
    ("2024-05-12", DATA / "event_20240512_data_all.pkl", DATA / "event_20240512_meta.json"),
    ("2024-10-07", DATA / "event_20241007_1015_data_all.pkl", DATA / "event_20241007_1015_meta.json"),
]

mpl.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 120,
    "savefig.dpi": 400,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
COLORS = {"2024-05-10": "#1f77b4", "2023-11-02": "#ff7f0e", "2024-10-07": "#2ca02c"}


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=400)
    plt.close(fig)


def pct(a, q):
    return float(np.percentile(a, q))


def summarize(arr, prefix=""):
    arr = np.asarray(arr, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    return {
        f"{prefix}n": int(arr.size),
        f"{prefix}mean": float(arr.mean()) if arr.size else np.nan,
        f"{prefix}median": float(np.median(arr)) if arr.size else np.nan,
        f"{prefix}iqr": float(pct(arr, 75) - pct(arr, 25)) if arr.size else np.nan,
        f"{prefix}p25": pct(arr, 25) if arr.size else np.nan,
        f"{prefix}p75": pct(arr, 75) if arr.size else np.nan,
        f"{prefix}p90": pct(arr, 90) if arr.size else np.nan,
    }


def row_normalize(a, eps=EPS):
    s = a.sum(axis=-1, keepdims=True)
    return a / np.clip(s, eps, None)


def mean_row_jsd(p, q, eps=EPS):
    p = row_normalize(np.clip(p, 0, None) + eps)
    q = row_normalize(np.clip(q, 0, None) + eps)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(p) - np.log(m)), axis=-1)
    kl_qm = np.sum(q * (np.log(q) - np.log(m)), axis=-1)
    return 0.5 * (kl_pm + kl_qm)


def rel_frobenius(a, b, eps=EPS):
    """||a-b||_F / (||b||_F + eps); a,b (..., N, N)."""
    d = a - b
    num = np.sqrt(np.sum(d * d, axis=(-2, -1)))
    den = np.sqrt(np.sum(b * b, axis=(-2, -1)))
    return num / (den + eps)


def cosine_mat(a, b, eps=EPS):
    av = a.reshape(*a.shape[:-2], -1)
    bv = b.reshape(*b.shape[:-2], -1)
    num = np.sum(av * bv, axis=-1)
    den = np.linalg.norm(av, axis=-1) * np.linalg.norm(bv, axis=-1)
    return num / np.clip(den, eps, None)


def topk_overlap(a, b, k):
    """Mean over nodes of |Topk(a) ∩ Topk(b)| / k. a,b (..., N, N)."""
    ta = np.argpartition(-a, kth=k - 1, axis=-1)[..., :k]
    tb = np.argpartition(-b, kth=k - 1, axis=-1)[..., :k]
    match = (ta[..., :, None] == tb[..., None, :]).any(axis=-1)
    return match.sum(axis=-1) / float(k)


def entropy_rows(a, eps=EPS):
    p = row_normalize(np.clip(a, 0, None) + eps)
    return -np.sum(p * np.log(p), axis=-1)


def neff_rows(a, eps=EPS):
    return np.exp(entropy_rows(a, eps))


def spearman_ci(x, y, n_boot=400, seed=0):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 10:
        return np.nan, (np.nan, np.nan), np.nan
    rho, pval = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    n = x.size
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        r, _ = stats.spearmanr(x[idx], y[idx])
        if np.isfinite(r):
            boots.append(r)
    boots = np.array(boots)
    return float(rho), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), float(pval)


def load_norads(meta_path):
    return [int(x) for x in json.loads(Path(meta_path).read_text())["norad_ids"]]


def check_attn(a, name):
    amin = float(np.min(a))
    amax = float(np.max(a))
    rs = a.sum(axis=-1)
    return {
        "name": name,
        "min": amin,
        "max": amax,
        "row_sum_mean": float(rs.mean()),
        "row_sum_min": float(rs.min()),
        "row_sum_max": float(rs.max()),
        "frac_neg": float((a < -1e-6).mean()),
        "nan": int(np.isnan(a).sum()),
    }


def analyze_event(cfg):
    eid = cfg["event_id"]
    print(f"==== {eid} ====", flush=True)
    z = np.load(cfg["npz"])
    attn = np.asarray(z["attn_out_lastframe"], dtype=np.float32)  # (W,H,N,N)
    train = np.asarray(z["train_mean_adj"], dtype=np.float32)
    z.close()
    W, H, N, _ = attn.shape
    chk = check_attn(attn, eid)
    print("  attn check", chk, flush=True)

    # A1 adjacent windows, all horizons
    a_t = attn[1:]
    a_tm = attn[:-1]
    df = rel_frobenius(a_t, a_tm)
    cos = cosine_mat(a_t, a_tm)
    jsd = mean_row_jsd(a_t, a_tm)
    ov3 = topk_overlap(a_t, a_tm, 3).mean(axis=-1)
    ov5 = topk_overlap(a_t, a_tm, 5).mean(axis=-1)
    ov10 = topk_overlap(a_t, a_tm, 10).mean(axis=-1)
    sw5 = 1.0 - ov5

    rows = []
    for h in range(H):
        rec = {"event_id": eid, "horizon_step": h + 1, "lead_time_s": 5 * (h + 1)}
        rec.update(summarize(df[:, h], "rel_frobenius_"))
        rec.update(summarize(jsd[:, h], "mean_row_jsd_"))
        rec.update(summarize(cos[:, h], "cosine_"))
        rec.update(summarize(1.0 - ov3[:, h], "swap3_"))
        rec.update(summarize(sw5[:, h], "swap5_"))
        rec.update(summarize(1.0 - ov10[:, h], "swap10_"))
        rows.append(rec)

    # A2 within-window vs step 1
    a1 = attn[:, 0]
    a12 = attn[:, -1]
    df_h = rel_frobenius(attn, a1[:, None])  # (W,H)
    jsd_h = np.stack([mean_row_jsd(attn[:, h], a1) for h in range(H)], axis=1)
    ent = entropy_rows(attn).mean(axis=-1)  # (W,H)
    sl = np.einsum("whii->wh", attn) / N
    neff = neff_rows(attn).mean(axis=-1)
    offmax = attn.copy()
    idx = np.arange(N)
    offmax[..., idx, idx] = 0
    max_off = offmax.max(axis=-1).mean(axis=-1)

    hrows = []
    for h in range(H):
        rec = {"event_id": eid, "horizon_step": h + 1, "lead_time_s": 5 * (h + 1)}
        rec.update(summarize(df_h[:, h], "relF_to_step1_"))
        rec.update(summarize(jsd_h[:, h], "jsd_to_step1_"))
        rec.update(summarize(ent[:, h], "entropy_"))
        rec.update(summarize(sl[:, h], "selfloop_"))
        rec.update(summarize(neff[:, h], "neff_"))
        rec.update(summarize(max_off[:, h], "max_offdiag_"))
        rec.update(summarize(sw5[:, h] if h < sw5.shape[1] else sw5[:, 0], "adj_swap5_"))
        hrows.append(rec)

    # A4/diagnostics at step 1 vs train mean
    jsd_train = mean_row_jsd(a1, train[None])
    df_train = rel_frobenius(a1, train[None])

    # A5 node heterogeneity at step 1
    a_s1 = attn[:, 0]  # (W,N,N)
    node_ent = entropy_rows(a_s1)  # (W,N)
    node_sl = np.einsum("wii->wi", a_s1)
    node_neff = neff_rows(a_s1)
    off = a_s1.copy()
    off[:, idx, idx] = 0
    node_maxoff = off.max(axis=-1)
    ov5_node = topk_overlap(a_s1[1:], a_s1[:-1], 5)  # (W-1,N)
    node_tab = pd.DataFrame({
        "event_id": eid,
        "node_index": np.arange(N),
        "entropy_mean": node_ent.mean(0),
        "entropy_std": node_ent.std(0),
        "entropy_iqr": np.percentile(node_ent, 75, 0) - np.percentile(node_ent, 25, 0),
        "selfloop_mean": node_sl.mean(0),
        "selfloop_std": node_sl.std(0),
        "max_offdiag_mean": node_maxoff.mean(0),
        "max_offdiag_std": node_maxoff.std(0),
        "neff_mean": node_neff.mean(0),
        "neff_std": node_neff.std(0),
        "swap5_mean": ov5_node.mean(0) * 0 + (1.0 - ov5_node).mean(0),
        "swap5_iqr": (np.percentile(1.0 - ov5_node, 75, 0) - np.percentile(1.0 - ov5_node, 25, 0)),
    })

    # A5 edge IQR at step 1 (upper triangle + diag)
    q75 = np.percentile(a_s1, 75, axis=0)
    q25 = np.percentile(a_s1, 25, axis=0)
    edge_iqr = q75 - q25
    edge_mean = a_s1.mean(0)
    edge_std = a_s1.std(0)
    support = (train > 0) | (edge_mean > 1e-6)
    cv = edge_std / np.clip(edge_mean, EPS, None)
    i_idx, j_idx = np.where(support)
    edge_tab = pd.DataFrame({
        "event_id": eid,
        "i": i_idx,
        "j": j_idx,
        "mean": edge_mean[i_idx, j_idx],
        "std": edge_std[i_idx, j_idx],
        "iqr": edge_iqr[i_idx, j_idx],
        "cv": cv[i_idx, j_idx],
        "is_self": i_idx == j_idx,
    })

    # keep step-1 series for plots
    series = {
        "rel_frobenius_step1": df[:, 0],
        "swap5_step1": sw5[:, 0],
        "swap3_step1": (1.0 - ov3)[:, 0],
        "swap10_step1": (1.0 - ov10)[:, 0],
        "jsd_adj_step1": jsd[:, 0],
        "cosine_step1": cos[:, 0],
        "entropy_by_h": ent,
        "selfloop_by_h": sl,
        "relF_to_step1": df_h,
        "jsd_to_step1": jsd_h,
        "jsd_to_train_step1": jsd_train,
        "train": train,
        "N": N,
        "W": W,
        "H": H,
        "check": chk,
        "edge_iqr_flat": edge_iqr[support],
        "df_h12": rel_frobenius(a12, a1),
    }
    return {
        "a1_rows": rows,
        "a2_rows": hrows,
        "node_tab": node_tab,
        "edge_tab": edge_tab,
        "series": series,
        "train": train,
        "N": N,
    }


def plot_a1(all_series):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for eid, s in all_series.items():
        c = COLORS[eid]
        for ax, key, xlabel in [
            (axes[0], "rel_frobenius_step1", r"Adjacent-window relative Frobenius $D_F$ (step 1)"),
            (axes[1], "swap5_step1", r"Top-5 neighbor swap rate $R_5$ (step 1)"),
        ]:
            v = np.sort(s[key])
            y = np.linspace(0, 1, v.size, endpoint=False)
            ax.plot(v, y, color=c, lw=1.6, label=eid)
            ax.axvline(np.median(v), color=c, ls=":", lw=0.9, alpha=0.8)
    axes[0].set_xlabel(r"$D_F(t,1)=\|A_{t,1}-A_{t-1,1}\|_F/(\|A_{t-1,1}\|_F+\epsilon)$")
    axes[1].set_xlabel(r"$R_5=1-\mathrm{mean}_i |T_i^{(5)}(t)\cap T_i^{(5)}(t-1)|/5$")
    for ax in axes:
        ax.set_ylabel("ECDF")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False)
    axes[0].set_title("Global template is stable")
    axes[1].set_title("Local neighbor ranking still moves")
    fig.suptitle("A1  Adjacent test-window attention change  (horizon step 1, true history)", y=1.02)
    savefig(fig, "fig_A1_adjacent_window_ecdf")

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    labels = list(all_series)
    data_f = [all_series[e]["rel_frobenius_step1"] for e in labels]
    data_s = [all_series[e]["swap5_step1"] for e in labels]
    bp_kw = dict(patch_artist=True, medianprops=dict(color="black", lw=1.2),
                 flierprops=dict(marker=".", ms=2, alpha=0.3))
    b1 = axes[0].boxplot(data_f, tick_labels=[e.replace("2024-", "").replace("2023-", "") for e in labels], **bp_kw)
    b2 = axes[1].boxplot(data_s, tick_labels=[e.replace("2024-", "").replace("2023-", "") for e in labels], **bp_kw)
    for b, color_keys in ((b1, labels), (b2, labels)):
        for patch, eid in zip(b["boxes"], color_keys):
            patch.set_facecolor(COLORS[eid])
            patch.set_alpha(0.55)
    axes[0].set_ylabel(r"$D_F$ (step 1)")
    axes[1].set_ylabel(r"$R_5$ (step 1)")
    axes[0].set_title("Relative Frobenius")
    axes[1].set_title("Top-5 swap rate")
    fig.suptitle("A1  Adjacent-window distributions  (median line; boxes = IQR)", y=1.02)
    savefig(fig, "fig_A1_adjacent_window_box")


def plot_a2(all_series):
    steps = np.arange(1, 13)
    lead = 5 * steps
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35))
    metrics = [
        ("entropy_by_h", "Mean row entropy", axes[0]),
        ("selfloop_by_h", "Mean self-loop weight", axes[1]),
        ("relF_to_step1", r"Relative $D_F$ to step 1", axes[2]),
    ]
    for key, ylab, ax in metrics:
        for eid, s in all_series.items():
            arr = s[key]  # (W,H)
            mu = arr.mean(0)
            lo, hi = np.percentile(arr, [25, 75], axis=0)
            ax.plot(lead, mu, color=COLORS[eid], lw=1.6, label=eid)
            ax.fill_between(lead, lo, hi, color=COLORS[eid], alpha=0.15, lw=0)
        ax.set_xlabel("Lead time (s)")
        ax.set_ylabel(ylab)
        ax.set_xticks(lead)
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("A2  Within-window horizon evolution  (mean; band = P25–P75 over 540 test windows)", y=1.03)
    savefig(fig, "fig_A2_horizon_evolution")


def plot_a3():
    index = pd.read_csv(GRAPH / "attention_snapshot_index.csv")
    for cfg in EVENTS:
        eid = cfg["event_id"]
        z = np.load(cfg["snap"])
        train = np.asarray(np.load(cfg["npz"])["train_mean_adj"], dtype=np.float32)
        keys = {
            "p10": f"{eid}_p10_residual_rms_attention_step1",
            "p90": f"{eid}_p90_residual_rms_attention_step1",
            "p50": f"{eid}_p50_residual_rms_attention_step1",
            "jsd": f"{eid}_max_jsd_to_train_mean_attention_step1",
            "p10_s12": f"{eid}_p10_residual_rms_attention_step12",
            "p90_s12": f"{eid}_p90_residual_rms_attention_step12",
        }
        a_p10 = np.asarray(z[keys["p10"]], dtype=np.float32)
        a_p90 = np.asarray(z[keys["p90"]], dtype=np.float32)
        a_p50 = np.asarray(z[keys["p50"]], dtype=np.float32)
        a_jsd = np.asarray(z[keys["jsd"]], dtype=np.float32)
        a_p90_s12 = np.asarray(z[keys["p90_s12"]], dtype=np.float32)
        N = a_p90.shape[0]

        def topk_bin(a, k=5):
            t = np.argpartition(-a, kth=k - 1, axis=-1)[:, :k]
            b = np.zeros_like(a)
            rows = np.arange(N)[:, None]
            b[rows, t] = 1
            return b

        d_p90 = a_p90 - train
        d_p10 = a_p10 - train
        d_s = a_p90_s12 - a_p90
        vmax = np.percentile(np.abs(np.concatenate([d_p90.ravel(), d_p10.ravel()])), 99)
        vmax = max(float(vmax), 1e-4)

        fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.2))
        im0 = axes[0, 0].imshow(a_p90, cmap="viridis", vmin=0, vmax=np.percentile(a_p90, 99.5))
        axes[0, 0].set_title(f"{eid}  P90 residual  $A_{{w,1}}$")
        fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)
        im1 = axes[0, 1].imshow(d_p90, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[0, 1].set_title(r"$A_{w,1}-\bar A_{\mathrm{train}}$  (P90)")
        fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)
        im2 = axes[0, 2].imshow(d_p10, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[0, 2].set_title(r"$A_{w,1}-\bar A_{\mathrm{train}}$  (P10)")
        fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

        b90 = topk_bin(a_p90, 5)
        b10 = topk_bin(a_p10, 5)
        gain = np.clip(b90 - b10, 0, 1)
        loss = np.clip(b10 - b90, 0, 1)
        rgb = np.zeros((N, N, 3))
        rgb[..., 0] = gain
        rgb[..., 2] = loss
        axes[1, 0].imshow(rgb, interpolation="nearest")
        axes[1, 0].set_title("Top-5: P90 add (red) / P10-only (blue)")

        ds_v = np.percentile(np.abs(d_s), 99)
        ds_v = max(float(ds_v), 1e-4)
        ims = axes[1, 1].imshow(d_s, cmap="RdBu_r", vmin=-ds_v, vmax=ds_v)
        axes[1, 1].set_title(r"P90 window  $A_{12}-A_{1}$")
        fig.colorbar(ims, ax=axes[1, 1], fraction=0.046)

        # local 24 nodes with largest |diff| row L1
        score = np.abs(d_p90).sum(1) + np.abs(d_p90).sum(0)
        keep = np.argsort(score)[-24:]
        keep = np.sort(keep)
        loc = d_p90[np.ix_(keep, keep)]
        lv = np.max(np.abs(loc)) if loc.size else 1e-4
        iml = axes[1, 2].imshow(loc, cmap="RdBu_r", vmin=-lv, vmax=lv)
        axes[1, 2].set_title("P90−train, 24 highest-change nodes")
        fig.colorbar(iml, ax=axes[1, 2], fraction=0.046)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"A3  Attention snapshots  {eid}  (same diverging scale on difference panels of a row)", y=1.01)
        savefig(fig, f"fig_A3_snapshots_{eid}")
        z.close()


def plot_a4(trains, norads):
    ids = [c["event_id"] for c in EVENTS]
    common = set(norads[ids[0]])
    for e in ids[1:]:
        common &= set(norads[e])
    common = sorted(common)
    aligned = {}
    for e in ids:
        order = {nid: i for i, nid in enumerate(norads[e])}
        idx = np.array([order[n] for n in common])
        aligned[e] = trains[e][np.ix_(idx, idx)]

    n = len(ids)
    pear = np.zeros((n, n))
    spear = np.zeros((n, n))
    cos = np.zeros((n, n))
    jsd = np.zeros((n, n))
    ov5 = np.zeros((n, n))
    for i, e1 in enumerate(ids):
        for j, e2 in enumerate(ids):
            a, b = aligned[e1], aligned[e2]
            pear[i, j] = stats.pearsonr(a.ravel(), b.ravel()).statistic
            spear[i, j] = stats.spearmanr(a.ravel(), b.ravel()).statistic
            cos[i, j] = cosine_mat(a[None], b[None])[0]
            jsd[i, j] = float(mean_row_jsd(a[None], b[None]).mean())
            ov5[i, j] = float(topk_overlap(a[None], b[None], 5).mean())

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5))
    for ax, mat, title, fmt in [
        (axes[0], pear, "Pearson (common NORAD)", "{:.3f}"),
        (axes[1], cos, "Cosine (common NORAD)", "{:.4f}"),
        (axes[2], ov5, "Top-5 overlap (common NORAD)", "{:.3f}"),
    ]:
        im = ax.imshow(mat, cmap="Blues", vmin=mat.min() * 0.98 if mat.min() > 0.9 else 0, vmax=1)
        ax.set_xticks(range(n), [e[-5:] for e in ids])
        ax.set_yticks(range(n), [e[-5:] for e in ids])
        ax.set_title(title)
        for ii in range(n):
            for jj in range(n):
                ax.text(jj, ii, fmt.format(mat[ii, jj]), ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(f"A4  Train-mean attention graphs on {len(common)} shared NORAD IDs", y=1.03)
    savefig(fig, "fig_A4_mean_graph_similarity")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    sl_data, ne_data = [], []
    for e in ids:
        a = aligned[e]
        sl_data.append(np.diag(a))
        ne_data.append(neff_rows(a[None])[0])
    b1 = axes[0].boxplot(sl_data, tick_labels=[e[-5:] for e in ids], patch_artist=True,
                         medianprops=dict(color="black"))
    b2 = axes[1].boxplot(ne_data, tick_labels=[e[-5:] for e in ids], patch_artist=True,
                         medianprops=dict(color="black"))
    for b, labs in ((b1, ids), (b2, ids)):
        for p, e in zip(b["boxes"], labs):
            p.set_facecolor(COLORS[e]); p.set_alpha(0.55)
    axes[0].set_ylabel("Self-loop weight")
    axes[1].set_ylabel(r"Effective neighbors $N_{\mathrm{eff}}$")
    axes[0].set_title("Self-loop (aligned nodes)")
    axes[1].set_title("Effective neighborhood size")
    fig.suptitle("A4  Node-level routing concentration on the shared constellation", y=1.02)
    savefig(fig, "fig_A4_selfloop_neff")

    sim_rows = []
    for i, e1 in enumerate(ids):
        for j, e2 in enumerate(ids):
            sim_rows.append({
                "event_a": e1, "event_b": e2, "n_common": len(common),
                "pearson": pear[i, j], "spearman": spear[i, j],
                "cosine": cos[i, j], "mean_row_jsd": jsd[i, j], "top5_overlap": ov5[i, j],
            })
    return pd.DataFrame(sim_rows), common


def plot_a5(node_all, edge_iqrs, all_series):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for eid in COLORS:
        d = node_all[node_all.event_id == eid]
        axes[0].scatter(d["selfloop_std"], d["swap5_mean"], s=8, alpha=0.45, color=COLORS[eid], label=eid)
    axes[0].set_xlabel("Self-loop std across windows")
    axes[0].set_ylabel("Mean Top-5 swap rate")
    axes[0].set_title("Node heterogeneity (step 1)")
    axes[0].legend(frameon=False, markerscale=1.6)

    for eid, flat in edge_iqrs.items():
        v = np.sort(flat)
        y = np.linspace(0, 1, v.size, endpoint=False)
        axes[1].plot(v, y, color=COLORS[eid], lw=1.5, label=eid)
    axes[1].set_xlabel("Edge-weight IQR across 540 windows")
    axes[1].set_ylabel("CDF")
    axes[1].set_title("Supported-edge variability")
    axes[1].legend(frameon=False)
    fig.suptitle("A5  Where the dynamics live: nodes and edges  (horizon step 1)", y=1.02)
    savefig(fig, "fig_A5_heterogeneity")


def plot_a6():
    df = pd.read_csv(GRAPH / "attention_window_summary.csv")
    s1 = df[df.horizon_step == 1].copy()
    pairs = [
        ("mean_attention_entropy", "Attention entropy"),
        ("mean_self_loop_weight", "Self-loop weight"),
        ("max_offdiag", "Max off-diagonal weight"),
        ("jsd_to_train_mean", "JSD to train-mean graph"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.0))
    rows = []
    rng = np.random.default_rng(0)
    for ax, (col, ylab) in zip(axes.ravel(), pairs):
        for eid in COLORS:
            g = s1[s1.event_id == eid]
            x = g["input_residual_rms_m"].to_numpy()
            y = g[col].to_numpy()
            # subsample scatter
            if x.size > 400:
                idx = rng.choice(x.size, 400, replace=False)
            else:
                idx = np.arange(x.size)
            ax.scatter(x[idx], y[idx], s=6, alpha=0.35, color=COLORS[eid], label=eid)
            # quantile bins
            qs = np.quantile(x, np.linspace(0, 1, 8))
            qs[0] -= 1e-6
            cents, mus = [], []
            for lo, hi in zip(qs[:-1], qs[1:]):
                m = (x >= lo) & (x <= hi)
                if m.sum() >= 8:
                    cents.append(0.5 * (lo + hi))
                    mus.append(y[m].mean())
            ax.plot(cents, mus, color=COLORS[eid], lw=1.7)
            rho, ci, p = spearman_ci(x, y, n_boot=300, seed=1)
            rows.append({
                "event_id": eid, "y": col, "spearman_rho": rho,
                "ci95_lo": ci[0], "ci95_hi": ci[1], "p_value": p, "n": int(x.size),
            })
        ax.set_xlabel("Input residual RMS (m)")
        ax.set_ylabel(ylab)
    axes[0, 0].legend(frameon=False, loc="best")
    fig.suptitle("A6  Residual RMS vs attention stats  (step 1 only; line = binned mean)", y=1.01)
    savefig(fig, "fig_A6_residual_attention")
    return pd.DataFrame(rows), s1


def plot_a7():
    series = {}
    summary = []
    for date, pkl, meta in ORBIT_DATES:
        arr = pickle.loads(Path(pkl).read_bytes())
        if isinstance(arr, dict):
            arr = arr.get("data", arr.get("pv", next(iter(arr.values()))))
        arr = np.asarray(arr)
        # (N,T,6) km, km/s
        p = arr[:, :, :3]
        v = arr[:, :, 3:]
        dt = 5.0
        rp = p[:, 1:, :] - (p[:, :-1, :] + dt * v[:, :-1, :])
        # velocity residual vs constant accel
        a = v[:, 1:, :] - v[:, :-1, :]
        rv = v[:, 2:, :] - (v[:, 1:-1, :] + a[:, :-1, :])
        pos_rms = np.sqrt((rp ** 2).sum(-1)).mean(0) * 1000.0  # m
        vel_rms = np.sqrt((rv ** 2).sum(-1)).mean(0) * 1000.0  # m/s
        t_pos = np.arange(pos_rms.size) * dt
        series[date] = (t_pos, pos_rms, vel_rms)
        summary.append({
            "date": date, "n_sat": int(arr.shape[0]), "n_times": int(arr.shape[1]),
            "pos_euler_rms_mean_m": float(pos_rms.mean()),
            "pos_euler_rms_p90_m": float(np.percentile(pos_rms, 90)),
            "vel_euler_rms_mean_mps": float(vel_rms.mean()),
        })

    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.6), sharex=True)
    cmap = {
        "2023-11-02": "#ff7f0e", "2024-05-10": "#1f77b4", "2024-05-11": "#9467bd",
        "2024-05-12": "#8c564b", "2024-10-07": "#2ca02c",
    }
    for date, (t, pos, vel) in series.items():
        axes[0].plot(t / 60.0, pos, color=cmap[date], lw=1.1, label=date)
        t_v = t[: vel.size] / 60.0
        axes[1].plot(t_v, vel, color=cmap[date], lw=1.1, label=date)
    for ax in axes:
        ax.axvspan(0, 240, color="0.85", alpha=0.35, zorder=0)
    axes[0].set_ylabel("Position Euler residual RMS (m)")
    axes[1].set_ylabel("Velocity Euler residual RMS (m/s)")
    axes[1].set_xlabel("Minutes from 04:00 UTC")
    axes[0].legend(frameon=False, ncol=3)
    axes[0].set_title("A7  Constellation-mean Euler residual  (paper window 04:00–08:00 UTC shaded)")
    savefig(fig, "fig_A7_orbit_residual")

    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    dates = [s["date"] for s in summary]
    ax.bar(dates, [s["pos_euler_rms_mean_m"] for s in summary], color=[cmap[d] for d in dates])
    ax.set_ylabel("Mean position Euler residual RMS (m)")
    ax.set_title("A7  Event-level residual magnitude (not a geomagnetic causal plot)")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "fig_A7_orbit_residual_bars")
    return pd.DataFrame(summary)


def plot_a8():
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.45), sharey=False)
    for ax, cfg in zip(axes, EVENTS):
        o = json.loads(Path(cfg["cal"]).read_text())
        st = o["test_val_step_st"]
        lead, err, r1, cov95 = [], [], [], []
        for h in range(1, 13):
            lead.append(5 * h)
            err.append(st[f"step{h}_error_m"])
            r1.append(st[f"step{h}_radius_1sig_m"])
            cov95.append(st[f"step{h}_cov95"])
            rows.append({
                "event_id": cfg["event_id"], "horizon_step": h, "lead_time_s": 5 * h,
                "error_m": st[f"step{h}_error_m"],
                "radius_1sig_m": st[f"step{h}_radius_1sig_m"],
                "cov50": st[f"step{h}_cov50"],
                "cov95": st[f"step{h}_cov95"],
                "nll": st[f"step{h}_nll"],
                "md2": st[f"step{h}_md2"],
            })
        ax.plot(lead, err, color=COLORS[cfg["event_id"]], lw=1.7, label="position error")
        ax.plot(lead, r1, color=COLORS[cfg["event_id"]], lw=1.7, ls="--", label="1σ radius after $s_t$")
        ax.set_xlabel("Lead time (s)")
        ax.set_title(cfg["event_id"])
        ax.set_xticks(lead[::2])
    axes[0].set_ylabel("metres")
    axes[0].legend(frameon=False)
    fig.suptitle("A8  Error vs calibrated 1σ radius  (val-only per-step $s_t$; test set)", y=1.03)
    savefig(fig, "fig_A8_error_radius")
    return pd.DataFrame(rows)


def plot_a9():
    # STAR-Net stepwise from UQ metrics; baselines only mean + step12
    step_star = {}
    for cfg in EVENTS:
        mid = {
            "2024-05-10": "starnet_unc_stk5s_20240510_d1_n163_seed0_nllfix",
            "2023-11-02": "starnet_unc_stk5s_20231102_d1_n163_seed0_nllfix",
            "2024-10-07": "starnet_unc_stk5s_20241007_d1_n161_seed0_nllfix",
        }[cfg["event_id"]]
        o = json.loads((RUNS / mid / "metrics.json").read_text())
        step_star[cfg["event_id"]] = np.array([o[f"step{h}_error_m"] for h in range(1, 12)] + [o["step12_error_m"]])

    point = []
    for d in RUNS.iterdir():
        mj = d / "metrics.json"
        if not mj.exists():
            continue
        o = json.loads(mj.read_text())
        if "mean_position_error_m" not in o and "mean_error_m" not in o:
            continue
        mean = o.get("mean_position_error_m", o.get("mean_error_m"))
        s12 = o.get("step12_position_error_m", o.get("step12_error_m"))
        ds = o.get("dataset", "")
        ev = {"stk5s_20240510_d1": "2024-05-10", "stk5s_20231102_d1": "2023-11-02",
              "stk5s_20241007_d1": "2024-10-07"}.get(ds)
        if ev is None:
            continue
        model = o.get("model", d.name.split("_")[0])
        gm = str(o.get("graph_mode", ""))
        if "ggat" in d.name or gm == "gat":
            model = "gcn_gat"
        elif model == "gcnlstm":
            model = "gcn_eu"
        if "joint" in d.name:
            model = "starnet_joint"
        if "nocat" in d.name:
            model = "starnet_nocat"
        if "unc" in d.name:
            continue
        point.append({"event_id": ev, "model": model, "mean_m": mean, "step12_m": s12,
                      "run": d.name})

    pdf = pd.DataFrame(point)
    lead = 5 * np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for eid, y in step_star.items():
        ax.plot(lead, y, color=COLORS[eid], lw=1.7, marker="o", ms=3.5, label=eid)
        slope = (y[-1] - y[0]) / 55.0
        ax.text(61, y[-1], f"{slope:.3f} m/s", color=COLORS[eid], va="center", fontsize=8)
    ax.set_xlabel("Lead time (s)")
    ax.set_ylabel("STAR-Net position error (m)")
    ax.legend(frameon=False)
    ax.set_title("A9  STAR-Net error growth (frozen stage-1; seed 0)")
    savefig(fig, "fig_A9_starnet_error_growth")

    derived = []
    for eid, y in step_star.items():
        auec = float(np.trapezoid(y, lead) if hasattr(np, "trapezoid") else np.trapz(y, lead))
        slope = float((y[-1] - y[0]) / 55.0)
        early, mid, late = float(y[:4].mean()), float(y[4:8].mean()), float(y[8:].mean())
        derived.append({
            "event_id": eid, "slope_m_per_s": slope, "auec_m_s": auec,
            "early_5_20s_m": early, "mid_25_40s_m": mid, "late_45_60s_m": late,
            "step1_m": float(y[0]), "step12_m": float(y[-1]),
        })
        # relative vs LSTM mean/step12 if present
        lstm = pdf[(pdf.event_id == eid) & (pdf.model == "lstm")]
        star = pdf[(pdf.event_id == eid) & (pdf.model == "starnet")]
        if len(lstm) and len(star):
            derived[-1]["rel_improve_mean_vs_lstm"] = 1.0 - float(star.mean_m.iloc[0] / lstm.mean_m.iloc[0])
            derived[-1]["rel_improve_step12_vs_lstm"] = 1.0 - float(star.step12_m.iloc[0] / lstm.step12_m.iloc[0])
    return pdf, pd.DataFrame(derived)


def diagnostics_table(a1, a2):
    d1 = a1[a1.horizon_step == 1]
    d2 = a2[a2.horizon_step == 1]
    out = d1.merge(d2, on=["event_id", "horizon_step", "lead_time_s"], suffixes=("", "_h"))
    cols = [
        "event_id",
        "entropy_median", "entropy_iqr",
        "neff_median", "neff_iqr",
        "selfloop_median", "selfloop_iqr",
        "rel_frobenius_median", "rel_frobenius_iqr", "rel_frobenius_p90",
        "swap5_median", "swap5_iqr", "swap5_p90",
        "swap3_median", "swap10_median",
        "mean_row_jsd_median", "cosine_median",
    ]
    # rename
    tab = pd.DataFrame({
        "event_id": d1.event_id,
        "entropy_median": d2.entropy_median,
        "entropy_iqr": d2.entropy_iqr,
        "neff_median": d2.neff_median,
        "neff_iqr": d2.neff_iqr,
        "selfloop_median": d2.selfloop_median,
        "selfloop_iqr": d2.selfloop_iqr,
        "relF_adj_median": d1.rel_frobenius_median,
        "relF_adj_iqr": d1.rel_frobenius_iqr,
        "relF_adj_p90": d1.rel_frobenius_p90,
        "swap5_median": d1.swap5_median,
        "swap5_iqr": d1.swap5_iqr,
        "swap5_p90": d1.swap5_p90,
        "swap3_median": d1.swap3_median,
        "swap10_median": d1.swap10_median,
        "row_jsd_adj_median": d1.mean_row_jsd_median,
        "cosine_adj_median": d1.cosine_median,
    })
    return tab


def write_node_order():
    rows = []
    for cfg in EVENTS:
        nids = load_norads(cfg["meta"])
        for i, nid in enumerate(nids):
            rows.append({"event_id": cfg["event_id"], "node_index": i, "norad_id": nid, "satellite_id": nid})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "node_order_all_events.csv", index=False)
    return {cfg["event_id"]: load_norads(cfg["meta"]) for cfg in EVENTS}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    norads = write_node_order()

    a1_all, a2_all, node_all = [], [], []
    all_series, trains, edge_iqrs = {}, {}, {}
    checks = []
    for cfg in EVENTS:
        r = analyze_event(cfg)
        a1_all.extend(r["a1_rows"])
        a2_all.extend(r["a2_rows"])
        node_all.append(r["node_tab"])
        r["edge_tab"].to_csv(TAB / f"A5_edges_{cfg['event_id']}.csv", index=False)
        all_series[cfg["event_id"]] = r["series"]
        trains[cfg["event_id"]] = r["train"]
        edge_iqrs[cfg["event_id"]] = r["series"]["edge_iqr_flat"]
        checks.append(r["series"]["check"])

    a1 = pd.DataFrame(a1_all)
    a2 = pd.DataFrame(a2_all)
    nodes = pd.concat(node_all, ignore_index=True)
    a1.to_csv(TAB / "A1_adjacent_window_by_horizon.csv", index=False)
    a2.to_csv(TAB / "A2_horizon_evolution.csv", index=False)
    nodes.to_csv(TAB / "A5_node_heterogeneity.csv", index=False)
    pd.DataFrame(checks).to_csv(TAB / "attn_integrity_check.csv", index=False)

    diag = diagnostics_table(a1, a2)
    diag.to_csv(TAB / "attention_diagnostics_step1.csv", index=False)

    plot_a1(all_series)
    plot_a2(all_series)
    plot_a3()
    sim, common = plot_a4(trains, norads)
    sim.to_csv(TAB / "A4_cross_event_similarity.csv", index=False)
    Path(TAB / "A4_common_norad.txt").write_text("\n".join(map(str, common)))
    plot_a5(nodes, edge_iqrs, all_series)
    a6, _ = plot_a6()
    a6.to_csv(TAB / "A6_residual_spearman.csv", index=False)
    a7 = plot_a7()
    a7.to_csv(TAB / "A7_orbit_residual_summary.csv", index=False)
    a8 = plot_a8()
    a8.to_csv(TAB / "A8_error_radius_by_step.csv", index=False)
    point, derived = plot_a9()
    point.to_csv(TAB / "A9_point_forecast_runs.csv", index=False)
    derived.to_csv(TAB / "A9_starnet_derived.csv", index=False)

    print("wrote", OUT)
    print(diag.to_string(index=False))
    print(a6.to_string(index=False))
    print(derived.to_string(index=False))


if __name__ == "__main__":
    main()
