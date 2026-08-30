#!/usr/bin/env python3
"""Val-only s_t calibration (all three storms) + test-set per-step GAT snapshots.

11-02 UQ training already used val NLL for early stopping; this script dumps
validation covariances and fits s_t = mean(d_M,t^2)/3, then evaluates test
coverage with eps=1e-12. Attention is the output-layer attn_out on the last
frame of the current AR window (step 0 = true history).
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("GCNLSTM_ROOT", "/workspace"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite"))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite" / "scripts"))

from config import (  # noqa: E402
    DATASETS,
    DATASET_DT_S,
    GAT_HID,
    GAT_OUT,
    HIDDEN,
    LSTM_LAYERS,
    NHEADS,
    PRED_LEN,
    SEQ_LEN,
    THRESHOLD,
)
from metrics_calibration import (  # noqa: E402
    CHI2_3,
    coverage_ece,
    empirical_coverage,
    mahalanobis_sq,
    nll_gaussian,
)
from model import GATLSTM, GATLSTMunc  # noqa: E402
from train_multiseed import (  # noqa: E402
    build_adj,
    make_loaders_strict,
    set_seed,
)
from train_uncertainty import (  # noqa: E402
    attach_starnet_forward,
    attach_unc_forward,
    dump_stage1_means,
    eval_unc,
    make_unc_loader,
)

AFS = Path("/L202500176/starnet")
OUT_CAL = AFS / "results" / "calibration"
OUT_GRAPH = AFS / "results" / "graphs"
DT = 5.0
EPS_CAL = 1e-12
CHI50 = CHI2_3[0.50]
CHI95 = CHI2_3[0.95]

STORMS = [
    {
        "event_id": "2024-05-10",
        "dataset": "stk5s_20240510_d1",
        "nodes": 163,
        "stage1": AFS / "results/runs/starnet_stk5s_20240510_d1_n163_seed0_strict",
        "unc": AFS / "results/runs/starnet_unc_stk5s_20240510_d1_n163_seed0_nllfix",
        "t0": "2024-05-10T04:00:00Z",
    },
    {
        "event_id": "2023-11-02",
        "dataset": "stk5s_20231102_d1",
        "nodes": 163,
        "stage1": AFS / "results/runs/starnet_stk5s_20231102_d1_n163_seed0_strict",
        "unc": AFS / "results/runs/starnet_unc_stk5s_20231102_d1_n163_seed0_nllfix",
        "t0": "2023-11-02T04:00:00Z",
    },
    {
        "event_id": "2024-10-07",
        "dataset": "stk5s_20241007_d1",
        "nodes": 161,
        "stage1": AFS / "results/runs/starnet_stk5s_20241007_d1_n161_seed0_strict",
        "unc": AFS / "results/runs/starnet_unc_stk5s_20241007_d1_n161_seed0_nllfix",
        "t0": "2024-10-07T04:00:00Z",
    },
]


def log(msg: str) -> None:
    print(msg, flush=True)


def radius_m(cov: torch.Tensor, eps: float = EPS_CAL) -> torch.Tensor:
    eye = torch.eye(3, dtype=cov.dtype, device=cov.device)
    c = cov + eps * eye
    det = torch.linalg.det(c).clamp_min(1e-30)
    return det.pow(1.0 / 6.0) * 1000.0


def pack_metrics(mean, cov, y, eps=EPS_CAL) -> dict:
    md2 = mahalanobis_sq(y, mean, cov, eps=eps)
    nll = nll_gaussian(y, mean, cov, eps=eps)
    err = torch.sqrt(((y[..., :3] - mean[..., :3]) ** 2).sum(-1)) * 1000.0
    r1 = radius_m(cov, eps=eps)
    out = {
        "n_samples": int(md2.numel()),
        "nll": float(nll.mean()),
        "md2_mean": float(md2.mean()),
        "md2_median": float(md2.median()),
        "coverage_ece": coverage_ece(md2),
        "mean_error_m": float(err.mean()),
        "radius_1sig_m": float(r1.mean()),
        "radius_95_m": float(r1.mean() * (CHI95 ** 0.5)),
    }
    out.update(empirical_coverage(md2))
    per = err.mean(dim=tuple(range(err.dim() - 1)))
    for i, v in enumerate(per.tolist()):
        out[f"step{i+1}_error_m"] = float(v)
        out[f"step{i+1}_md2"] = float(md2[..., i].mean())
        out[f"step{i+1}_nll"] = float(nll[..., i].mean()) if nll.dim() >= 3 else float("nan")
        out[f"step{i+1}_cov50"] = float((md2[..., i].reshape(-1) <= CHI50).float().mean())
        out[f"step{i+1}_cov95"] = float((md2[..., i].reshape(-1) <= CHI95).float().mean())
        out[f"step{i+1}_radius_1sig_m"] = float(r1[..., i].mean())
    return out


def fit_s_t(md2_val: torch.Tensor) -> np.ndarray:
    """md2_val: (B, N, 12) -> s_t length 12."""
    return (md2_val.mean(dim=(0, 1)).cpu().numpy() / 3.0).astype(np.float64)


def apply_s(cov: torch.Tensor, s) -> torch.Tensor:
    s = torch.as_tensor(s, dtype=cov.dtype, device=cov.device)
    if s.ndim == 0:
        return cov * s
    return cov * s.view(*([1] * (cov.dim() - 3)), -1, 1, 1)


def load_stage1(cfg, device):
    data_path = Path(DATASETS[cfg["dataset"]])
    with open(data_path, "rb") as f:
        data_all = pickle.load(f)
    data = data_all[: cfg["nodes"]]
    N = data.shape[0]
    dt = float(DATASET_DT_S.get(cfg["dataset"], DT))
    loaders, counts, _ = make_loaders_strict(
        data, 8, SEQ_LEN, PRED_LEN, event_id=cfg["dataset"], seed=0, dt=dt
    )
    ns = json.loads((cfg["stage1"] / "norm_stats.json").read_text())
    res_mean_t = torch.tensor(ns["res_mean"], dtype=torch.float32, device=device)
    res_std_t = torch.tensor(ns["res_std"], dtype=torch.float32, device=device)
    adj = build_adj(data, "eu", THRESHOLD)
    model = GATLSTM(
        input_fea=6, num_node=N, gat_hid=GAT_HID, gat_out=GAT_OUT, dropout=0,
        alpha=0.2, nheads=NHEADS, lstm_hid=HIDDEN, lstm_out=6,
        lstm_layers=LSTM_LAYERS, pred_len=PRED_LEN,
    )
    model = attach_starnet_forward(model, device)
    model.load_state_dict(torch.load(cfg["stage1"] / "model.pth", map_location=device, weights_only=False))
    model.to(device).eval()
    return data, loaders, counts, res_mean_t, res_std_t, adj, model, dt, ns


def run_calibration(device) -> dict:
    OUT_CAL.mkdir(parents=True, exist_ok=True)
    all_cfg = {
        "method": "val_moment_matching",
        "formula": "s_t = mean_val(d_M,t^2) / 3",
        "fit_split": "valid",
        "eps_md2": EPS_CAL,
        "note": "Does not use test labels to fit s. 11-02 added 2026-08-28 after UQ finished.",
        "events": {},
    }
    rows = []
    for cfg in STORMS:
        log(f"\n==== calibration {cfg['event_id']} ====")
        data, loaders, counts, res_mean_t, res_std_t, adj, mean_model, dt, ns = load_stage1(cfg, device)
        log(f"  dump stage-1 valid/test means counts={counts}")
        dumped = dump_stage1_means(
            mean_model, {"valid": loaders["valid"], "test": loaders["test"]},
            adj, device, dt, res_mean_t, res_std_t,
        )
        del mean_model
        torch.cuda.empty_cache()

        N = data.shape[0]
        unc = GATLSTMunc(
            input_fea=6, num_node=N, gat_hid=GAT_HID, gat_out=GAT_OUT, dropout=0,
            alpha=0.2, nheads=NHEADS, lstm_hid=HIDDEN, lstm_out=6,
            lstm_layers=LSTM_LAYERS, pred_len=PRED_LEN,
        )
        unc = attach_unc_forward(unc, device)
        ckpt = cfg["unc"] / "unc_model_best.pth"
        if not ckpt.exists():
            ckpt = cfg["unc"] / "unc_model.pth"
        unc.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        unc.to(device).eval()

        vloader = make_unc_loader(dumped["valid"], 8, shuffle=False, drop_last=False)
        tloader = make_unc_loader(dumped["test"], 8, shuffle=False, drop_last=False)
        _, mean_v, cov_v, y_v = eval_unc(unc, vloader, adj, device, dt=dt, res_std_t=res_std_t)
        _, mean_t, cov_t, y_t = eval_unc(unc, tloader, adj, device, dt=dt, res_std_t=res_std_t)
        del unc
        torch.cuda.empty_cache()

        pickle.dump(mean_v, open(cfg["unc"] / "1stageresult_0_valid.pkl", "wb"))
        pickle.dump(cov_v, open(cfg["unc"] / "2stageresult_0_valid.pkl", "wb"))
        pickle.dump(y_v, open(cfg["unc"] / "2stageresult_0_valid_label.pkl", "wb"))

        md2_v = mahalanobis_sq(y_v, mean_v, cov_v, eps=EPS_CAL)
        md2_t = mahalanobis_sq(y_t, mean_t, cov_t, eps=EPS_CAL)
        s_t = fit_s_t(md2_v)
        s_global = float(md2_v.mean() / 3.0)
        s_oracle = float(md2_t.mean() / 3.0)

        raw = pack_metrics(mean_t, cov_t, y_t)
        cal_g = pack_metrics(mean_t, apply_s(cov_t, s_global), y_t)
        cal_t = pack_metrics(mean_t, apply_s(cov_t, s_t), y_t)
        oracle = pack_metrics(mean_t, apply_s(cov_t, s_oracle), y_t)
        val_raw = pack_metrics(mean_v, cov_v, y_v)

        rec = {
            "event_id": cfg["event_id"],
            "dataset": cfg["dataset"],
            "unc_dir": str(cfg["unc"]),
            "ckpt": str(ckpt),
            "n_valid": int(y_v.shape[0]),
            "n_test": int(y_t.shape[0]),
            "val_md2_mean": float(md2_v.mean()),
            "test_md2_mean_raw": float(md2_t.mean()),
            "s_global_val": s_global,
            "s_t_val": [float(x) for x in s_t],
            "s_global_test_oracle": s_oracle,
            "valid_raw": val_raw,
            "test_raw": raw,
            "test_val_global_s": cal_g,
            "test_val_step_st": cal_t,
            "test_oracle_global_s": oracle,
        }
        all_cfg["events"][cfg["event_id"]] = rec
        (OUT_CAL / f"{cfg['event_id']}_calibration.json").write_text(json.dumps(rec, indent=2))
        log(
            f"  val md2={md2_v.mean():.4f} test md2={md2_t.mean():.4f} s_global={s_global:.4f}\n"
            f"  s_t={np.array2string(s_t, precision=4, separator=', ')}"
        )
        log(
            f"  test step-s_t: cov50={cal_t['coverage_50']:.3f} cov95={cal_t['coverage_95']:.3f} "
            f"ECE={cal_t['coverage_ece']:.3f} NLL={cal_t['nll']:.3f}"
        )
        for name, m in [("raw", raw), ("val_global_s", cal_g), ("val_step_st", cal_t), ("oracle_global", oracle)]:
            rows.append({
                "event_id": cfg["event_id"],
                "split": "test",
                "setting": name,
                "s_note": (
                    "1" if name == "raw"
                    else f"{s_global:.6g}" if name == "val_global_s"
                    else "per-step" if name == "val_step_st"
                    else f"{s_oracle:.6g}"
                ),
                "nll": m["nll"],
                "md2_mean": m["md2_mean"],
                "md2_median": m["md2_median"],
                "coverage_50": m["coverage_50"],
                "coverage_95": m["coverage_95"],
                "coverage_ece": m["coverage_ece"],
                "radius_1sig_m": m["radius_1sig_m"],
                "mean_error_m": m["mean_error_m"],
            })
        del dumped, mean_v, cov_v, y_v, mean_t, cov_t, y_t
        torch.cuda.empty_cache()

    (OUT_CAL / "calibration_config.json").write_text(json.dumps(all_cfg, indent=2))
    with (OUT_CAL / "calibration_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"wrote {OUT_CAL}")
    return all_cfg


def row_normalize(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    s = a.sum(axis=-1, keepdims=True)
    return a / np.maximum(s, eps)


def row_entropy(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(a, eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def jsd_rows(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)
    kl_pm = (p * (np.log(p) - np.log(m))).sum(-1)
    kl_qm = (q * (np.log(q) - np.log(m))).sum(-1)
    return 0.5 * kl_pm + 0.5 * kl_qm


def topk_jaccard(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    n = a.shape[0]
    hits = 0
    for i in range(n):
        ia = np.argpartition(-a[i], kth=min(k, n - 1) - 1)[:k]
        ib = np.argpartition(-b[i], kth=min(k, n - 1) - 1)[:k]
        hits += len(set(ia.tolist()) & set(ib.tolist()))
    return hits / float(n * k)


def starnet_one_step(model, x_step, adj_step):
    batch_size, step_size, _, _ = x_step.shape
    input_gat = x_step.reshape(batch_size * step_size, model.num_node, model.input_fea)
    input_adj = adj_step.expand(batch_size * step_size, -1, -1)
    output_gat = model.gat(input_gat, input_adj)
    output_gat = output_gat.reshape(batch_size, step_size, model.num_node, -1)
    input_lstm = torch.concat((x_step, output_gat), 3)
    input_lstm = input_lstm.reshape(batch_size, step_size, model.num_node * model.input_lstm_fea)
    output_lstm = model.lstm(input_lstm)
    iter_out = output_lstm.reshape(batch_size, model.num_node, -1)
    x_next = torch.concat((x_step[:, 1:, :], iter_out.unsqueeze(1)), 1)
    return iter_out, x_next


@torch.no_grad()
def dump_attn_storm(cfg, device) -> None:
    log(f"\n==== attention test {cfg['event_id']} ====")
    data, loaders, counts, res_mean_t, res_std_t, adj, model, dt, ns = load_stage1(cfg, device)
    N = data.shape[0]
    adj_d = adj.to(device)
    gat_mean = torch.load(cfg["stage1"] / "gat_adj.pt", map_location="cpu", weights_only=False)
    if isinstance(gat_mean, dict):
        gat_mean = gat_mean.get("adj", gat_mean.get("gat_adj"))
    train_mean = row_normalize(np.asarray(gat_mean, dtype=np.float64))

    res_std = np.asarray(ns["res_std"], dtype=np.float64)
    windows_attn = []
    rows = []
    prev_alpha = None
    test_loader = loaders["test"]
    w_id = 0
    for orig_mx, inputs, labels in test_loader:
        inputs = inputs.to(device)
        x = torch.transpose(inputs, 1, 2)  # B, T, N, F
        B, T, _, _ = x.shape
        # input residual RMS (meters) from last history frame, position only; no forecast leak
        last = inputs[:, :, -1, :3].cpu().numpy()  # z-scored residual
        rp_m = last * res_std[:3].reshape(1, 1, 3) * 1000.0
        node_rms = np.sqrt((rp_m ** 2).sum(-1))  # B, N
        win_rms = node_rms.mean(axis=1)  # B

        step_last = []
        xx = x
        for h in range(PRED_LEN):
            iter_out, xx = starnet_one_step(model, xx, adj_d)
            w = model.gat.attn_out.detach()  # (B*T, N, N)
            w4 = w.view(B, T, N, N)
            last_a = w4[:, -1].cpu().numpy()
            step_last.append(last_a)
        att = np.stack(step_last, axis=1)  # B, 12, N, N
        windows_attn.append(att.astype(np.float16))

        for b in range(B):
            for h in range(PRED_LEN):
                a = row_normalize(att[b, h].astype(np.float64))
                ent = row_entropy(a)
                self_w = np.diag(a)
                off = a.copy()
                np.fill_diagonal(off, 0.0)
                jsd = float(jsd_rows(a, train_mean).mean())
                fro = float(np.linalg.norm(a - prev_alpha)) if prev_alpha is not None else 0.0
                jac = topk_jaccard(a, prev_alpha, 5) if prev_alpha is not None else 1.0
                if h == PRED_LEN - 1:
                    prev_alpha = a
                deg = float((a > 1e-8).sum(-1).mean())
                rows.append({
                    "event_id": cfg["event_id"],
                    "split": "test",
                    "seed": 0,
                    "window_id": w_id + b,
                    "horizon_step": h + 1,
                    "lead_time_s": 5 * (h + 1),
                    "n_nodes": N,
                    "input_residual_rms_m": float(win_rms[b]),
                    "mean_attention_entropy": float(ent.mean()),
                    "normalized_attention_entropy": float((ent / np.log(max(deg, 2.0))).mean()),
                    "mean_self_loop_weight": float(self_w.mean()),
                    "mean_max_edge_weight": float(off.max(axis=-1).mean()),
                    "max_offdiag": float(off.max()),
                    "jsd_to_train_mean": jsd,
                    "frobenius_to_previous": fro,
                    "topk5_jaccard_to_previous": jac,
                    "layer": "out_att",
                    "head": -1,
                })
        w_id += B
        log(f"  windows {w_id}/{counts['test']}")

    attn = np.concatenate(windows_attn, axis=0)  # W, 12, N, N float16
    OUT_GRAPH.mkdir(parents=True, exist_ok=True)
    npz_path = OUT_GRAPH / f"attention_test_lastframe_{cfg['event_id']}.npz"
    np.savez_compressed(npz_path, attn_out_lastframe=attn, train_mean_adj=train_mean.astype(np.float32))
    csv_path = OUT_GRAPH / f"attention_window_summary_{cfg['event_id']}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # snapshots: step-1 (true history graph) P10/P50/P90 RMS + max JSD
    step1 = [r for r in rows if r["horizon_step"] == 1]
    rms = np.array([r["input_residual_rms_m"] for r in step1])
    jsd = np.array([r["jsd_to_train_mean"] for r in step1])
    picks = {
        "p10_residual_rms": int(np.argmin(np.abs(rms - np.percentile(rms, 10)))),
        "p50_residual_rms": int(np.argmin(np.abs(rms - np.percentile(rms, 50)))),
        "p90_residual_rms": int(np.argmin(np.abs(rms - np.percentile(rms, 90)))),
        "max_jsd_to_train_mean": int(np.argmax(jsd)),
    }
    idx_rows = []
    snap = {}
    for key, wi in picks.items():
        rec = step1[wi]
        idx_rows.append({
            "snapshot_key": f"{cfg['event_id']}_{key}",
            "event_id": cfg["event_id"],
            "seed": 0,
            "window_id": rec["window_id"],
            "selection_rule": key,
            "input_residual_rms_m": rec["input_residual_rms_m"],
            "jsd_to_train_mean": rec["jsd_to_train_mean"],
            "layer": "out_att",
            "head": -1,
        })
        a12 = attn[wi].astype(np.float32)  # 12, N, N
        snap[f"{cfg['event_id']}_{key}_attention_step1"] = a12[0]
        snap[f"{cfg['event_id']}_{key}_attention_step12"] = a12[11]
        snap[f"{cfg['event_id']}_{key}_attention_all_steps"] = a12
        snap[f"{cfg['event_id']}_{key}_support"] = (np.asarray(adj.cpu().numpy()) > 0).astype(np.float32)

    np.savez_compressed(OUT_GRAPH / f"attention_snapshots_{cfg['event_id']}.npz", **snap)
    with (OUT_GRAPH / f"attention_snapshot_index_{cfg['event_id']}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(idx_rows[0].keys()))
        w.writeheader()
        w.writerows(idx_rows)
    log(f"  wrote {npz_path} shape={attn.shape} snapshots={list(picks.items())}")
    del model, attn, windows_attn
    torch.cuda.empty_cache()


def main():
    set_seed(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"device={device} cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"gpu={torch.cuda.get_device_name(0)}")
        torch.cuda.set_device(device)
    cal = run_calibration(device)
    for cfg in STORMS:
        dump_attn_storm(cfg, device)
    # concat summaries
    OUT_GRAPH.mkdir(parents=True, exist_ok=True)
    all_rows = []
    all_idx = []
    for cfg in STORMS:
        with (OUT_GRAPH / f"attention_window_summary_{cfg['event_id']}.csv").open() as f:
            all_rows.extend(list(csv.DictReader(f)))
        with (OUT_GRAPH / f"attention_snapshot_index_{cfg['event_id']}.csv").open() as f:
            all_idx.extend(list(csv.DictReader(f)))
    with (OUT_GRAPH / "attention_window_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with (OUT_GRAPH / "attention_snapshot_index.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_idx[0].keys()))
        w.writeheader()
        w.writerows(all_idx)
    log("DONE")
    log(json.dumps({
        e: {
            "s_t": cal["events"][e]["s_t_val"],
            "test_cov50": cal["events"][e]["test_val_step_st"]["coverage_50"],
            "test_cov95": cal["events"][e]["test_val_step_st"]["coverage_95"],
            "test_ece": cal["events"][e]["test_val_step_st"]["coverage_ece"],
        }
        for e in cal["events"]
    }, indent=2))


if __name__ == "__main__":
    main()
