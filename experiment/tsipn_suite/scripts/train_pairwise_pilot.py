#!/usr/bin/env python3
"""Phase-2 pilot: freeze-free pairwise head on STK-aligned labels.

Compares physics-only vs physics + learned graph relation on conjunction
screening / TCA / min-range. A small GAT encoder is trained with the pair
head (no matching STK GAT-LSTM checkpoint exists). Trajectory unroll is
not used.

Example
-------
  python experiment/tsipn_suite/scripts/train_pairwise_pilot.py --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(os.environ.get("GCNLSTM_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite"))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite" / "scripts"))

from GraphCon import adj_eu  # noqa: E402
from datapre import res, res_v  # noqa: E402
from pairwise_model import PairwiseModel  # noqa: E402

SEQ_LEN = 24
PRED_LEN = 12
STEP_S = 5.0
TAU_SCALE = 14400.0  # 4h segment in seconds
DMIN_SCALE = 26000.0  # max d_min ~26 km


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def raw_residual_cube(data: np.ndarray, dt: float) -> np.ndarray:
    time_len = data.shape[1] - 2
    speed = np.zeros((data.shape[0], time_len, data.shape[2]), dtype=np.float32)
    speed[..., :3] = res(data, dt=dt)[:, 1:]
    speed[..., 3:] = res_v(data)
    return speed


class PairwiseWindowDataset(Dataset):
    def __init__(self, sample_ids, start_t, split_arr, cube, speed, labels, seq_len):
        self.sample_ids = np.asarray(sample_ids, dtype=np.int64)
        self.start_t = np.asarray(start_t, dtype=np.int64)
        self.split_arr = split_arr
        self.cube = cube
        self.speed = speed
        self.labels = labels
        self.seq_len = seq_len

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, k):
        sid = int(self.sample_ids[k])
        i = int(self.start_t[sid])
        origin = i + self.seq_len - 1
        pv = self.cube[:, origin, :].astype(np.float32)
        residual_last = self.speed[:, origin, :].astype(np.float32)
        return {
            "sid": sid,
            "pv": torch.from_numpy(pv),
            "residual_last": torch.from_numpy(residual_last),
            "y_scr": torch.from_numpy(self.labels["y_scr"][sid].astype(np.float32)),
            "has_event": torch.from_numpy(self.labels["has_event"][sid].astype(np.float32)),
            "tau": torch.from_numpy(self.labels["tau_ref_s"][sid].astype(np.float32)),
            "dmin": torch.from_numpy(self.labels["d_min_ref_m"][sid].astype(np.float32)),
        }


def collate(batch):
    out = {}
    out["sid"] = torch.tensor([b["sid"] for b in batch], dtype=torch.long)
    for key in ("pv", "residual_last", "y_scr", "has_event", "tau", "dmin"):
        out[key] = torch.stack([b[key] for b in batch], dim=0)
    return out


def sample_weights(sample_ids, y_scr, has_event):
    w = np.ones(len(sample_ids), dtype=np.float64)
    for k, sid in enumerate(sample_ids):
        n_pos = int(y_scr[sid].sum())
        n_hit = int(has_event[sid].sum())
        w[k] = 1.0 + 40.0 * n_pos + 4.0 * n_hit
    return w


def metrics_binary(y, score):
    y = np.asarray(y).astype(np.int32)
    score = np.asarray(score)
    if y.sum() == 0 or y.sum() == len(y):
        return {"auprc": float("nan"), "auroc": float("nan"), "recall": 0.0, "precision": 0.0, "fnr": 1.0}
    auprc = float(average_precision_score(y, score))
    auroc = float(roc_auc_score(y, score))
    pred = (score >= 0.5).astype(np.int32)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    return {"auprc": auprc, "auroc": auroc, "recall": rec, "precision": prec, "fnr": 1.0 - rec}


def recall_at_keep_rate(y, score, keep_rate=0.1):
    y = np.asarray(y).astype(np.int32)
    score = np.asarray(score)
    n = len(score)
    k = max(int(np.ceil(keep_rate * n)), 1)
    top = np.argpartition(-score, kth=min(k, n - 1))[:k]
    hit = y[top].sum()
    return float(hit / max(y.sum(), 1)), k


def eval_loader(model, loader, adj, pair_i, pair_j, device):
    model.eval()
    ys, scores, hits, tau_err, d_err = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            pv = batch["pv"].to(device)
            residual_last = batch["residual_last"].to(device)
            tau_hat, d_hat, logit = model(pv, residual_last, adj, pair_i, pair_j)
            prob = torch.sigmoid(logit)
            y = batch["y_scr"].numpy()
            has_e = batch["has_event"].numpy() > 0.5
            ys.append(y.reshape(-1))
            scores.append(prob.cpu().numpy().reshape(-1))
            hits.append(has_e.reshape(-1))
            if has_e.any():
                tau_true = batch["tau"].numpy()[has_e]
                d_true = batch["dmin"].numpy()[has_e]
                tau_pred = (tau_hat.cpu().numpy()[has_e]) * TAU_SCALE
                d_pred = (d_hat.cpu().numpy()[has_e]) * DMIN_SCALE
                tau_err.append(np.abs(tau_pred - tau_true))
                d_err.append(np.abs(d_pred - d_true))
    y = np.concatenate(ys)
    score = np.concatenate(scores)
    has_e = np.concatenate(hits)
    out = {
        "scr": metrics_binary(y, score),
        "event": metrics_binary(has_e.astype(np.int32), score),
        "base_rate_scr": float(y.mean()),
        "base_rate_event": float(has_e.mean()),
    }
    rec10, k10 = recall_at_keep_rate(y, score, 0.10)
    rec05, k05 = recall_at_keep_rate(y, score, 0.05)
    out["scr"]["recall@10pct"] = rec10
    out["scr"]["recall@5pct"] = rec05
    out["event"]["recall@10pct"] = recall_at_keep_rate(has_e.astype(np.int32), score, 0.10)[0]
    if tau_err:
        out["tau_mae_s"] = float(np.concatenate(tau_err).mean())
        out["dmin_mae_m"] = float(np.concatenate(d_err).mean())
    else:
        out["tau_mae_s"] = float("nan")
        out["dmin_mae_m"] = float("nan")
    out["n_eval_pairs"] = int(len(y))
    out["keep10"] = int(k10)
    out["keep5"] = int(k05)
    return out


def pairwise_loss(tau_hat, d_hat, logit, batch, pos_weight, lam_scr, lam_tca, lam_d):
    y = batch["y_scr"]
    has_e = batch["has_event"]
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
    mask = has_e > 0.5
    if mask.any():
        tau_t = torch.nan_to_num(batch["tau"], nan=0.0) / TAU_SCALE
        d_t = torch.nan_to_num(batch["dmin"], nan=0.0) / DMIN_SCALE
        l_tca = F.smooth_l1_loss(tau_hat[mask], tau_t[mask])
        l_d = F.smooth_l1_loss(d_hat[mask], d_t[mask])
    else:
        l_tca = tau_hat.new_zeros(())
        l_d = tau_hat.new_zeros(())
    loss = lam_scr * bce + lam_tca * l_tca + lam_d * l_d
    return loss, {"bce": float(bce.item()), "tca": float(l_tca.item()), "d": float(l_d.item())}


def train_variant(args, variant, cube, speed, labels, adj, pair_i, pair_j, splits, device):
    model = PairwiseModel(variant=variant).to(device)
    y_scr = labels["y_scr"]
    has_event = labels["has_event"]
    train_ids = splits["train"]
    n_pos = max(int(y_scr[train_ids].sum()), 1)
    n_tot = int(y_scr[train_ids].size)
    pos_weight = torch.tensor([float(n_tot - n_pos) / n_pos], device=device)

    train_ds = PairwiseWindowDataset(train_ids, labels["start_t"], labels["split"], cube, speed, labels, SEQ_LEN)
    valid_ds = PairwiseWindowDataset(splits["valid"], labels["start_t"], labels["split"], cube, speed, labels, SEQ_LEN)
    test_ds = PairwiseWindowDataset(splits["test"], labels["start_t"], labels["split"], cube, speed, labels, SEQ_LEN)
    w = sample_weights(train_ids, y_scr, has_event)
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, collate_fn=collate, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_state = None
    best_auprc = -1.0
    patience = 0
    history = []
    adj = adj.to(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            tau_hat, d_hat, logit = model(batch["pv"], batch["residual_last"], adj, pair_i, pair_j)
            loss, parts = pairwise_loss(
                tau_hat, d_hat, logit, batch, pos_weight,
                args.lam_scr, args.lam_tca, args.lam_d,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        val = eval_loader(model, valid_loader, adj, pair_i, pair_j, device)
        auprc = val["scr"]["auprc"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val})
        print(
            f"[{variant}] epoch {epoch:03d} loss={np.mean(losses):.4f} "
            f"val AUPRC={auprc:.4f} AUROC={val['scr']['auroc']:.4f} "
            f"R@10%={val['scr']['recall@10pct']:.3f} eventAUPRC={val['event']['auprc']:.4f}",
            flush=True,
        )
        if auprc > best_auprc:
            best_auprc = auprc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                print(f"[{variant}] early stop at epoch {epoch}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = eval_loader(model, test_loader, adj, pair_i, pair_j, device)
    val = eval_loader(model, valid_loader, adj, pair_i, pair_j, device)
    return {
        "variant": variant,
        "best_val_auprc": best_auprc,
        "valid": val,
        "test": test,
        "history": history,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def distance_rank_baseline(cube, labels, splits, seq_len=SEQ_LEN):
    """Rank pairs by -||Δr|| at forecast origin (no learning)."""
    pair_i = labels["pair_i"]
    pair_j = labels["pair_j"]
    out = {}
    for split, ids in splits.items():
        ys, scores, hits = [], [], []
        for sid in ids:
            origin = int(labels["start_t"][sid]) + seq_len - 1
            pv = cube[:, origin, :]
            dr = pv[pair_i, :3] - pv[pair_j, :3]
            dist = np.linalg.norm(dr, axis=-1)
            scores.append(-dist)
            ys.append(labels["y_scr"][sid])
            hits.append(labels["has_event"][sid])
        y = np.concatenate(ys)
        score = np.concatenate(scores)
        has_e = np.concatenate(hits).astype(np.int32)
        rec10, _ = recall_at_keep_rate(y, score, 0.10)
        m = {
            "scr": metrics_binary(y, score),
            "event": metrics_binary(has_e, score),
            "base_rate_scr": float(y.mean()),
        }
        m["scr"]["recall@10pct"] = rec10
        m["event"]["recall@10pct"] = recall_at_keep_rate(has_e, score, 0.10)[0]
        out[split] = m
    return out


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="20240510_0512")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam-scr", type=float, default=1.0)
    ap.add_argument("--lam-tca", type=float, default=0.2)
    ap.add_argument("--lam-d", type=float, default=0.2)
    ap.add_argument("--variants", default="physics,full")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--label-dir", type=Path, default=None, help="override label npz directory")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    label_dir = args.label_dir or (ROOT / "data" / "pairwise_labels")
    label_npz = label_dir / f"event_{args.event}_pairwise.npz"
    data_pkl = ROOT / "data" / "stk_hpop_5s_prepared" / f"event_{args.event}_data_all.pkl"
    out_dir = args.out_dir or (ROOT / "experiment" / "tsipn_suite" / "results" / "pairwise_pilot")
    out_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(label_npz, allow_pickle=True)
    labels = {k: z[k] for k in z.files}
    labels["split"] = np.asarray(labels["split"]).astype(str)
    with open(data_pkl, "rb") as f:
        cube = pickle.load(f).astype(np.float32)

    speed = raw_residual_cube(cube, dt=STEP_S)
    train_mask = labels["split"] == "train"
    train_starts = labels["start_t"][train_mask]
    chunks = [speed[:, int(i) : int(i) + SEQ_LEN, :] for i in train_starts[:: max(len(train_starts) // 200, 1)]]
    stacked = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chunks], axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.maximum(stacked.std(axis=0).astype(np.float32), 1e-6)
    speed = (speed - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)

    adj = adj_eu(cube[:, ::50, :], 0.4).to(dtype=torch.float32)
    pair_i = torch.as_tensor(labels["pair_i"], dtype=torch.long, device=device)
    pair_j = torch.as_tensor(labels["pair_j"], dtype=torch.long, device=device)

    splits = {
        s: np.where(labels["split"] == s)[0] for s in ("train", "valid", "test")
    }
    print(
        f"cube={cube.shape} pairs={len(pair_i)} "
        f"train/valid/test={len(splits['train'])}/{len(splits['valid'])}/{len(splits['test'])}",
        flush=True,
    )

    baseline = distance_rank_baseline(cube, labels, splits)
    print("distance-rank baseline test AUPRC(scr)={:.4f} R@10%={:.3f}".format(
        baseline["test"]["scr"]["auprc"], baseline["test"]["scr"]["recall@10pct"]
    ), flush=True)

    results = {"baseline_neg_distance": baseline, "variants": {}}
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        print(f"=== training {variant} ===", flush=True)
        results["variants"][variant] = train_variant(
            args, variant, cube, speed, labels, adj, pair_i, pair_j, splits, device,
        )

    payload = {
        "event": args.event,
        "note": "Pilot Phase-2: pairwise head on STK-aligned labels. "
                "No frozen STK GAT-LSTM checkpoint; small GAT is trained with pair loss.",
        "args": vars(args),
        "results": results,
    }
    # history tensors already python
    out_json = out_dir / f"event_{args.event}_pilot.json"
    out_json.write_text(json.dumps(payload, indent=2, default=str))
    print(f"wrote {out_json}", flush=True)
    print("\n=== TEST SUMMARY ===")
    print("baseline  AUPRC={:.4f}  R@10%={:.3f}".format(
        baseline["test"]["scr"]["auprc"], baseline["test"]["scr"]["recall@10pct"]))
    for name, rec in results["variants"].items():
        t = rec["test"]["scr"]
        print(
            f"{name:12s} AUPRC={t['auprc']:.4f} AUROC={t['auroc']:.4f} "
            f"R@10%={t['recall@10pct']:.3f} tauMAE={rec['test']['tau_mae_s']:.2f}s "
            f"dMAE={rec['test']['dmin_mae_m']:.1f}m"
        )


if __name__ == "__main__":
    main()
