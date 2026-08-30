"""Strict-split multi-seed / node-scale training for STAR-Net (GATLSTM) and LSTM."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as utils

ROOT = Path(os.environ.get("GCNLSTM_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite"))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite" / "scripts"))

from config import (  # noqa: E402
    BATCH_SIZE,
    DATASETS,
    DATASET_DT_S,
    DEFAULT_EPOCHS_SWEEP,
    GAT_HID,
    GAT_OUT,
    HIDDEN,
    LOGS,
    LR,
    LSTM_LAYERS,
    NHEADS,
    PRED_LEN,
    RESULTS,
    SEQ_LEN,
    THRESHOLD,
    TRAIN_RATIO,
    VALID_RATIO,
)
from data_split import build_sample_index, subsample_nodes_preserve_planes  # noqa: E402
from GraphCon import adj_eu, sym_adj  # noqa: E402
from model import GATLSTM, GCNLSTM, LSTM_pre  # noqa: E402
from baselines_modern import GraphWaveNetLite, STTransformerLite, STTransformerGAT  # noqa: E402
from metrics_loss import MSE  # noqa: E402
from datapre import res, res_v, pertotrue_gatlstm  # noqa: E402


def build_adj(data, graph_mode: str, threshold: float, k_cand: int = 12):
    """Fixed graphs for STAR-Net / GCNLSTM (not learned).

    eu        : time-mean Euclidean Gaussian (paper default)
    identity  : self-loops only — GAT/GCN with no spatial mixing
    prior     : orbital-trend (a,e,i,Omega) top-k Gaussian
    """
    if graph_mode == "eu":
        return adj_eu(data, threshold).float()
    if graph_mode == "identity":
        n = int(data.shape[0])
        return torch.eye(n, dtype=torch.float32)
    if graph_mode == "prior":
        from orbit_graph import gaussian_trend_prior, orbital_elements_trend

        el = orbital_elements_trend(np.asarray(data, dtype=np.float64))
        w, _ = gaussian_trend_prior(el, k_cand=k_cand)
        return torch.as_tensor(w, dtype=torch.float32)
    raise ValueError(f"unknown graph_mode={graph_mode}")


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def raw_residual_cube(data: np.ndarray, dt: float) -> np.ndarray:
    """Unnormalized residual features aligned to time_len = T-2."""
    time_len = data.shape[1] - 2
    residual_P = res(data, dt=dt)
    residual_V = res_v(data)
    speed = np.zeros((data.shape[0], time_len, data.shape[2]), dtype=np.float64)
    speed[..., :3] = residual_P[:, 1:]
    speed[..., 3:] = residual_V
    return speed


def fit_zscore_from_train(
    speed: np.ndarray, train_starts: list[int], seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean/std over all train residual windows (N,T,F aggregated)."""
    chunks = [speed[:, i : i + seq_len, :] for i in train_starts]
    if not chunks:
        raise RuntimeError("empty train split for z-score fit")
    stacked = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chunks], axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = stacked.std(axis=0).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


def prepare_arrays(
    data: np.ndarray,
    seq_len: int,
    pred_len: int,
    dt: float,
    res_mean: np.ndarray,
    res_std: np.ndarray,
):
    """Build z-scored residual inputs + absolute labels for all sliding windows."""
    original = data
    time_len = data.shape[1] - 2
    speed = raw_residual_cube(data, dt=dt)
    speed = (speed - res_mean.reshape(1, 1, -1)) / res_std.reshape(1, 1, -1)

    orig_seq, x_seq, y_seq = [], [], []
    for i in range(time_len - seq_len - pred_len):
        orig_seq.append(original[:, i : i + seq_len + pred_len + 2, :])
        x_seq.append(speed[:, i : i + seq_len, :])
        y_seq.append(original[:, i + seq_len + 2 : i + seq_len + pred_len + 2, :])
    return np.asarray(orig_seq), np.asarray(x_seq), np.asarray(y_seq)


def _filter_starts_by_segment(starts, seq_len, pred_len, segment_len: int | None):
    """Drop windows that cross concatenated day gaps (04:00–08:00 blocks)."""
    if not segment_len or segment_len <= 0:
        return starts
    need = seq_len + pred_len + 2  # orig slice length in prepare_arrays
    out = []
    for i in starts:
        # window uses original[:, i : i + need]
        if (i % segment_len) + need <= segment_len:
            out.append(i)
    return out


def make_loaders_strict(
    data, batch_size, seq_len, pred_len, event_id, seed, dt: float = 5.0, segment_len: int | None = None
):
    metas = build_sample_index(
        data.shape[1], seq_len, pred_len, event_id=event_id,
        train_ratio=TRAIN_RATIO, valid_ratio=VALID_RATIO,
    )
    by_split = {"train": [], "valid": [], "test": []}
    for m in metas:
        by_split[m.split].append(m.start_t)
    if segment_len:
        for split in by_split:
            by_split[split] = _filter_starts_by_segment(
                by_split[split], seq_len, pred_len, segment_len
            )

    speed_raw = raw_residual_cube(data, dt=dt)
    res_mean, res_std = fit_zscore_from_train(speed_raw, by_split["train"], seq_len)
    orig, x, y = prepare_arrays(data, seq_len, pred_len, dt=dt, res_mean=res_mean, res_std=res_std)

    def subset(indices):
        idx = np.asarray(indices, dtype=np.int64)
        return orig[idx], x[idx], y[idx]

    loaders = {}
    counts = {}
    for split, idxs in by_split.items():
        o, xx, yy = subset(idxs)
        counts[split] = len(idxs)
        ds = utils.TensorDataset(torch.Tensor(o), torch.Tensor(xx), torch.Tensor(yy))
        shuffle = split == "train"
        loaders[split] = utils.DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle, drop_last=(split == "train")
        )
    norm_stats = {
        "res_mean": res_mean,
        "res_std": res_std,
        "scheme": "train_zscore",
    }
    return loaders, counts, norm_stats


def forward_residual(model, model_name, inputs, adj, device):
    """Return residual forecast (B, N, pred, F)."""
    if model_name == "lstm":
        x = inputs.permute(0, 2, 1, 3).reshape(inputs.size(0), inputs.size(2), -1)
        return model(x)
    if model_name in ("starnet", "gcnlstm"):
        gcn_input = torch.transpose(inputs, 1, 2)
        return model(gcn_input, adj.to(device))
    # gwn / sttransformer / stgat: (B, T, N, F)
    x = inputs.permute(0, 2, 1, 3)
    return model(x, adj.to(device))


def _decode(out_res, orig_mx, inputs, dt, res_mean_t, res_std_t):
    return pertotrue_gatlstm(
        out_res,
        orig_mx[:, :, inputs.size(2) : inputs.size(2) + 2],
        dt=dt,
        res_mean=res_mean_t,
        res_std=res_std_t,
    )


def target_residual_z(orig_mx, seq_len: int, pred_len: int, dt: float, res_mean_t, res_std_t):
    """Teacher-forced Euler/velocity residuals for the forecast horizon, in z-score space.

    Aligns with ``prepare_arrays`` / ``pertotrue_gatlstm``: first forecast step uses
    absolute states at ``orig[:, :, seq_len:seq_len+2]``.
    """
    true_res = []
    for t in range(pred_len):
        p = orig_mx[:, :, seq_len + 1 + t, :3]
        v = orig_mx[:, :, seq_len + 1 + t, 3:]
        p_next = orig_mx[:, :, seq_len + 2 + t, :3]
        v_prev = orig_mx[:, :, seq_len + t, 3:]
        v_cur = orig_mx[:, :, seq_len + 1 + t, 3:]
        v_next = orig_mx[:, :, seq_len + 2 + t, 3:]
        rp = p_next - (p + dt * v)
        rv = v_next - (2.0 * v_cur - v_prev)
        true_res.append(torch.cat([rp, rv], dim=-1))
    true_res = torch.stack(true_res, dim=2)
    mean = res_mean_t.to(device=true_res.device, dtype=true_res.dtype).view(1, 1, 1, -1)
    std = res_std_t.to(device=true_res.device, dtype=true_res.dtype).view(1, 1, 1, -1)
    return (true_res - mean) / std


@torch.no_grad()
def eval_mean_model(model, model_name, adj, loader, device, dt, res_mean_t, res_std_t):
    model.eval()
    errs = []
    step12 = []
    adj = adj.to(device)
    for data in loader:
        orig_mx, inputs, labels = data
        orig_mx = orig_mx.to(device)
        inputs = inputs.to(device)
        labels = labels.to(device)
        out_res = forward_residual(model, model_name, inputs, adj, device)
        out = _decode(out_res, orig_mx, inputs, dt, res_mean_t, res_std_t)
        d = torch.sqrt(((out[..., :3] - labels[..., :3]) ** 2).sum(-1)) * 1000.0
        errs.append(d.mean().item())
        step12.append(d[..., -1].mean().item())
    return float(np.mean(errs)), float(np.mean(step12))


def train_starnet_legacy(
    model, adj, train_loader, valid_loader, lr, epochs, device, batch_size,
    patience=100, dt: float = 5.0, res_mean_t=None, res_std_t=None,
    loss_mode: str = "absolute", log_fn=None,
):
    """GATLSTM training: original batched-GAT forward, epoch-end validation."""
    model.to(device)
    adj = adj.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    best_val = 1e9
    bad = 0
    for epoch in range(epochs):
        model.train()
        losses_train = []
        for orig_mx, inputs, labels in train_loader:
            if inputs.shape[0] != batch_size:
                continue
            orig_mx, inputs, labels = orig_mx.to(device), inputs.to(device), labels.to(device)
            out_res = forward_residual(model, "starnet", inputs, adj, device)
            if loss_mode == "residual_z":
                tgt = target_residual_z(
                    orig_mx, inputs.size(2), out_res.size(2), dt, res_mean_t, res_std_t
                )
                loss = MSE(tgt, out_res)
            else:
                out = _decode(out_res, orig_mx, inputs, dt, res_mean_t, res_std_t)
                loss = MSE(labels, out)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses_train.append(loss.item())

        model.eval()
        losses_valid = []
        with torch.no_grad():
            for orig_mx, inputs, labels in valid_loader:
                orig_mx, inputs, labels = orig_mx.to(device), inputs.to(device), labels.to(device)
                out_res = forward_residual(model, "starnet", inputs, adj, device)
                if loss_mode == "residual_z":
                    tgt = target_residual_z(
                        orig_mx, inputs.size(2), out_res.size(2), dt, res_mean_t, res_std_t
                    )
                    loss_v = MSE(tgt, out_res)
                else:
                    out = _decode(out_res, orig_mx, inputs, dt, res_mean_t, res_std_t)
                    loss_v = MSE(labels, out)
                losses_valid.append(loss_v.item())

        v = float(np.mean(losses_valid)) if losses_valid else 1e9
        if v < best_val - 1e-8:
            best_val = v
            best = {k: v_.detach().cpu().clone() for k, v_ in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
        if epoch % 10 == 0:
            tr = float(np.mean(losses_train)) if losses_train else float("nan")
            msg = f"  starnet epoch {epoch} train={tr:.6f} val={v:.6f} best={best_val:.6f} loss={loss_mode}"
            print(msg, flush=True)
            if log_fn:
                log_fn(msg)
    if best is not None:
        model.load_state_dict(best)
    return model


def train_generic(
    model, model_name, adj, train_loader, valid_loader, lr, epochs, device,
    patience=80, dt: float = 5.0, res_mean_t=None, res_std_t=None,
    loss_mode: str = "absolute",
):
    """loss_mode: ``absolute`` (decode then MSE on PV) or ``residual_z`` (MSE on z-scored residual).

    For dt≈300s, absolute PV MSE is poorly scaled vs ~200km Euler residuals; ``residual_z``
    matches the 5s training difficulty and is selected automatically for large dt.
    Early-stopping still uses absolute position MSE when possible.
    """
    model.to(device)
    adj = adj.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    best_val = 1e9
    bad = 0
    for epoch in range(epochs):
        model.train()
        for orig_mx, inputs, labels in train_loader:
            orig_mx, inputs, labels = orig_mx.to(device), inputs.to(device), labels.to(device)
            out_res = forward_residual(model, model_name, inputs, adj, device)
            if loss_mode == "residual_z":
                tgt = target_residual_z(
                    orig_mx, inputs.size(2), out_res.size(2), dt, res_mean_t, res_std_t
                )
                loss = MSE(tgt, out_res)
            else:
                out = _decode(out_res, orig_mx, inputs, dt, res_mean_t, res_std_t)
                loss = MSE(labels, out)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        vals = []
        with torch.no_grad():
            for orig_mx, inputs, labels in valid_loader:
                orig_mx, inputs, labels = orig_mx.to(device), inputs.to(device), labels.to(device)
                out_res = forward_residual(model, model_name, inputs, adj, device)
                # Always select checkpoints by absolute position fidelity
                out = _decode(out_res, orig_mx, inputs, dt, res_mean_t, res_std_t)
                vals.append(MSE(labels, out).item())
        v = float(np.mean(vals)) if vals else 1e9
        if v < best_val - 1e-8:
            best_val = v
            best = {k: v_.detach().cpu().clone() for k, v_ in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
        if epoch % 20 == 0:
            print(
                f"  {model_name} epoch {epoch} val_abs={v:.6f} best={best_val:.6f} loss={loss_mode}",
                flush=True,
            )
    if best is not None:
        model.load_state_dict(best)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        choices=["starnet", "gcnlstm", "lstm", "gwn", "sttransformer", "stgat"],
        default="starnet",
        help="gcnlstm = GCN+LSTM (A@X); stgat = GAT then temporal Transformer",
    )
    ap.add_argument("--dataset", default="510", choices=list(DATASETS.keys()))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=162)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS_SWEEP)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument(
        "--loss-mode",
        choices=["auto", "absolute", "residual_z"],
        default="auto",
        help="auto: residual_z when dt>=60s (5min), else absolute (5s)",
    )
    ap.add_argument(
        "--graph",
        choices=["eu", "identity", "prior"],
        default="eu",
        help="Fixed adjacency: eu (default), identity (no spatial), prior (orbital trend)",
    )
    ap.add_argument("--graph-k-cand", type=int, default=12, help="top-k for --graph prior")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    data_path = Path(DATASETS[args.dataset])
    with open(data_path, "rb") as f:
        data_all = pickle.load(f)

    dt = float(DATASET_DT_S.get(args.dataset, 5.0))
    segment_len = None
    meta_path = data_path.with_name(data_path.name.replace("_data_all.pkl", "_meta.json"))
    if meta_path.exists():
        try:
            meta_obj = json.loads(meta_path.read_text())
            segment_len = meta_obj.get("segment_len")
            # Prefer ephemeris step from meta when present (guards against config drift)
            if meta_obj.get("step_s") is not None:
                dt = float(meta_obj["step_s"])
        except Exception:
            segment_len = None

    if args.loss_mode == "auto":
        loss_mode = "residual_z" if dt >= 60.0 else "absolute"
    else:
        loss_mode = args.loss_mode

    node_idx = subsample_nodes_preserve_planes(data_all.shape[0], args.nodes, seed=args.seed)
    data = data_all[node_idx]
    N = data.shape[0]

    exp_name = f"{args.model}_{args.dataset}_n{N}_seed{args.seed}_strict"
    if args.graph != "eu":
        exp_name += f"_g{args.graph}"
    out_dir = RESULTS / "runs" / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{exp_name}.log"

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    loaders, counts, norm_stats = make_loaders_strict(
        data, args.batch_size, SEQ_LEN, PRED_LEN, event_id=args.dataset, seed=args.seed,
        dt=dt, segment_len=segment_len,
    )
    res_mean_t = torch.tensor(norm_stats["res_mean"], dtype=torch.float32, device=device)
    res_std_t = torch.tensor(norm_stats["res_std"], dtype=torch.float32, device=device)
    adj = build_adj(data, args.graph, THRESHOLD, k_cand=args.graph_k_cand)
    if args.model == "gcnlstm" and args.graph != "identity":
        if adj.dim() == 2:
            adj = sym_adj(adj.unsqueeze(0)).squeeze(0)
        else:
            adj = sym_adj(adj)
    log(
        f"start {exp_name} counts={counts} device={device} dt={dt}s shape={tuple(data.shape)} "
        f"bs={args.batch_size} segment_len={segment_len} norm=zscore loss={loss_mode} "
        f"graph={args.graph} "
        f"mean={norm_stats['res_mean'].tolist()} std={norm_stats['res_std'].tolist()}"
    )

    t0 = time.time()
    train_kw = dict(dt=dt, res_mean_t=res_mean_t, res_std_t=res_std_t, loss_mode=loss_mode)
    if args.model == "starnet":
        model = GATLSTM(
            input_fea=6, num_node=N, gat_hid=GAT_HID, gat_out=GAT_OUT, dropout=0,
            alpha=0.2, nheads=NHEADS, lstm_hid=args.hidden, lstm_out=6,
            lstm_layers=LSTM_LAYERS, pred_len=PRED_LEN,
        )
        from torch.utils.checkpoint import checkpoint

        def _ckpt(fn, *tensors):
            # PyTorch 2.x wants use_reentrant=; 1.10 does not accept the kwarg.
            # Only fall back when the TypeError is about that kwarg — do not
            # swallow real TypeErrors from the forward (e.g. initHidden arity).
            try:
                return checkpoint(fn, *tensors, use_reentrant=False)
            except TypeError as e:
                if "use_reentrant" not in str(e):
                    raise
                return checkpoint(fn, *tensors)

        def _starnet_one_step(x_step, adj_step, dummy, _m=model):
            """Original GATLSTM step: batched GAT over (batch * seq_len) frames."""
            batch_size, step_size, _, _ = x_step.shape
            input_gat = x_step.reshape(batch_size * step_size, _m.num_node, _m.input_fea)
            input_adj = adj_step.expand(batch_size * step_size, -1, -1)
            output_gat = _m.gat(input_gat, input_adj)
            output_gat = output_gat.reshape(batch_size, step_size, _m.num_node, -1)
            input_lstm = torch.concat((x_step, output_gat), 3)
            input_lstm = input_lstm.reshape(batch_size, step_size, _m.num_node * _m.input_lstm_fea)
            output_lstm = _m.lstm(input_lstm)
            iter_out = output_lstm.reshape(batch_size, _m.num_node, -1)
            if _m.pred_len > 1:
                x_next = torch.concat((x_step[:, 1:, :], iter_out.unsqueeze(1)), 1)
            else:
                x_next = x_step
            return iter_out + 0.0 * dummy, x_next

        def _forward_starnet(x, adj_step, _m=model):
            result = []
            if x.dim() == 3:
                x = x.unsqueeze(-1)
            dummy = torch.zeros(1, device=x.device, requires_grad=True)
            for _ in range(_m.pred_len):
                if _m.training:
                    iter_out, x = _ckpt(_starnet_one_step, x, adj_step, dummy)
                else:
                    iter_out, x = _starnet_one_step(x, adj_step, dummy)
                result.append(iter_out)
            return torch.stack(result, dim=2)

        model.forward = _forward_starnet
        # Use model.py LSTM_pre.initHidden(batch_size, device) — do not patch
        # a 1-arg lambda (ACP TypeError: takes 1 positional argument but 2 were given).
        model = train_starnet_legacy(
            model, adj, loaders["train"], loaders["valid"],
            LR, args.epochs, device, args.batch_size, patience=100,
            dt=dt, res_mean_t=res_mean_t, res_std_t=res_std_t,
            loss_mode=loss_mode, log_fn=log,
        )
    elif args.model == "gcnlstm":
        model = GCNLSTM(
            input_fea=6, num_node=N, gat_hid=GAT_HID, gat_out=GAT_OUT, dropout=0,
            lstm_hid=args.hidden, lstm_out=6, lstm_layers=LSTM_LAYERS, pred_len=PRED_LEN,
        )
        model = train_generic(
            model, "gcnlstm", adj, loaders["train"], loaders["valid"], LR, args.epochs, device, **train_kw
        )
    elif args.model == "lstm":
        model = LSTM_pre(
            input_size=6, hidden_size=args.hidden, num_node=N,
            output_size=6, lstm_layers=LSTM_LAYERS, pred_len=PRED_LEN,
        )
        model = train_generic(
            model, "lstm", adj, loaders["train"], loaders["valid"], LR, args.epochs, device, **train_kw
        )
    elif args.model == "gwn":
        model = GraphWaveNetLite(num_node=N, in_dim=6, hid=32, pred_len=PRED_LEN)
        model = train_generic(
            model, "gwn", adj, loaders["train"], loaders["valid"], LR, args.epochs, device, **train_kw
        )
    elif args.model == "sttransformer":
        model = STTransformerLite(num_node=N, in_dim=6, d_model=64, nhead=4, nlayers=2, pred_len=PRED_LEN)
        model = train_generic(
            model, "sttransformer", adj, loaders["train"], loaders["valid"], LR, args.epochs, device, **train_kw
        )
    elif args.model == "stgat":
        # S→T: per-frame GAT aggregate, then per-node temporal Transformer, one-shot multi-step head
        model = STTransformerGAT(
            num_node=N, in_dim=6, d_model=64, nhead=4, nlayers=2, pred_len=PRED_LEN, gat_heads=4,
        )
        model = train_generic(
            model, "stgat", adj, loaders["train"], loaders["valid"], LR, args.epochs, device, **train_kw
        )
    else:
        raise ValueError(f"unknown model {args.model}")

    train_time = time.time() - t0
    torch.save(model.state_dict(), out_dir / "model.pth")
    with open(out_dir / "norm_stats.json", "w") as f:
        json.dump(
            {
                "scheme": norm_stats["scheme"],
                "res_mean": norm_stats["res_mean"].tolist(),
                "res_std": norm_stats["res_std"].tolist(),
            },
            f,
            indent=2,
        )

    # peak memory
    peak_mem = None
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # timing inference
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    latencies = []
    with torch.no_grad():
        for i, (orig_mx, inputs, labels) in enumerate(loaders["test"]):
            if i >= 20:
                break
            inputs = inputs.to(device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.time()
            forward_residual(model, args.model, inputs, adj.to(device), device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append((time.time() - t1) * 1000.0)

    mean_err, step12 = eval_mean_model(
        model, args.model, adj, loaders["test"], device, dt, res_mean_t, res_std_t
    )
    record = {
        "experiment_id": exp_name,
        "model": args.model,
        "dataset": args.dataset,
        "seed": args.seed,
        "node_count": N,
        "dt_s": dt,
        "seq_len": SEQ_LEN,
        "pred_len": PRED_LEN,
        "node_indices": node_idx.tolist(),
        "split_version": "strict_60_20_20_no_overlap",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden": args.hidden,
        "parameter_count": int(n_params),
        "train_time_s": train_time,
        "peak_memory_mb": peak_mem,
        "inference_latency_p50_ms": float(np.percentile(latencies, 50)) if latencies else None,
        "inference_latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
        "mean_position_error_m": mean_err,
        "step12_position_error_m": step12,
        "sample_counts": counts,
        "graph_threshold": THRESHOLD,
        "graph_mode": args.graph,
        "norm_scheme": norm_stats["scheme"],
        "loss_mode": loss_mode,
        "res_mean": norm_stats["res_mean"].tolist(),
        "res_std": norm_stats["res_std"].tolist(),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(record, f, indent=2)
    # append to master csv-like jsonl
    with open(RESULTS / "multiseed_results.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    log(f"DONE {json.dumps(record)}")


if __name__ == "__main__":
    main()
