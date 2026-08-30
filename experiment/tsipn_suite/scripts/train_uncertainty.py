#!/usr/bin/env python3
"""Stage-2 STAR-Net uncertainty (GATLSTMunc + Gaussian NLL).

Requires a stage-1 point-forecast checkpoint from train_multiseed.py
(``results/runs/<exp_id>/model.pth``). The mean model is frozen; this
script teacher-forces its physical PV predictions into GATLSTMunc and
fits a 3×3 position covariance via NLL.

Example
-------
  python experiment/tsipn_suite/scripts/train_uncertainty.py \\
      --stage1-dir experiment/tsipn_suite/results/runs/starnet_stk5s_20240510_d1_n163_seed0_strict \\
      --dataset stk5s_20240510_d1 --nodes 163 --batch-size 16 --gpu 0
"""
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

ROOT = Path(os.environ.get("GCNLSTM_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite"))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite" / "scripts"))

from config import (  # noqa: E402
    BATCH_SIZE,
    DATASETS,
    DATASET_DT_S,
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
)
from datapre import pertotrue_unc_euler  # noqa: E402
from GraphCon import adj_eu  # noqa: E402
from loss import NLLloss_new  # noqa: E402
from metrics_calibration import summarize_forecast  # noqa: E402
from model import GATLSTM, GATLSTMunc  # noqa: E402
from train_multiseed import (  # noqa: E402
    _decode,
    forward_residual,
    make_loaders_strict,
    set_seed,
)


def _ckpt_call(fn, *tensors):
    from torch.utils.checkpoint import checkpoint

    try:
        return checkpoint(fn, *tensors, use_reentrant=False)
    except TypeError as e:
        if "use_reentrant" not in str(e):
            raise
        return checkpoint(fn, *tensors)


def attach_starnet_forward(model, device):
    """Same batched-GAT + pred-step checkpoint as train_multiseed."""

    def _starnet_one_step(x_step, adj_step, dummy, _m=model):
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
                iter_out, x = _ckpt_call(_starnet_one_step, x, adj_step, dummy)
            else:
                iter_out, x = _starnet_one_step(x, adj_step, dummy)
            result.append(iter_out)
        return torch.stack(result, dim=2)

    model.forward = _forward_starnet
    return model


def attach_unc_forward(model, device):
    """Checkpointed GATLSTMunc unroll (teacher-forced with stage-1 mean)."""

    def _unc_one_step(x_step, idx_frame, adj_step, dummy, _m=model):
        batch_size, step_size, _, _ = x_step.shape
        input_gat = x_step.reshape(batch_size * step_size, _m.num_node, _m.input_fea)
        input_adj = adj_step.expand(batch_size * step_size, -1, -1)
        output_gat = _m.gat(input_gat, input_adj)
        output_gat = output_gat.reshape(batch_size, step_size, _m.num_node, -1)
        input_lstm = torch.concat((x_step, output_gat), 3)
        input_lstm = input_lstm.reshape(batch_size, step_size, _m.num_node * _m.input_lstm_fea)
        output_p, output_v = _m.lstm(input_lstm)
        half = _m.input_fea // 2
        iter_p = output_p.reshape(batch_size, _m.num_node, half, -1)
        iter_v = output_v.reshape(batch_size, _m.num_node, half, -1)
        x_next = torch.concat((x_step[:, 1:, :], idx_frame.unsqueeze(1)), 1)
        return iter_p + 0.0 * dummy, iter_v + 0.0 * dummy, x_next

    def _forward_unc(x, idx, adj_step, _m=model):
        result_p, result_v = [], []
        dummy = torch.zeros(1, device=x.device, requires_grad=True)
        for i in range(_m.pred_len):
            if _m.training:
                iter_p, iter_v, x = _ckpt_call(
                    _unc_one_step, x, idx[:, :, i, :], adj_step, dummy
                )
            else:
                iter_p, iter_v, x = _unc_one_step(x, idx[:, :, i, :], adj_step, dummy)
            result_p.append(iter_p)
            result_v.append(iter_v)
        return torch.stack(result_p, dim=2), torch.stack(result_v, dim=2)

    model.forward = _forward_unc
    return model


@torch.no_grad()
def dump_stage1_means(mean_model, loaders, adj, device, dt, res_mean_t, res_std_t):
    """Physical PV means (B-stacked per split) for teacher forcing."""
    mean_model.eval()
    adj = adj.to(device)
    dumped = {}
    for split, loader in loaders.items():
        means = []
        origs, xs, ys = [], [], []
        for orig_mx, inputs, labels in loader:
            orig_mx = orig_mx.to(device)
            inputs = inputs.to(device)
            out_res = forward_residual(mean_model, "starnet", inputs, adj, device)
            mean = _decode(out_res, orig_mx, inputs, dt, res_mean_t, res_std_t)
            means.append(mean.cpu())
            origs.append(orig_mx.cpu())
            xs.append(inputs.cpu())
            ys.append(labels)
        dumped[split] = {
            "orig": torch.cat(origs, 0),
            "x": torch.cat(xs, 0),
            "y": torch.cat(ys, 0),
            "idx": torch.cat(means, 0),
        }
    return dumped


def make_unc_loader(pack, batch_size, shuffle, drop_last):
    ds = torch.utils.data.TensorDataset(pack["orig"], pack["x"], pack["y"], pack["idx"])
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last
    )


def unc_forward_cov(model, inputs, idx, adj, device, dt=5.0, res_std_t=None):
    gcn_input = torch.transpose(inputs, 1, 2)
    var_p, var_v = model(gcn_input, idx, adj.to(device))
    out_var_p, _ = pertotrue_unc_euler(var_p, var_v, dt=dt, res_std=res_std_t)
    return out_var_p[:, :, :, :3, :3]


def train_unc(model, adj, train_loader, valid_loader, lr, epochs, device, batch_size, patience=80, log_fn=None, dt=5.0, res_std_t=None):
    model.to(device)
    adj = adj.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    best_val = 1e9
    bad = 0
    for epoch in range(epochs):
        model.train()
        losses_train = []
        for orig_mx, inputs, labels, idx in train_loader:
            if inputs.shape[0] != batch_size:
                continue
            orig_mx = orig_mx.to(device)
            inputs = inputs.to(device)
            labels = labels.to(device)
            idx = idx.to(device).detach()
            cov = unc_forward_cov(model, inputs, idx, adj, device, dt=dt, res_std_t=res_std_t)
            loss = NLLloss_new(labels, idx, cov)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses_train.append(loss.item())

        model.eval()
        losses_valid = []
        with torch.no_grad():
            for orig_mx, inputs, labels, idx in valid_loader:
                orig_mx = orig_mx.to(device)
                inputs = inputs.to(device)
                labels = labels.to(device)
                idx = idx.to(device).detach()
                cov = unc_forward_cov(model, inputs, idx, adj, device, dt=dt, res_std_t=res_std_t)
                losses_valid.append(NLLloss_new(labels, idx, cov).item())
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
            msg = f"  unc epoch {epoch} train_nll={tr:.6f} val_nll={v:.6f} best={best_val:.6f}"
            print(msg, flush=True)
            if log_fn:
                log_fn(msg)
    if best is not None:
        model.load_state_dict(best)
    return model


@torch.no_grad()
def eval_unc(model, loader, adj, device, dt=5.0, res_std_t=None):
    model.eval()
    adj = adj.to(device)
    means, covs, labels_all = [], [], []
    for orig_mx, inputs, labels, idx in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        idx = idx.to(device).detach()
        cov = unc_forward_cov(model, inputs, idx, adj, device, dt=dt, res_std_t=res_std_t)
        means.append(idx.cpu())
        covs.append(cov.cpu())
        labels_all.append(labels.cpu())
    mean = torch.cat(means, 0)
    cov = torch.cat(covs, 0)
    y = torch.cat(labels_all, 0)
    return summarize_forecast(y, mean, cov), mean, cov, y


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="stk5s_20240510_d1", choices=list(DATASETS.keys()))
    ap.add_argument("--stage1-dir", type=Path, required=True, help="train_multiseed run directory with model.pth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=163)
    ap.add_argument("--epochs", type=int, default=301)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--graph", choices=["eu", "identity", "prior"], default="eu",
                    help="Must match the stage-1 graph mode")
    ap.add_argument("--graph-k-cand", type=int, default=12)
    return ap.parse_args()


def main():
    args = parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    stage1_dir = args.stage1_dir
    if not stage1_dir.is_absolute():
        stage1_dir = ROOT / stage1_dir
    ckpt = stage1_dir / "model.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"stage-1 checkpoint missing: {ckpt}")

    data_path = Path(DATASETS[args.dataset])
    with open(data_path, "rb") as f:
        data_all = pickle.load(f)
    dt = float(DATASET_DT_S.get(args.dataset, 5.0))
    segment_len = None
    meta_path = data_path.with_name(data_path.name.replace("_data_all.pkl", "_meta.json"))
    if meta_path.exists():
        try:
            segment_len = json.loads(meta_path.read_text()).get("segment_len")
        except Exception:
            segment_len = None

    from data_split import subsample_nodes_preserve_planes

    node_idx = subsample_nodes_preserve_planes(data_all.shape[0], args.nodes, seed=args.seed)
    data = data_all[node_idx]
    N = data.shape[0]

    loaders, counts, norm_stats = make_loaders_strict(
        data, args.batch_size, SEQ_LEN, PRED_LEN, event_id=args.dataset, seed=args.seed,
        dt=dt, segment_len=segment_len,
    )
    res_mean_t = torch.tensor(norm_stats["res_mean"], dtype=torch.float32, device=device)
    res_std_t = torch.tensor(norm_stats["res_std"], dtype=torch.float32, device=device)
    from train_multiseed import build_adj  # noqa: E402
    adj = build_adj(data, args.graph, THRESHOLD, k_cand=args.graph_k_cand)

    mean_model = GATLSTM(
        input_fea=6, num_node=N, gat_hid=GAT_HID, gat_out=GAT_OUT, dropout=0,
        alpha=0.2, nheads=NHEADS, lstm_hid=args.hidden, lstm_out=6,
        lstm_layers=LSTM_LAYERS, pred_len=PRED_LEN,
    )
    mean_model = attach_starnet_forward(mean_model, device)
    mean_model.load_state_dict(torch.load(ckpt, map_location=device))
    mean_model.to(device)
    mean_model.eval()

    exp_name = f"starnet_unc_{args.dataset}_n{N}_seed{args.seed}"
    out_dir = RESULTS / "runs" / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{exp_name}.log"

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    log(f"dump stage-1 means from {ckpt} counts={counts}")
    dumped = dump_stage1_means(mean_model, loaders, adj, device, dt, res_mean_t, res_std_t)
    pickle.dump(dumped["test"]["idx"], open(out_dir / "1stageresult_0_test.pkl", "wb"))

    train_loader = make_unc_loader(dumped["train"], args.batch_size, shuffle=True, drop_last=True)
    valid_loader = make_unc_loader(dumped["valid"], args.batch_size, shuffle=False, drop_last=False)
    test_loader = make_unc_loader(dumped["test"], args.batch_size, shuffle=False, drop_last=False)

    unc = GATLSTMunc(
        input_fea=6, num_node=N, gat_hid=GAT_HID, gat_out=GAT_OUT, dropout=0,
        alpha=0.2, nheads=NHEADS, lstm_hid=args.hidden, lstm_out=6,
        lstm_layers=LSTM_LAYERS, pred_len=PRED_LEN,
    )
    unc = attach_unc_forward(unc, device)

    t0 = time.time()
    unc = train_unc(
        unc, adj, train_loader, valid_loader, args.lr, args.epochs, device, args.batch_size,
        log_fn=log, dt=dt, res_std_t=res_std_t,
    )
    train_time = time.time() - t0
    torch.save(unc.state_dict(), out_dir / "unc_model.pth")

    stats, mean, cov, y = eval_unc(unc, test_loader, adj, device, dt=dt, res_std_t=res_std_t)
    pickle.dump(cov, open(out_dir / "2stageresult_0_test.pkl", "wb"))
    pickle.dump(y, open(out_dir / "2stageresult_0_label.pkl", "wb"))
    record = {
        "experiment_id": exp_name,
        "dataset": args.dataset,
        "stage1_dir": str(stage1_dir),
        "seed": args.seed,
        "node_count": N,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_time_s": train_time,
        "sample_counts": counts,
        **stats,
    }
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=2))
    log(json.dumps({k: record[k] for k in ("nll", "coverage_95", "coverage_ece", "mean_error_m")}, indent=2))
    log(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
