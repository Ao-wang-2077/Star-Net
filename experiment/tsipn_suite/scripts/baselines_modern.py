"""Lightweight modern baselines for fair comparison under the same residual pipeline."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProbLSTM(nn.Module):
    """Probabilistic LSTM mean head (same interface as LSTM_pre)."""

    def __init__(self, input_size, hidden_size, num_node, output_size, lstm_layers, pred_len):
        super().__init__()
        self.num_node = num_node
        self.output_size = output_size
        self.pred_len = pred_len
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.lstm = nn.LSTM(input_size, hidden_size, lstm_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size * pred_len * num_node)

    def forward(self, x):
        self.lstm.flatten_parameters()
        h0 = torch.zeros(self.lstm_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.lstm_layers, x.size(0), self.hidden_size, device=x.device)
        _, (h, _) = self.lstm(x, (h0, c0))
        out = self.fc(h[-1])
        return out.view(-1, self.num_node, self.pred_len, self.output_size)


class GraphWaveNetLite(nn.Module):
    """
    Dilated TCN + graph diffusion baseline (WaveNet-inspired, compact).
    Input: (B, T, N, F) residual features; Adj: (N, N)
    Output: (B, N, pred_len, F)
    """

    def __init__(self, num_node, in_dim=6, hid=32, pred_len=12, n_layers=4, dropout=0.1):
        super().__init__()
        self.num_node = num_node
        self.pred_len = pred_len
        self.in_dim = in_dim
        self.start = nn.Conv2d(in_dim, hid, kernel_size=(1, 1))
        self.filters = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.skip = nn.ModuleList()
        self.gconv = nn.ModuleList()
        receptive = 1
        for i in range(n_layers):
            dil = 2 ** i
            self.filters.append(nn.Conv2d(hid, hid, kernel_size=(1, 2), dilation=dil))
            self.gates.append(nn.Conv2d(hid, hid, kernel_size=(1, 2), dilation=dil))
            self.skip.append(nn.Conv2d(hid, hid, kernel_size=(1, 1)))
            self.gconv.append(nn.Linear(hid, hid))
            receptive += dil
        self.receptive = receptive
        self.end1 = nn.Conv2d(hid, hid, kernel_size=(1, 1))
        self.end2 = nn.Conv2d(hid, pred_len * in_dim, kernel_size=(1, 1))
        self.dropout = dropout

    def forward(self, x, adj):
        # x: (B, T, N, F) -> (B, F, N, T)
        x = x.permute(0, 3, 2, 1)
        # pad time for causal dilated conv
        need = self.receptive - x.size(-1) + x.size(-1)
        # ensure length >= receptive
        if x.size(-1) < self.receptive:
            x = F.pad(x, (self.receptive - x.size(-1), 0))
        else:
            # still pad one step for kernel size 2
            x = F.pad(x, (1, 0))
        x = self.start(x)
        skip_sum = 0
        # normalize adj
        a = adj.float()
        a = a / (a.sum(-1, keepdim=True).clamp_min(1e-6))
        for filt, gate, skip, g in zip(self.filters, self.gates, self.skip, self.gconv):
            res = x
            f = torch.tanh(filt(x))
            g_ = torch.sigmoid(gate(x))
            x = f * g_
            # graph mix on channel features at last time
            # x: (B, C, N, T')
            xt = x.permute(0, 3, 2, 1)  # B,T,N,C
            xt = torch.matmul(a, xt)
            xt = g(xt)
            x = xt.permute(0, 3, 2, 1)
            s = skip(x)
            skip_sum = skip_sum + s[..., -1:]
            x = x + res[..., -x.size(-1) :]
            x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(skip_sum)
        x = F.relu(self.end1(x))
        x = self.end2(x)  # (B, pred*F, N, 1)
        B, _, N, _ = x.shape
        x = x.squeeze(-1).view(B, self.pred_len, self.in_dim, N).permute(0, 3, 1, 2)
        return x


class STTransformerLite(nn.Module):
    """Temporal Transformer encoder + linear forecast head (no spatial mixing)."""

    def __init__(self, num_node, in_dim=6, d_model=64, nhead=4, nlayers=2, pred_len=12, dropout=0.1):
        super().__init__()
        self.num_node = num_node
        self.pred_len = pred_len
        self.in_dim = in_dim
        self.input_proj = nn.Linear(in_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        # Broadcast over batch and time: (1, 1, N, d_model)
        self.node_embed = nn.Parameter(torch.randn(1, 1, num_node, d_model) * 0.02)
        self.head = nn.Linear(d_model, pred_len * in_dim)

    def forward(self, x, adj=None):
        # x: (B, T, N, F)
        B, T, N, F = x.shape
        h = self.input_proj(x) + self.node_embed
        # attend over time per node
        h = h.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        h = self.encoder(h)
        h = h[:, -1, :]  # last time
        out = self.head(h).view(B, N, self.pred_len, self.in_dim)
        return out


class _GATLayer(nn.Module):
    """Single-head GAT layer on (B, N, F) with binary/weighted adj support mask."""

    def __init__(self, in_dim, out_dim, dropout=0.1, alpha=0.2):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.empty(2 * out_dim))
        nn.init.xavier_uniform_(self.W.weight, gain=1.414)
        nn.init.xavier_uniform_(self.a.unsqueeze(0), gain=1.414)
        self.leaky = nn.LeakyReLU(alpha)
        self.dropout = dropout

    def forward(self, h, adj):
        # h: (B, N, F), adj: (N, N) or (B, N, N)
        Wh = self.W(h)  # (B, N, C)
        B, N, C = Wh.shape
        Wh_i = Wh.unsqueeze(2).expand(B, N, N, C)
        Wh_j = Wh.unsqueeze(1).expand(B, N, N, C)
        e = self.leaky((torch.cat([Wh_i, Wh_j], dim=-1) * self.a).sum(-1))  # (B,N,N)
        if adj.dim() == 2:
            mask = adj.unsqueeze(0).expand(B, -1, -1)
        else:
            mask = adj
        e = e.masked_fill(mask <= 0, -9e15)
        attn = F.softmax(e, dim=-1)
        attn = F.dropout(attn, self.dropout, training=self.training)
        return torch.matmul(attn, Wh)


class STTransformerGAT(nn.Module):
    """Spatial-then-temporal ST model.

    Pipeline (per sample):
      1) For each time t: GAT aggregates neighbor residual features → node state
      2) Per-node temporal Transformer over the T aggregated states
      3) One-shot linear head → pred_len residual steps

    Input:  x (B, T, N, F), adj (N, N)
    Output: (B, N, pred_len, F)
    """

    def __init__(
        self,
        num_node,
        in_dim=6,
        d_model=64,
        nhead=4,
        nlayers=2,
        pred_len=12,
        gat_heads=4,
        gat_dropout=0.1,
        dropout=0.1,
        alpha=0.2,
    ):
        super().__init__()
        self.num_node = num_node
        self.pred_len = pred_len
        self.in_dim = in_dim
        self.d_model = d_model
        assert d_model % gat_heads == 0
        head_dim = d_model // gat_heads
        self.in_proj = nn.Linear(in_dim, d_model)
        self.gat_heads = nn.ModuleList(
            [_GATLayer(d_model, head_dim, dropout=gat_dropout, alpha=alpha) for _ in range(gat_heads)]
        )
        self.gat_out = nn.Linear(d_model, d_model)
        self.gat_norm = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.node_embed = nn.Parameter(torch.randn(1, 1, num_node, d_model) * 0.02)
        self.head = nn.Linear(d_model, pred_len * in_dim)

    def _spatial_aggregate(self, x, adj):
        """x: (B, T, N, F) → (B, T, N, d_model) after per-frame GAT."""
        B, T, N, _ = x.shape
        h = self.in_proj(x)  # (B,T,N,d)
        # flatten time into batch for one batched GAT over B*T graphs
        hb = h.reshape(B * T, N, self.d_model)
        if adj.dim() == 2:
            adj_b = adj
        else:
            # (B,N,N) → repeat over T
            adj_b = adj.unsqueeze(1).expand(-1, T, -1, -1).reshape(B * T, N, N)
        heads = [g(hb, adj_b) for g in self.gat_heads]
        agg = torch.cat(heads, dim=-1)  # (B*T, N, d)
        agg = self.gat_out(agg)
        # residual: keep self features + neighborhood aggregate
        agg = self.gat_norm(agg + hb)
        return agg.view(B, T, N, self.d_model)

    def forward(self, x, adj):
        if adj is None:
            raise ValueError("STTransformerGAT requires adj for spatial aggregation")
        B, T, N, _ = x.shape
        h = self._spatial_aggregate(x, adj) + self.node_embed
        # temporal encoder per node
        h = h.permute(0, 2, 1, 3).reshape(B * N, T, self.d_model)
        h = self.encoder(h)
        h = h[:, -1, :]
        out = self.head(h).view(B, N, self.pred_len, self.in_dim)
        return out
