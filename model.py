import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _zeros_hidden(layers, batch_size, hidden_size, device):
    h = torch.zeros(layers, batch_size, hidden_size, device=device)
    c = torch.zeros(layers, batch_size, hidden_size, device=device)
    return h, c


def fuse_spatial_lstm_input(x, spatial_out, concat_input: bool = True):
    """LSTM input: concat(raw residual window, GAT/GCN) or spatial features only."""
    if concat_input:
        return torch.concat((x, spatial_out), dim=3)
    return spatial_out


def _chol_cov_from_pair(out, output_size, num_node, pred_len):
    """Build two 3×3 SPD covariances from a (B, N, T, F*2) lower-tri pair head."""
    batch_size = out.shape[0]
    half = output_size // 2
    device = out.device
    var_p = torch.zeros((batch_size, num_node, pred_len, half, half), device=device, dtype=out.dtype)
    var_v = torch.zeros((batch_size, num_node, pred_len, half, half), device=device, dtype=out.dtype)
    variance = out.view(-1, num_node, pred_len, output_size, 2)
    identity = torch.eye(half, device=device, dtype=out.dtype)
    tril_indices = torch.tril_indices(row=half, col=half, offset=0, device=device)
    var_p[..., tril_indices[0], tril_indices[1]] = variance[..., 0]
    var_p = var_p @ var_p.transpose(-1, -2) + 1e-6 * identity
    var_v[..., tril_indices[0], tril_indices[1]] = variance[..., 1]
    var_v = var_v @ var_v.transpose(-1, -2) + 1e-6 * identity
    return var_p, var_v


class LSTM_pre(nn.Module):

    def __init__(self, input_size, hidden_size, num_node, output_size, lstm_layers, pred_len):
        super().__init__()
        self.output_size = output_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.pred_len = pred_len
        self.num_node = num_node
        self.lstm = nn.LSTM(
            input_size=input_size * num_node,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size * pred_len * num_node)

    def forward(self, x):
        self.lstm.flatten_parameters()
        h_0, c_0 = self.initHidden(x.size(0), x.device)
        _, (h_out, _) = self.lstm(x, (h_0, c_0))
        h_out = h_out[-1]
        out = self.fc(h_out)
        out = out.view(-1, self.num_node, self.pred_len, self.output_size)
        return out

    def initHidden(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        return _zeros_hidden(self.lstm_layers, batch_size, self.hidden_size, device)


class LSTM_unc(nn.Module):

    def __init__(self, input_size, hidden_size, num_node, output_size, lstm_layers, pred_len):
        super().__init__()
        self.output_size = output_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.pred_len = pred_len
        self.num_node = num_node
        self.lstm = nn.LSTM(
            input_size=input_size * num_node,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size * num_node * pred_len * 2)

    def forward(self, x):
        self.lstm.flatten_parameters()
        h_0, c_0 = self.initHidden(x.size(0), x.device)
        _, (h_out, _) = self.lstm(x, (h_0, c_0))
        h_out = h_out[-1]
        out = self.fc(h_out)
        out = out.view(-1, self.num_node, self.pred_len, self.output_size * 2)
        return _chol_cov_from_pair(out, self.output_size, self.num_node, self.pred_len)

    def initHidden(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        return _zeros_hidden(self.lstm_layers, batch_size, self.hidden_size, device)


class LSTM_joint(nn.Module):
    """Shared LSTM that emits residual mean and Cholesky covariance heads."""

    def __init__(self, input_size, hidden_size, num_node, output_size, lstm_layers, pred_len):
        super().__init__()
        self.output_size = output_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.pred_len = pred_len
        self.num_node = num_node
        self.lstm = nn.LSTM(
            input_size=input_size * num_node,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.fc_mean = nn.Linear(hidden_size, output_size * pred_len * num_node)
        self.fc_var = nn.Linear(hidden_size, output_size * num_node * pred_len * 2)

    def forward(self, x):
        self.lstm.flatten_parameters()
        h_0, c_0 = self.initHidden(x.size(0), x.device)
        _, (h_out, _) = self.lstm(x, (h_0, c_0))
        h_out = h_out[-1]
        mean = self.fc_mean(h_out).view(-1, self.num_node, self.pred_len, self.output_size)
        out = self.fc_var(h_out).view(-1, self.num_node, self.pred_len, self.output_size * 2)
        var_p, var_v = _chol_cov_from_pair(out, self.output_size, self.num_node, self.pred_len)
        return mean, var_p, var_v

    def initHidden(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        return _zeros_hidden(self.lstm_layers, batch_size, self.hidden_size, device)


class GraphAttentionLayer(nn.Module):

    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.concat = concat
        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        if h.dim() == 3:
            Wh = torch.matmul(h, self.W)
            B, N, _ = Wh.shape
            a_input = self._prepare_attentional_mechanism_input_batched(Wh)
            e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(-1))
            self.attn_logit = e
            zero_vec = -9e15 * torch.ones_like(e)
            attention = torch.where(adj > 0, e, zero_vec)
            attention = F.softmax(attention, dim=-1)
            self.attn_weights = attention
            attention = F.dropout(attention, self.dropout, training=self.training)
            h_prime = torch.matmul(attention, Wh)
            if self.concat:
                return F.elu(h_prime)
            return h_prime

        Wh = torch.mm(h, self.W)
        N = Wh.size(0)
        a_input = self._prepare_attentional_mechanism_input(Wh)
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(2))
        self.attn_logit = e
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        self.attn_weights = attention
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, Wh)
        if self.concat:
            return F.elu(h_prime)
        return h_prime

    def _prepare_attentional_mechanism_input_batched(self, Wh):
        B, N, _ = Wh.shape
        Wh1 = Wh.unsqueeze(2).expand(B, N, N, -1)
        Wh2 = Wh.unsqueeze(1).expand(B, N, N, -1)
        return torch.cat([Wh1, Wh2], dim=-1)

    def _prepare_attentional_mechanism_input(self, Wh):
        N = Wh.size(0)
        Wh1 = Wh.repeat(1, N).view(N * N, -1)
        Wh2 = Wh.repeat(N, 1)
        return torch.cat([Wh1, Wh2], dim=1).view(N, N, 2 * self.out_features)


class GAT(nn.Module):

    def __init__(self, nfeat, nhid, nclass, dropout, alpha, nheads):
        super().__init__()
        self.dropout = dropout
        self.nheads = nheads
        for i in range(nheads):
            setattr(self, f"attention_{i}", GraphAttentionLayer(nfeat, nhid, dropout=dropout, alpha=alpha, concat=True))
        self.out_att = GraphAttentionLayer(nhid * nheads, nclass, dropout=dropout, alpha=alpha, concat=False)

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        head_out = []
        attn_heads = []
        for i in range(self.nheads):
            att = getattr(self, f"attention_{i}")
            head_out.append(att(x, adj))
            attn_heads.append(att.attn_weights)
        self.attn_heads = torch.stack(attn_heads, dim=0)
        x = torch.cat(head_out, dim=-1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.out_att(x, adj)
        self.attn_out = self.out_att.attn_weights
        return F.elu(x)


class GCN(nn.Module):

    def __init__(self, nfeat, nhid1, nhid2, nout, dropout):
        super().__init__()
        self.gc1 = nn.Linear(nfeat, nhid1)
        self.gc2 = nn.Linear(nhid1, nhid2)
        self.gc3 = nn.Linear(nhid2, nout)
        self.dropout = dropout

    def forward(self, x, adj):
        if adj.dim() == 3:
            x = torch.matmul(adj, x)
        else:
            x = torch.matmul(adj, x)
        x = F.relu(self.gc1(x))
        x = F.dropout(x, self.dropout, training=self.training)
        if adj.dim() == 3:
            x = torch.matmul(adj, x)
        else:
            x = torch.matmul(adj, x)
        x = F.relu(self.gc2(x))
        x = F.dropout(x, self.dropout, training=self.training)
        if adj.dim() == 3:
            x = torch.matmul(adj, x)
        else:
            x = torch.matmul(adj, x)
        return self.gc3(x)


class GCNLSTM(nn.Module):

    def __init__(
        self, input_fea, num_node, gat_hid, gat_out, dropout, lstm_hid, lstm_out, lstm_layers, pred_len,
        concat_input=True,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.num_node = num_node
        self.input_fea = input_fea
        self.concat_input = bool(concat_input)
        self.input_lstm_fea = (input_fea + gat_out) if self.concat_input else gat_out
        self.gcn = GCN(nfeat=input_fea, nhid1=gat_hid, nhid2=gat_hid, nout=gat_out, dropout=dropout)
        self.lstm = LSTM_pre(
            input_size=self.input_lstm_fea, hidden_size=lstm_hid, num_node=num_node,
            output_size=lstm_out, lstm_layers=lstm_layers, pred_len=1,
        )

    def forward(self, x, adj):
        result = []
        batch_size, step_size, _, _ = x.shape
        for _ in range(self.pred_len):
            input_gat = x.reshape(batch_size * step_size, self.num_node, self.input_fea)
            input_adj = adj.expand(batch_size * step_size, -1, -1)
            output_gat = self.gcn(input_gat, input_adj)
            output_gat = output_gat.reshape(batch_size, step_size, self.num_node, -1)
            input_lstm = fuse_spatial_lstm_input(x, output_gat, self.concat_input)
            input_lstm = input_lstm.reshape(batch_size, step_size, self.num_node * self.input_lstm_fea)
            output_lstm = self.lstm(input_lstm)
            iter_out = output_lstm.reshape(batch_size, self.num_node, -1)
            result.append(iter_out)
            if self.pred_len > 1:
                x = torch.concat((x[:, 1:, :], iter_out.unsqueeze(1)), 1)
        return torch.stack(result, dim=2)


class GATLSTM(nn.Module):

    def __init__(
        self, input_fea, num_node, gat_hid, gat_out, dropout, alpha, nheads, lstm_hid, lstm_out, lstm_layers, pred_len,
        concat_input=True,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.num_node = num_node
        self.input_fea = input_fea
        self.concat_input = bool(concat_input)
        self.input_lstm_fea = (input_fea + gat_out) if self.concat_input else gat_out
        self.gat = GAT(nfeat=input_fea, nhid=gat_hid, nclass=gat_out, dropout=dropout, alpha=alpha, nheads=nheads)
        self.lstm = LSTM_pre(
            input_size=self.input_lstm_fea, hidden_size=lstm_hid, num_node=num_node,
            output_size=lstm_out, lstm_layers=lstm_layers, pred_len=1,
        )

    def forward(self, x, adj):
        result = []
        self.attn_history = []
        if x.dim() == 3:
            x = x.unsqueeze(-1)
        batch_size, step_size, _, _ = x.shape
        for _ in range(self.pred_len):
            input_gat = x.reshape(batch_size * step_size, self.num_node, self.input_fea)
            input_adj = adj.expand(batch_size * step_size, -1, -1)
            output_gat = self.gat(input_gat, input_adj)
            self.attn_history.append(self.gat.attn_heads.cpu())
            output_gat = output_gat.reshape(batch_size, step_size, self.num_node, -1)
            input_lstm = fuse_spatial_lstm_input(x, output_gat, self.concat_input)
            input_lstm = input_lstm.reshape(batch_size, step_size, self.num_node * self.input_lstm_fea)
            output_lstm = self.lstm(input_lstm)
            iter_out = output_lstm.reshape(batch_size, self.num_node, -1)
            result.append(iter_out)
            if self.pred_len > 1:
                x = torch.concat((x[:, 1:, :], iter_out.unsqueeze(1)), 1)
        return torch.stack(result, dim=2)


class GATLSTMunc(nn.Module):

    def __init__(
        self, input_fea, num_node, gat_hid, gat_out, dropout, alpha, nheads, lstm_hid, lstm_out, lstm_layers, pred_len,
        concat_input=True,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.num_node = num_node
        self.input_fea = input_fea
        self.concat_input = bool(concat_input)
        self.input_lstm_fea = (input_fea + gat_out) if self.concat_input else gat_out
        self.gat = GAT(nfeat=input_fea, nhid=gat_hid, nclass=gat_out, dropout=dropout, alpha=alpha, nheads=nheads)
        self.lstm = LSTM_unc(
            input_size=self.input_lstm_fea, hidden_size=lstm_hid, num_node=num_node,
            output_size=lstm_out, lstm_layers=lstm_layers, pred_len=1,
        )

    def forward(self, x, idx, adj):
        result_p, result_v = [], []
        batch_size, step_size, _, _ = x.shape
        for i in range(self.pred_len):
            input_gat = x.reshape(batch_size * step_size, self.num_node, self.input_fea)
            input_adj = adj.expand(batch_size * step_size, -1, -1)
            output_gat = self.gat(input_gat, input_adj)
            output_gat = output_gat.reshape(batch_size, step_size, self.num_node, -1)
            input_lstm = fuse_spatial_lstm_input(x, output_gat, self.concat_input)
            input_lstm = input_lstm.reshape(batch_size, step_size, self.num_node * self.input_lstm_fea)
            output_p, output_v = self.lstm(input_lstm)
            half = self.input_fea // 2
            iter_p = output_p.reshape(batch_size, self.num_node, half, -1)
            iter_v = output_v.reshape(batch_size, self.num_node, half, -1)
            result_p.append(iter_p)
            result_v.append(iter_v)
            x = torch.concat((x[:, 1:, :], idx[:, :, i, :].unsqueeze(1)), 1)
        return torch.stack(result_p, dim=2), torch.stack(result_v, dim=2)


class GATLSTMjoint(nn.Module):
    """STAR-Net that jointly emits residual mean and residual covariances."""

    def __init__(
        self, input_fea, num_node, gat_hid, gat_out, dropout, alpha, nheads, lstm_hid, lstm_out, lstm_layers, pred_len,
        concat_input=True,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.num_node = num_node
        self.input_fea = input_fea
        self.concat_input = bool(concat_input)
        self.input_lstm_fea = (input_fea + gat_out) if self.concat_input else gat_out
        self.gat = GAT(nfeat=input_fea, nhid=gat_hid, nclass=gat_out, dropout=dropout, alpha=alpha, nheads=nheads)
        self.lstm = LSTM_joint(
            input_size=self.input_lstm_fea, hidden_size=lstm_hid, num_node=num_node,
            output_size=lstm_out, lstm_layers=lstm_layers, pred_len=1,
        )

    def forward(self, x, adj):
        result, result_p, result_v = [], [], []
        if x.dim() == 3:
            x = x.unsqueeze(-1)
        batch_size, step_size, _, _ = x.shape
        for _ in range(self.pred_len):
            input_gat = x.reshape(batch_size * step_size, self.num_node, self.input_fea)
            input_adj = adj.expand(batch_size * step_size, -1, -1)
            output_gat = self.gat(input_gat, input_adj)
            output_gat = output_gat.reshape(batch_size, step_size, self.num_node, -1)
            input_lstm = fuse_spatial_lstm_input(x, output_gat, self.concat_input)
            input_lstm = input_lstm.reshape(batch_size, step_size, self.num_node * self.input_lstm_fea)
            mean, output_p, output_v = self.lstm(input_lstm)
            iter_out = mean.reshape(batch_size, self.num_node, -1)
            half = self.input_fea // 2
            iter_p = output_p.reshape(batch_size, self.num_node, half, -1)
            iter_v = output_v.reshape(batch_size, self.num_node, half, -1)
            result.append(iter_out)
            result_p.append(iter_p)
            result_v.append(iter_v)
            if self.pred_len > 1:
                x = torch.concat((x[:, 1:, :], iter_out.unsqueeze(1)), 1)
        return torch.stack(result, dim=2), torch.stack(result_p, dim=2), torch.stack(result_v, dim=2)
