"""Original GATLSTM training loss (position Euclidean + down-weighted velocity)."""
import torch


def MSE(labels, mean):
    x = (labels - mean) ** 2
    eu = torch.sqrt(torch.sum(x[..., :3], axis=-1) + torch.sum(0.01 * x[..., 3:], axis=-1))
    return torch.mean(eu)
