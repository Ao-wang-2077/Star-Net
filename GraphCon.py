import torch


def distance_torch(coordinates):
    coords = coordinates[:, :, :3]  # 形状 (n, 161, 3)
    # coords = torch.exp(coords_in * 10) - 10000
    coords_square = coords.pow(2).sum(dim=-1, keepdim=True)  # 形状 (n, 161, 1)
    coords_transpose_square = coords_square.transpose(1, 2)  # 形状 (n, 1, 161)
    cross_term = torch.bmm(coords, coords.transpose(1, 2))  # 形状 (n, 161, 161)
    distance_matrix = coords_square + coords_transpose_square - 2 * cross_term  # 形状 (n, 161, 161)

    distance_matrix = torch.sqrt(torch.clamp(distance_matrix, min=0.0))
    return distance_matrix
def adj_eu(co,k):
    # pdb.set_trace()
    co = torch.tensor(co)
    eu_mx = distance_torch(co.transpose(0,1))
    eu_mx = torch.mean(eu_mx, 0)
    variances_eu = torch.var(eu_mx)
    # pdb.set_trace()
    adj_mx_eu = torch.exp(-eu_mx**2/variances_eu)
    adj_mx_eu = torch.where(torch.abs(adj_mx_eu) < k, torch.zeros_like(adj_mx_eu), adj_mx_eu)
    # th = torch.sqrt(-torch.log(k)*variances_eu)
    # print(th)
    return adj_mx_eu
def sym_adj(adj):
    """Symmetrically normalize a batch of adjacency matrices."""
    # Convert adjacency matrix to float tensor
    adj = adj.float()
            
    # Compute the degree of each node for each graph in the batch
    rowsum = torch.sum(adj, dim=2)  # Shape: [batch_size, num_nodes]
            
    # Compute D^(-1/2) for each graph in the batch
    d_inv_sqrt = torch.pow(rowsum, -0.5)  # Shape: [batch_size, num_nodes]
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.  # Handle division by zero (isolated nodes)
            
    # Create diagonal matrix D^(-1/2) for each graph in the batch
    d_mat_inv_sqrt = torch.diag_embed(d_inv_sqrt)  # Shape: [batch_size, num_nodes, num_nodes]
            
    # Compute the normalized adjacency matrix: D^(-1/2) * A * D^(-1/2)
    normalized_adj = torch.bmm(torch.bmm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
    return normalized_adj

def build_knn_graph(adj: torch.Tensor, k: int, mode: str = 'similarity') -> (torch.Tensor, torch.Tensor, torch.Tensor):
    """
    构造 KNN 图。

    参数：
        adj   (torch.Tensor): [N, N] 全连接邻接矩阵。
                             如果 mode='similarity'，表示相似度（越大越邻近）；
                             如果 mode='distance'，表示距离（越小越邻近）。
        k     (int):         每个节点保留的邻居数量。
        mode  (str):         'similarity' 或 'distance'。

    返回：
        knn_adj (torch.Tensor): [N, N] 二值 KNN 邻接矩阵（1 表示保留该条边）。
        indices (torch.Tensor): [N, k] 每个节点保留的 k 个邻居的下标。
        values  (torch.Tensor): [N, k] 对应的相似度或距离值。
    """
    N = adj.size(0)
    assert adj.dim() == 2 and adj.size(1) == N, "adj 必须是 N×N 矩阵"
    assert mode in ('similarity', 'distance')

    # 不考虑自环
    idx = torch.arange(N)
    if mode == 'similarity':
        # 把自相似设置为 -inf，这样 topk 时不会选到自己
        adj = adj.clone()
        adj[idx, idx] = float('-inf')
        # 选最大值
        values, indices = torch.topk(adj, k=k, dim=1)
    else:
        # distance 模式：把自距离设置为 +inf，选最小值
        adj = adj.clone()
        adj[idx, idx] = float('inf')
        values, indices = torch.topk(-adj, k=k, dim=1)
        values = -values  # 恢复为正的距离值

    # 构造二值邻接矩阵
    knn_adj = torch.zeros_like(adj, dtype=torch.uint8)
    rows = idx.view(-1, 1).expand(-1, k)
    knn_adj[rows, indices] = 1

    return knn_adj, indices, values