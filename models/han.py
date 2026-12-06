"""HAN (Wang et al., WWW 2019) for multiplex graphs: a comparison model.

Each graph of the multiplex is one relation (meta-path). Node-level attention: one GAT layer per graph (multi-head, ELU,
self loops added, edge weights not used: the attention learns them). Semantic-level attention: the graphs' node
embeddings z_k are combined with weights beta = softmax_k(mean_i q' tanh(W z_k,i + b)). A linear layer gives the logits.
Featureless input (identity node features), as the GCN models: x = None stands for the identity, whose input dropout
is a dropout of the rows of the first linear weights (the same values without the n x n matmul).
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GAT(nn.Module):
    """GAT layer (GATConv of PyTorch Geometric, concatenated heads) on an edge list"""

    def __init__(self, num_in, num_hidden, heads, dropout):
        super().__init__()
        self.lin = nn.Linear(num_in, heads * num_hidden, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, num_hidden))
        self.att_dst = nn.Parameter(torch.empty(1, heads, num_hidden))
        self.bias = nn.Parameter(torch.zeros(heads * num_hidden))
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.heads, self.num_hidden, self.dropout = heads, num_hidden, dropout

    def forward(self, x, edges, keep=None):
        """x [n, num_in] or None (identity; keep = the input dropout mask of its diagonal), edges [2, E] (source,
        target), self loops included"""
        src, dst = edges
        if x is None:
            h = self.lin.weight.T if keep is None else keep[:, None] * self.lin.weight.T
        else:
            h = self.lin(x)
        n = h.shape[0]
        h = h.view(n, self.heads, self.num_hidden)                               # [n, H, d]
        e = F.leaky_relu((h * self.att_src).sum(-1)[src] + (h * self.att_dst).sum(-1)[dst], 0.2)   # [E, H]
        e_max = torch.full((n, self.heads), -torch.inf).scatter_reduce(0, dst[:, None].expand_as(e), e, "amax")
        a = torch.exp(e - e_max[dst])
        a = a / torch.zeros(n, self.heads).index_add(0, dst, a)[dst]             # softmax over each target's edges
        a = F.dropout(a, p=self.dropout, training=self.training)
        out = torch.zeros(n, self.heads, self.num_hidden).index_add(0, dst, a[:, :, None] * h[src])
        return out.reshape(n, -1) + self.bias


class HAN(nn.Module):
    def __init__(self, num_in, num_hidden, num_graph, num_class=2, heads=8, dropout=0.0, att_dim=128):
        super().__init__()
        self.gats = nn.ModuleList([GAT(num_in, num_hidden, heads, dropout) for _ in range(num_graph)])
        self.sem = nn.Sequential(nn.Linear(heads * num_hidden, att_dim), nn.Tanh(), nn.Linear(att_dim, 1, bias=False))
        self.lin = nn.Linear(heads * num_hidden, num_class)
        self.dropout = dropout

    def forward(self, x, edge_lists):
        keep = None
        if x is None:
            n = self.gats[0].lin.weight.shape[1]
            keep = F.dropout(torch.ones(n), p=self.dropout, training=self.training) if self.dropout > 0 else None
        else:
            x = F.dropout(x, p=self.dropout, training=self.training)
        z = torch.stack([F.elu(g(x, e, keep)) for g, e in zip(self.gats, edge_lists)])  # [K, n, H*d]
        beta = torch.softmax(self.sem(z).mean(dim=1), dim=0)                     # [K, 1]
        z = (beta[:, :, None] * z).sum(dim=0)
        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.lin(z)


def han_edges(W_list):
    """edge lists [2, E] (source, target) of the graphs, self loops added"""
    out = []
    for W in W_list:
        A = W != 0
        np.fill_diagonal(A, True)
        src, dst = np.nonzero(A)                     # W[src, dst] != 0: src -> dst (the graphs are symmetric)
        out.append(torch.tensor(np.stack([src, dst]), dtype=torch.long))
    return out
