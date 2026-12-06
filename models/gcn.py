"""GCN of the original code: one graph convolution (featureless input: identity node features), ReLU, dropout, linear.

The convolution is GCNConv of PyTorch Geometric (add_self_loops=True) computed with a dense normalised adjacency, which
is exact and much faster on these 511-node graphs (the fused SNF graphs are dense):
  A_hat = D^-1/2 (A + I_missing)^T D^-1/2,  d = column sums of A + I_missing,
where I_missing adds a self loop of weight 1 only to the nodes without one (an existing self loop keeps its weight), and
the transpose is the message direction of GCNConv for an asymmetric A (source row -> target column).

forward returns logits; embed returns the convolution output before the ReLU (the node embeddings that the proposed
models fuse with SNF). x = None stands for the identity node features (x @ W' = W', the same values without the matmul).
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def gcn_adjacency(A):
    """A_hat (torch float32) of the dense adjacency A (module docstring)"""
    A = np.array(A, dtype=np.float64)
    diag = np.diag(A).copy()
    diag[diag == 0] = 1.0
    np.fill_diagonal(A, diag)
    d = A.sum(axis=0)
    d_inv_sqrt = np.where(d > 0, 1 / np.sqrt(d), 0.0)
    return torch.tensor(d_inv_sqrt[:, None] * A.T * d_inv_sqrt[None, :], dtype=torch.float32)


class GCN(nn.Module):
    def __init__(self, num_in, num_hidden, num_class=2, dropout=0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_hidden, num_in))      # GCNConv's linear (no bias), glorot init
        self.bias = nn.Parameter(torch.zeros(num_hidden))
        a = math.sqrt(6.0 / (num_in + num_hidden))
        nn.init.uniform_(self.weight, -a, a)
        self.lin = nn.Linear(num_hidden, num_class)
        self.dropout = dropout

    def embed(self, x, A_hat):
        return A_hat @ (self.weight.T if x is None else x @ self.weight.T) + self.bias

    def forward(self, x, A_hat):
        h = F.relu(self.embed(x, A_hat))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin(h)
