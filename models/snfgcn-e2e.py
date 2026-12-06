"""SNFGCN-E2E: SNFGCN as one model trained end to end, with similarity network fusion (SNF; Wang et al., Nature Methods
2014) used as a loss.

SNFGCN trains in three separate steps (sGCN per graph -> SNF of their embeddings in numpy -> a new GCN on the fused
graph). SNF cannot simply become a differentiable layer between the two GCNs: its cross-diffusion forgets the starting
status matrices (each iteration shrinks their influence about tenfold), so the fused graph is that of the raw graphs
whatever embeddings it starts from (tables/snf_start_check.py: trained, random or constant, the same graph to 1e-14 and
the same AUROC) and no gradient reaches the embeddings through it. So SNF enters here in the two places where it does
carry information:

  encoders     one graph convolution per graph k (as sGCN's): H_k = A_hat_k X W_k + b_k, X the identity
  classifier   one graph convolution on the SNF graph of the raw graphs (the graph that SNFGCN's GCN uses, computed
               once with models/fusion.snf) of the encoders' output, then linear (as SNFGCN's GCN):
                 Z = A_hat_F [ReLU(H_1) ... ReLU(H_K)] W + b,  logits = linear(dropout(ReLU(Z)))
  loss         CE(logits on the training nodes)
               + snf_loss * mean_k ||P_k - R_k||^2,   R_k = normalise(S_k mean_{j != k}(P_j) S_k')  (squared Frobenius)
               P_k = SNF status matrix of the min-max scaled H_k (as SNFGCN, differentiable), S_k = W_k + I:
               SNF's cross-diffusion step as a loss. It is 0 when the embeddings' similarity networks are a fixed point
               of SNF, so each encoder learns a similarity network that agrees with the other graphs diffused through
               its own (at initialisation it is about as large as the CE, so snf_loss near 1 weighs the two alike)
snf_loss = 0 is the same model without the SNF loss. All parts train together with one optimizer.

The file name has a hyphen, as asked, so it is loaded with importlib (models/__init__.load_snfgcn_e2e).
"""
import math
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.fusion import _normalize as snf_normalize, snf
from models.gcn import gcn_adjacency


def _sparse(W):
    """torch sparse (CSR) float32 tensor of the dense numpy matrix W"""
    idx = np.nonzero(W)
    t = torch.sparse_coo_tensor(np.stack(idx), W[idx].astype(np.float32), W.shape, check_invariants=False)
    with warnings.catch_warnings():                   # "sparse CSR support is in beta" (torch.sparse.mm with CSR works)
        warnings.simplefilter("ignore", UserWarning)
        return t.coalesce().to_sparse_csr()


def _normalize(P, off, half_eye):
    """SNF normalisation: off-diagonal rows sum to 1/2, diagonal 1/2 (differentiable); off = 1 - I, half_eye = I / 2"""
    P = P * off
    return P * (0.5 / P.sum(dim=1, keepdim=True)) + half_eye


class _SPSt(torch.autograd.Function):
    """S P S' for a fixed sparse S (CSR, with its transpose St precomputed), differentiable in P"""

    @staticmethod
    def forward(ctx, P, S, St):
        ctx.S, ctx.St = S, St
        Q = torch.sparse.mm(S, P)                                            # S P
        return torch.sparse.mm(S, Q.T.contiguous()).T.contiguous()           # (S (S P)')' = S P S'

    @staticmethod
    def backward(ctx, G):
        A = torch.sparse.mm(ctx.St, G)                                       # S' G
        return torch.sparse.mm(ctx.St, A.T.contiguous()).T.contiguous(), None, None   # S' G S


def _status(H, mu, off, half_eye):
    """SNF status matrix of the embeddings H [n, d] after min-max scaling per column (as SNFGCN, differentiable)"""
    lo, hi = H.min(dim=0).values, H.max(dim=0).values
    rng = torch.where(hi - lo > 0, hi - lo, torch.ones_like(hi))
    X = (H - lo) / rng
    sq = (X * X).sum(dim=1)
    d2 = (sq[:, None] + sq[None, :] - 2 * X @ X.T).clamp_min(1e-12)
    dist = d2.sqrt() * off
    e = dist.mean(dim=0)[:, None]
    eps = (e + e.T + dist) / 3
    return _normalize(torch.exp(-(dist ** 2) / (mu * eps)), off, half_eye)


def _glorot(rows, cols):
    a = math.sqrt(6.0 / (rows + cols))
    return nn.Parameter(torch.empty(rows, cols).uniform_(-a, a))


class SNFGCNE2E(nn.Module):
    def __init__(self, W_list, hidden, num_class=2, dropout=0.0, snf_iter=20, snf_mu=0.5, snf_loss=1.0):
        super().__init__()
        n, m = W_list[0].shape[0], len(W_list)
        S = [W + np.eye(n) for W in W_list]
        fused = snf([snf_normalize(W) for W in W_list], S, snf_iter)        # SNF of the raw graphs (models.SNF's)
        self.A_hat = [gcn_adjacency(W) for W in W_list]
        self.A_fused = gcn_adjacency(fused)
        self.S, self.St = [_sparse(s) for s in S], [_sparse(s.T.copy()) for s in S]
        self.off, self.half_eye = 1.0 - torch.eye(n), 0.5 * torch.eye(n)
        self.enc_weight = nn.ParameterList([_glorot(hidden, n) for _ in range(m)])
        self.enc_bias = nn.ParameterList([nn.Parameter(torch.zeros(hidden)) for _ in range(m)])
        self.weight = _glorot(hidden, hidden * m)
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.lin = nn.Linear(hidden, num_class)
        self.dropout, self.snf_mu, self.snf_w = dropout, snf_mu, snf_loss
        self._H = None

    def forward(self, *_):
        H = [A @ w.T + b for A, w, b in zip(self.A_hat, self.enc_weight, self.enc_bias)]
        X = torch.cat([F.relu(h) for h in H], dim=1)
        Z = self.A_fused @ (X @ self.weight.T) + self.bias
        out = self.lin(F.dropout(F.relu(Z), p=self.dropout, training=self.training))
        if self.training:
            self._H = H                                                      # for extra_loss
        return out

    def extra_loss(self):
        """snf_loss * the SNF loss of the last training forward pass (module docstring)"""
        if not self.snf_w:
            return 0.0
        P = [_status(h, self.snf_mu, self.off, self.half_eye) for h in self._H]
        total, m, loss = sum(P), len(P), 0.0
        for k in range(m):
            R = _normalize(_SPSt.apply((total - P[k]) / (m - 1), self.S[k], self.St[k]), self.off, self.half_eye)
            loss = loss + ((P[k] - R) ** 2).sum()
        return self.snf_w * loss / m
