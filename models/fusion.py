"""Graph fusion of the multiplex graphs: SGF weights, similarity network fusion (SNF) and its variants.

All matrices are dense numpy float64 arrays (the graphs have 511 nodes).

  sgf_weights      weights alpha of the graphs from the labelled nodes (Semi-supervised Graph Fusion): solves
                   sum_j tr(L_i L_j) alpha_j = n - y' L_i y for alpha, with L_i the normalised Laplacians and y the
                   training labels as +1 / -1 (0 for the other nodes)
  snf              SNF (Wang et al., 2014) cross-diffusion of the status matrices P_i through the local affinities S_i,
                   with the options of the proposed variants:
                     cross_alpha  (the "P" variants) each graph diffuses the others' status matrices weighted by
                                  softmax(alpha) over the other graphs, not by their plain mean
                     fuse_alpha   (the "*" variants) the fused matrix is sum_i softmax(alpha)_i P_i, not the
                                  symmetrised mean of the P_i
  status_matrix    initial status matrix P of SNF from node embeddings: the SNF similarity kernel, normalised
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import laplacian


def softmax(a):
    a = np.asarray(a, dtype=np.float64)
    return np.exp(a) / np.sum(np.exp(a))


def normalized_laplacian(W):
    """symmetric normalised Laplacian of W (scipy; the diagonal of W is ignored)"""
    return laplacian(W, normed=True) + 0


def sgf_weights(L_list, y_ssl):
    """alpha (not normalised) of the graphs with Laplacians L_list for the labels y_ssl (+1 / -1 / 0 = unlabelled)"""
    m, n = len(L_list), L_list[0].shape[0]
    trm = np.array([[np.sum(L_list[i] * L_list[j].T) for j in range(m)] for i in range(m)])   # tr(L_i L_j)
    smooth = np.array([n - y_ssl @ L_list[i] @ y_ssl for i in range(m)])
    return np.linalg.solve(trm, smooth)


def similarity_kernel(X, mu=0.5):
    """SNF affinity of the rows of X: exp(-d^2 / (mu * eps)), eps the mean of the two nodes' mean distances and d"""
    sq = np.sum(X * X, axis=1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))
    np.fill_diagonal(dist, 0)
    e = dist.mean(axis=0)[:, None]
    eps = (e + e.T + dist) / 3
    return np.exp(-(dist ** 2) / (mu * eps))


def _normalize(P):
    """SNF normalisation: off-diagonal rows sum to 1/2, diagonal 1/2"""
    P = P.copy()
    np.fill_diagonal(P, 0)
    P = P * (1 / P.sum(axis=1))[:, None] / 2
    np.fill_diagonal(P, 0.5)
    return P


def status_matrix(H, mu=0.5):
    """initial SNF status matrix of the node embeddings H [n, d]"""
    return _normalize(similarity_kernel(H, mu))


def snf(P_list, S_list, num_iter, cross_alpha=None, fuse_alpha=None):
    """fused n x n matrix of the status matrices P_list and local affinities S_list (module docstring)"""
    m = len(P_list)
    P = [p.copy() for p in P_list]
    S_list = [sparse.csr_matrix(s) for s in S_list]  # S P S' with the sparse local affinities (same values, faster)
    for _ in range(num_iter):
        prev = P
        P = []
        for i in range(m):
            if cross_alpha is None:
                w = np.full(m, 1 / (m - 1))
            else:
                a = np.array(cross_alpha, dtype=np.float64)
                a[i] = -np.inf
                w = softmax(a)
            P_sum = sum(w[j] * prev[j] for j in range(m) if j != i)
            P.append(_normalize((S_list[i] @ (S_list[i] @ P_sum).T).T))
    if fuse_alpha is None:
        P_int = sum(P) / m
        return (P_int + P_int.T) / 2
    w = softmax(fuse_alpha)
    return sum(w[i] * P[i] for i in range(m))
