"""Label propagation (graph-regularised least squares; Zhou et al., 2004): the classifier of the classic comparison models.

  f = (I + mu L)^-1 y,  L the normalised Laplacian of the (fused) graph, y the training labels as +1 / -1 (0 for the
  other nodes); f is the score of the positive class. mu > 0 sets the smoothness (Zhou et al.'s alpha = mu / (1 + mu)).
Used on the mean of the graphs (LP), on the SGF-weighted graph (SGF; Shin et al., 2007, as the graph of iGCN) and on the
SNF-fused graph of the raw graphs (SNF; Wang et al., 2014).
"""
import numpy as np

from models.fusion import normalized_laplacian


def propagate(W, y_ssl, mu):
    L = normalized_laplacian(W)
    return np.linalg.solve(np.eye(len(y_ssl)) + mu * L, y_ssl.astype(np.float64))
