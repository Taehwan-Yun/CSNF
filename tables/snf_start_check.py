"""Does SNFGCN's fused graph depend on the sGCN embeddings? (the README note and models/snfgcn-e2e.py)

  python -B tables/snf_start_check.py            # seed 0, fold 0 of every label rate and class (about 2 minutes)

SNFGCN fuses the status matrices P_k of the sGCN embeddings with SNF through the local affinities S_k = W_k + I. Here
SNF starts from three kinds of P_k (with SNFGCN's settings, config/models/SNFGCN.yaml):
  trained    the sGCN embeddings, as SNFGCN
  random     standard normal embeddings of the same shape
  constant   the same matrix for every graph (diagonal 1/2, every other entry 1/(2(n - 1)))
and prints how far each fused graph is from SNFGCN's (relative Frobenius distance) after 1, 5 and --snf_iter iterations,
and the test AUROC of SNFGCN's GCN trained on each (same splits and initial weights).
"""
import os
import sys

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.dataset import load_multiplex, splits                                  # noqa: E402
from exp.exp_classification import Split, gcn_on_graph, stage1                   # noqa: E402
from models.fusion import snf, status_matrix                                     # noqa: E402
from utils.args import build_parser                                              # noqa: E402
from utils.metrics import auroc                                                  # noqa: E402
from utils.setup import prepare_args, stage1_args                                # noqa: E402


def main():
    parser = build_parser()
    args = prepare_args(parser, ["--model", "SNFGCN", "--cache_dir", "results/cache"] + sys.argv[1:])
    s1 = stage1_args(parser, args)
    W_list, labels = load_multiplex(args.data)
    n = len(labels)
    S = [W + np.eye(n) for W in W_list]
    const = np.full((n, n), 0.5 / (n - 1))
    np.fill_diagonal(const, 0.5)
    rng = np.random.default_rng(0)
    iters = sorted({1, 5, args.snf_iter})
    dist = {(k, t): [] for k in ("random", "constant") for t in iters}
    score = {"trained": [], "random": [], "constant": []}
    for rate in args.label_rates:
        for c in sorted(np.unique(labels)):
            y = (labels == c).astype(np.int64)
            tr, va, te = splits(y, rate, 0, args.folds, args.valid_size)[0]
            split = Split(y, tr, va, te, (0, rate, int(c), 0))
            _, H, _, _ = stage1(W_list, split, s1)
            P = {"trained": [status_matrix(MinMaxScaler().fit_transform(h.astype(np.float64)), args.snf_mu) for h in H],
                 "random": [status_matrix(MinMaxScaler().fit_transform(rng.normal(size=h.shape)), args.snf_mu)
                            for h in H],
                 "constant": [const] * len(H)}
            for t in iters:
                ref = snf(P["trained"], S, t)
                for k in ("random", "constant"):
                    dist[(k, t)].append(np.linalg.norm(snf(P[k], S, t) - ref) / np.linalg.norm(ref))
            for k in score:
                prob = gcn_on_graph(snf(P[k], S, args.snf_iter), split, args, "final")[0]
                score[k].append(auroc(y[te], prob[te]))
    print(f"relative distance of the fused graph from SNFGCN's (max over {len(score['trained'])} splits):")
    for k in ("random", "constant"):
        print(f"  {k:9s}" + "".join(f"  {t:2d} iterations: {max(dist[(k, t)]):.1e}" for t in iters))
    print("test AUROC of the GCN on the fused graph (mean): "
          + ", ".join(f"{k} {np.mean(v):.4f}" for k, v in score.items()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
