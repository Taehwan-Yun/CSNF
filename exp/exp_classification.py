"""One run (called by run.py): one model and one seed over every label rate, class and fold (data/dataset.py).

Per split, the model gives a positive-class score to every node (transductive), from which AUROC and AUPRC are computed on
the validation and the test nodes (utils/metrics.py). The test nodes are used for nothing else.

Training of a GCN (sGCN, iGCN, the proposed models' final GCN) or HAN: full batch, Adam (--lr, --weight_decay), learning
rate lr * lr_decay ** (e - 1) in epoch e, cross-entropy on the training nodes. After every epoch the model is scored on
the validation nodes; the epoch with the best --select_metric (the validation cross-entropy by default, as the original
code's early stopping; ties keep the earlier epoch) is kept, and training stops after --patience epochs without a better one. --original trains as the original code did:
the softmax output fed to the cross-entropy (a second softmax inside it), early stopping on the validation loss of the
output computed before the optimizer step, and the weights of the last epoch.

Pipelines (models/__init__.py):
  sGCN        GCN on graph --graph
  iGCN        GCN on sum_k softmax(alpha)_k W_k, alpha the SGF weights of the training labels
  eGCN        mean of the sGCN scores of the graphs
  SNFGCN*     sGCN of every graph -> node embeddings H_k (convolution output, min-max scaled) -> status matrices
              P_k = SNF kernel of H_k, local affinities S_k = W_k + I -> SNF (variant options) -> GCN on the fused graph
  SNFGCN-E2E  one model: GCN of every graph -> GCN on the SNF graph of the raw graphs, SNF also a loss
              (models/snfgcn-e2e.py)
  HAN         HAN on the graphs
  LP, SGF     label propagation on the mean graph, on the SGF-weighted graph
  SNF         label propagation on SNF of the raw graphs (P_k = W_k normalised, S_k = W_k + I)
eGCN and the proposed models train their sGCNs with the settings of sGCN (utils/setup.stage1_args), so they are the same
sGCNs that the sGCN runs train (same settings, same seeds); --cache_dir keeps them on disk for the next run.

Each training seeds torch with a number made of the seed, the label rate, the class, the fold and its role (which sGCN
or the final model), so a split's result does not depend on the other splits or on the order of the runs.

Run folder <output_dir>/<exp_name>/<model>/run_<seed>/ (<model> is sGCN_g<graph> for sGCN):
  config.json   every argument (and the sGCN settings of the first stage)
  folds.csv     one row per split: label rate, class, fold, training size and positives, chosen and last epoch, the
                validation and test metrics
  metrics.json  per label rate the mean over the classes and folds of every metric (valid_/test_<metric>@<rate>), the same
                per class (..._c<class>), and the mean over the label rates (test_<metric>), written last: a folder that
                holds it is a finished run
Experiment folder <output_dir>/<exp_name>/: summary.csv of its finished runs (utils/results.py), rebuilt after every run.
"""
import csv
import hashlib
import json
import os
import time

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.nn import functional as F

from data.dataset import load_multiplex, splits
from models import PROPOSED, SNF_VARIANTS, load_snfgcn_e2e
from models.fusion import normalized_laplacian, sgf_weights, snf, softmax, status_matrix, _normalize
from models.gcn import GCN, gcn_adjacency
from models.han import HAN, han_edges
from models.propagation import propagate
from utils.metrics import METRICS, auroc, rate_name, scores
from utils.results import save_summary, write_json
from utils.setup import stage1_args

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE1_KEYS = ("epochs", "lr", "weight_decay", "lr_decay", "patience", "select_metric", "hidden", "dropout", "original",
               "data", "folds", "valid_size")


def model_name(args):
    return f"sGCN_g{args.graph}" if args.model == "sGCN" else args.model


def run_folder(args):
    out = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(ROOT, args.output_dir)
    return os.path.join(out, args.exp_name, model_name(args), f"run_{args.seed}")


class Split:
    """one split: binary labels y, train / valid / test indices, the training labels as +1 / -1 / 0 and its seed tag"""

    def __init__(self, y, train, valid, test, tag):
        self.y, self.train, self.valid, self.test, self.tag = y, train, valid, test, tag
        self.y_ssl = np.zeros(len(y))
        self.y_ssl[train] = np.where(y[train] == 1, 1.0, -1.0)

    def init_seed(self, role):
        key = "|".join(map(str, self.tag + (role,))).encode()
        return int(hashlib.sha256(key).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------------------------------------- training
def train_model(model, inputs, split, args):
    """train model(*inputs) -> logits on the split (module docstring); returns (model, chosen epoch, last epoch)"""
    y = torch.tensor(split.y, dtype=torch.long)
    tr, va = torch.tensor(split.train), torch.tensor(split.valid)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: args.lr_decay ** e)
    best, best_state, best_epoch, bad, epoch = -np.inf, None, 0, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(*inputs)
        if args.original:
            out = torch.softmax(out, dim=1)
        loss = F.cross_entropy(out[tr], y[tr])
        if hasattr(model, "extra_loss"):             # SNFGCN-E2E: the SNF loss
            loss = loss + model.extra_loss()
        loss.backward()
        opt.step()
        if args.original:                            # val loss of the pre-step output, last weights kept
            score = -F.cross_entropy(out[va], y[va]).item()
            best_epoch = epoch
        else:
            model.eval()
            with torch.no_grad():
                out = model(*inputs)
            if args.select_metric == "auroc":
                score = auroc(split.y[split.valid], torch.softmax(out[va], dim=1)[:, 1].numpy())
            else:
                score = -F.cross_entropy(out[va], y[va]).item()
        if score > best:
            best, bad = score, 0
            if not args.original:
                best_epoch, best_state = epoch, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
        sched.step()
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, epoch


def gcn_on_graph(W, split, args, role):
    """(positive scores, embeddings H, chosen epoch, last epoch) of a GCN trained on the graph W"""
    n = W.shape[0]
    x, A_hat = None, gcn_adjacency(W)                # featureless: identity node features
    torch.manual_seed(split.init_seed(role))
    model, best_epoch, last = train_model(GCN(n, args.hidden, 2, args.dropout), (x, A_hat), split, args)
    with torch.no_grad():
        prob = torch.softmax(model(x, A_hat), dim=1)[:, 1].numpy()
        H = model.embed(x, A_hat).numpy()
    return prob, H, best_epoch, last


# ---------------------------------------------------------------------------------------------------------- first stage
def _cache_path(s1, split):
    if not s1.cache_dir:
        return None
    key = hashlib.sha256(json.dumps({k: getattr(s1, k) for k in STAGE1_KEYS}, sort_keys=True).encode()).hexdigest()[:12]
    root = s1.cache_dir if os.path.isabs(s1.cache_dir) else os.path.join(ROOT, s1.cache_dir)
    return os.path.join(root, f"sgcn_{key}", "_".join(map(str, split.tag)) + ".npz")


def stage1(W_list, split, s1):
    """sGCN of every graph: (scores [K, n], embeddings [K, n, hidden], chosen epochs [K], last epochs [K])"""
    path = _cache_path(s1, split)
    if path and os.path.exists(path):
        z = np.load(path)
        return z["prob"], z["H"], z["best_epoch"], z["last_epoch"]
    outs = [gcn_on_graph(W, split, s1, f"sGCN{k + 1}") for k, W in enumerate(W_list)]
    prob, H, best_epoch, last = (np.stack([o[i] for o in outs]) for i in range(4))
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, prob=prob, H=H, best_epoch=best_epoch, last_epoch=last)
        os.replace(tmp, path)
    return prob, H, best_epoch, last


# ---------------------------------------------------------------------------------------------------------- pipelines
def sgf_graph(W_list, split):
    alpha = softmax(sgf_weights([normalized_laplacian(W) for W in W_list], split.y_ssl))
    return sum(a * W for a, W in zip(alpha, W_list))


def predict(args, s1, W_list, split):
    """(positive scores of all nodes, chosen epoch, last epoch) of the model on the split (module docstring)"""
    m = args.model
    if m == "sGCN":
        prob, _, best_epoch, last = gcn_on_graph(W_list[args.graph - 1], split, args, f"sGCN{args.graph}")
        return prob, best_epoch, last
    if m == "iGCN":
        prob, _, best_epoch, last = gcn_on_graph(sgf_graph(W_list, split), split, args, "final")
        return prob, best_epoch, last
    if m == "eGCN":
        prob, _, best_epoch, last = stage1(W_list, split, s1)
        return prob.mean(axis=0), float(np.mean(best_epoch)), float(np.mean(last))
    if m in PROPOSED:
        _, H, _, _ = stage1(W_list, split, s1)
        P = [status_matrix(MinMaxScaler().fit_transform(h.astype(np.float64)), args.snf_mu) for h in H]
        S = [W + np.eye(len(W)) for W in W_list]
        cross, fuse = SNF_VARIANTS[m]
        alpha = sgf_weights([normalized_laplacian(s) for s in S], split.y_ssl) if cross or fuse else None
        W_snf = snf(P, S, args.snf_iter, cross_alpha=alpha if cross else None, fuse_alpha=alpha if fuse else None)
        prob, _, best_epoch, last = gcn_on_graph(W_snf, split, args, "final")
        return prob, best_epoch, last
    if m == "SNFGCN-E2E":
        assert not args.original, "--original is the original code's training; SNFGCN-E2E is new"
        torch.manual_seed(split.init_seed("final"))
        model = load_snfgcn_e2e()(W_list, args.hidden, 2, dropout=args.dropout, snf_iter=args.snf_iter,
                                  snf_mu=args.snf_mu, snf_loss=args.snf_loss)
        model, best_epoch, last = train_model(model, (), split, args)
        with torch.no_grad():
            return torch.softmax(model(), dim=1)[:, 1].numpy(), best_epoch, last
    if m == "HAN":
        n = W_list[0].shape[0]
        torch.manual_seed(split.init_seed("final"))
        model = HAN(n, args.hidden, len(W_list), 2, heads=args.heads, dropout=args.dropout)
        inputs = (None, han_edges(W_list))
        model, best_epoch, last = train_model(model, inputs, split, args)
        with torch.no_grad():
            return torch.softmax(model(*inputs), dim=1)[:, 1].numpy(), best_epoch, last
    if m == "LP":
        return propagate(sum(W_list) / len(W_list), split.y_ssl, args.lp_mu), 0, 0
    if m == "SGF":
        return propagate(sgf_graph(W_list, split), split.y_ssl, args.lp_mu), 0, 0
    if m == "SNF":
        P = [_normalize(W) for W in W_list]
        S = [W + np.eye(len(W)) for W in W_list]
        return propagate(snf(P, S, args.snf_iter), split.y_ssl, args.lp_mu), 0, 0
    raise ValueError(m)


# ---------------------------------------------------------------------------------------------------------- run
def _aggregate(rows, rates, classes):
    out = {}
    for split_name in ("valid", "test"):
        for metric in METRICS:
            col = f"{split_name}_{metric}"
            per_rate = []
            for r in rates:
                sub = [x for x in rows if x["label_rate"] == r]
                out[f"{col}@{rate_name(r)}"] = float(np.mean([x[col] for x in sub]))
                per_rate.append(out[f"{col}@{rate_name(r)}"])
                for c in classes:
                    out[f"{col}@{rate_name(r)}_c{c}"] = float(np.mean([x[col] for x in sub if x["class"] == c]))
            out[col] = float(np.mean(per_rate))
    for r in rates:
        sub = [x for x in rows if x["label_rate"] == r]
        out[f"best_epoch@{rate_name(r)}"] = float(np.mean([x["best_epoch"] for x in sub]))
    return out


def run(args, parser):
    if args.threads:
        torch.set_num_threads(args.threads)
    outdir = run_folder(args)
    if os.path.exists(os.path.join(outdir, "metrics.json")):
        raise SystemExit(f"run.py: {outdir}/metrics.json exists (a finished run). Use another --output_dir / "
                         "--exp_name / --seed. Nothing was written.")
    W_list, labels = load_multiplex(args.data)
    classes = sorted(int(c) for c in np.unique(labels))
    s1 = stage1_args(parser, args) if args.model in PROPOSED + ["eGCN"] else None
    os.makedirs(outdir, exist_ok=True)
    write_json(os.path.join(outdir, "config.json"),
               {**vars(args), "stage1_sGCN": {k: getattr(s1, k) for k in STAGE1_KEYS} if s1 else None,
                "n_node": int(len(labels)), "n_graph": len(W_list), "classes": classes})
    print(f"[{model_name(args)}] seed {args.seed}, {len(W_list)} graphs, {len(labels)} nodes, classes {classes}",
          flush=True)

    rows, start = [], time.time()
    for rate in args.label_rates:
        t0 = time.time()
        for c in classes:
            y = (labels == c).astype(np.int64)
            for fold, (tr, va, te) in enumerate(splits(y, rate, args.seed, args.folds, args.valid_size)):
                split = Split(y, tr, va, te, (args.seed, rate, c, fold))
                prob, best_epoch, last = predict(args, s1, W_list, split)
                row = {"label_rate": rate, "class": c, "fold": fold, "n_train": len(tr), "n_train_pos": int(y[tr].sum()),
                       "best_epoch": best_epoch, "last_epoch": last}
                row.update({f"valid_{k}": v for k, v in scores(y[va], prob[va]).items()})
                row.update({f"test_{k}": v for k, v in scores(y[te], prob[te]).items()})
                rows.append(row)
        sub = [x for x in rows if x["label_rate"] == rate]
        print(f"  label rate {rate_name(rate)}: valid AUROC {np.mean([x['valid_auroc'] for x in sub]):.4f}  test AUROC "
              f"{np.mean([x['test_auroc'] for x in sub]):.4f}  AUPRC {np.mean([x['test_auprc'] for x in sub]):.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    with open(os.path.join(outdir, "folds.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    metrics = {"model": model_name(args), "exp_name": args.exp_name, "seed": args.seed,
               **_aggregate(rows, args.label_rates, classes), "elapsed_s": time.time() - start,
               "run_dir": os.path.relpath(outdir, ROOT) if outdir.startswith(ROOT + os.sep) else outdir}
    write_json(os.path.join(outdir, "metrics.json"), metrics)
    print(f"result: test AUROC {metrics['test_auroc']:.4f}, AUPRC {metrics['test_auprc']:.4f} (mean over the label "
          f"rates)\n  -> {outdir}", flush=True)
    try:
        save_summary(os.path.dirname(os.path.dirname(outdir)))
    except OSError as e:                             # e.g. summary.csv open in Excel; the run itself is finished
        print(f"  summary.csv not updated ({e}); the next finished run rebuilds it", flush=True)
    return metrics
