"""Command-line arguments of run.py. The defaults here are the code defaults: the settings of the original code
(code/main.py, removed in the restructuring; see the git history). run.py fills the options not given on the command line
from config/config.yaml and config/models/<model>.yaml (utils/setup.py), which hold the settings tuned on the validation
set; --config none gives the code defaults below."""
import argparse

from models import MODELS


def build_parser():
    ap = argparse.ArgumentParser(description="Semi-supervised node classification on the multiplex BRCA graphs with the "
                                             "proposed SNF-GCN models or a comparison model (one run: one model, one "
                                             "seed, every label rate, class and fold).")
    ap.add_argument("--config", default="config/config.yaml",
                    help="settings file (relative to the repo root; none = the code defaults only). Options not given on "
                         "the command line come from its Experiment section, then from <its folder>/models/<model>.yaml")
    ap.add_argument("--model", default="SNFGCN", choices=MODELS, help="model (models/__init__.py)")
    ap.add_argument("--graph", type=int, default=1, help="sGCN: the graph (1, 2, 3) of the multiplex")
    # data and splits
    ap.add_argument("--data", default="data/BRCA_mod.pickle", help="the multiplex graph data (relative to the repo root)")
    ap.add_argument("--label_rates", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.2],
                    help="shares of labelled (training) nodes; each gives round(1 / rate) stratified folds")
    ap.add_argument("--folds", type=int, default=5, help="folds used per class and label rate (the first ones)")
    ap.add_argument("--valid_size", type=float, default=0.2,
                    help="share of the unlabelled nodes held out for validation; the rest is the test set")
    ap.add_argument("--seed", type=int, default=0, help="seed of the splits and the weight init")
    # training of the GCN models (sGCN, iGCN, HAN, the proposed models' final GCN)
    ap.add_argument("--epochs", type=int, default=300, help="maximum number of epochs")
    ap.add_argument("--lr", type=float, default=0.01, help="learning rate (Adam)")
    ap.add_argument("--weight_decay", type=float, default=5e-4, help="weight decay (L2 penalty of Adam)")
    ap.add_argument("--lr_decay", type=float, default=0.95, help="learning rate of epoch e (from 1): lr * lr_decay ** (e - 1)")
    ap.add_argument("--patience", type=int, default=20,
                    help="stop after this many epochs in a row without a better validation --select_metric")
    ap.add_argument("--select_metric", default="loss", choices=["loss", "auroc"],
                    help="validation metric that picks the epoch whose weights are kept (ties keep the earlier epoch): "
                         "the cross-entropy (as the original code's early stopping) or AUROC. AUROC is noisy on the few "
                         "validation positives, so its best epoch overstates the validation AUROC that ranks the settings")
    ap.add_argument("--hidden", type=int, default=8, help="hidden size of the GCN (HAN: per attention head)")
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout (GCN: on the hidden layer; HAN: also input, attention)")
    ap.add_argument("--heads", type=int, default=8, help="HAN: attention heads")
    # SNF and label propagation
    ap.add_argument("--snf_iter", type=int, default=20, help="SNF iterations (proposed models, SNF)")
    ap.add_argument("--snf_mu", type=float, default=0.5, help="SNF similarity kernel width (proposed models)")
    ap.add_argument("--lp_mu", type=float, default=1.0, help="label propagation smoothness mu (LP, SGF, SNF)")
    ap.add_argument("--snf_loss", type=float, default=1.0,
                    help="SNFGCN-E2E: weight of the SNF loss (0 = without it; models/snfgcn-e2e.py)")
    ap.add_argument("--original", action="store_true",
                    help="train the GCNs as the original code: softmax output fed to the cross-entropy (a softmax "
                         "applied twice), early stopping on the validation loss and the weights of the last epoch")
    # output and device
    ap.add_argument("--output_dir", default="results", help="experiment root (relative to the repo root or absolute)")
    ap.add_argument("--exp_name", default="basic",
                    help="experiment folder under --output_dir; its runs (one per model and seed) are summarised in "
                         "summary.csv")
    ap.add_argument("--cache_dir", default=None,
                    help="folder to keep the sGCN outputs that eGCN and the proposed models reuse (their sGCN settings "
                         "and seeds name the files); none = train them in every run")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    return ap
