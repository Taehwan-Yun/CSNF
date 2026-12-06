"""The multiplex graph data and the label splits of the experiments.

BRCA_mod.pickle (a dict): W_total, an object array of the multiplex graphs (scipy sparse 511 x 511 weighted adjacency
matrices, one per data source, sharing the same patients as nodes); label, the class (0-3) of each patient; Index, the
patient ids; Test, a subset of the ids that the code does not use.

Task (as in the original code): for each class c, a binary one-vs-rest node classification (class c = 1, the rest = 0),
transductive and semi-supervised on featureless graphs (the node features are the identity matrix).

Splits of one class at one label rate r, for seed s (splits()):
  - StratifiedKFold(n_splits = round(1 / r), shuffle, random_state = s) over the nodes. Each fold, a share r of the nodes,
    is the labelled training set; the first --folds folds (default 5) are used.
  - The other nodes are split, stratified (random_state = s), into a validation set (--valid_size, default 20%) and the test
    set (the rest, 80%). The validation set picks the epoch and the settings; the test set is scored once.
At r = 0.01 a fold has 5 nodes, so the rarer classes often have no positive training node (the original protocol too).
"""
import os
import pickle
import warnings

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_multiplex(path):
    """(W_list: dense float64 adjacency matrices, labels: int array) of the pickle at path (relative to the repo root)"""
    path = path if os.path.isabs(path) else os.path.join(ROOT, path)
    with open(path, "rb") as f:
        data = pickle.load(f)
    W_list = [np.asarray(W.toarray(), dtype=np.float64) for W in data["W_total"]]
    return W_list, np.asarray(data["label"], dtype=np.int64)


def splits(y, label_rate, seed, folds=5, valid_size=0.2):
    """[(train, valid, test) index arrays] of a binary label vector y (module docstring)"""
    n_splits = int(round(1 / label_rate))
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    with warnings.catch_warnings():                  # at small label rates the rarer class has fewer members than folds
        warnings.simplefilter("ignore", UserWarning)
        for fold, (rest, train) in enumerate(kfold.split(np.zeros(len(y)), y)):
            if fold >= folds:
                break
            valid, test = train_test_split(rest, test_size=1 - valid_size, stratify=y[rest], random_state=seed)
            out.append((train, np.sort(valid), np.sort(test)))
    return out
