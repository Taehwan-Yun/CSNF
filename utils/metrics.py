"""Metrics of the binary (one-vs-rest) tasks, from the positive-class scores of the nodes of one split.

  auroc   area under the ROC curve (the original code's metric)
  auprc   area under the precision-recall curve (average precision): weighs the rare positive class more, as the
          classes are imbalanced (10-49% positives)
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

METRICS = ("auroc", "auprc")


def auroc(y_true, score):
    """AUROC as the Mann-Whitney statistic (ties count one half; the same value as sklearn's roc_auc_score, faster)"""
    y_true = np.asarray(y_true) == 1
    n_pos, n_neg = y_true.sum(), (~y_true).sum()
    ranks = rankdata(np.asarray(score, dtype=np.float64))
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def scores(y_true, score):
    """{auroc, auprc} of the labels y_true (0 / 1) for the scores (higher = more likely positive)"""
    y_true, score = np.asarray(y_true), np.asarray(score, dtype=np.float64)
    return {"auroc": auroc(y_true, score), "auprc": float(average_precision_score(y_true, score))}


def rate_name(rate):
    """label rate as the column suffix of the files: 0.01 -> 1%"""
    return f"{rate * 100:g}%"
