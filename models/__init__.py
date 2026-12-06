"""Models (run.py --model). The pipelines that train and combine them are in exp/exp_classification.py.

Proposed (Convolutional Similarity Network Fusion): SNF of the node embeddings of the single-graph GCNs (sGCN), then a GCN
on the fused graph.
  SNFGCN          SNF (mean cross-diffusion, symmetrised mean fusion)
  SNFGCN_star     SNF with the SGF-weighted fusion of the diffused graphs
  SNFGCN_P        SNF with the SGF-weighted cross-diffusion
  SNFGCN_P_star   both
  SNFGCN-E2E      one model trained end to end: the graphs' GCN encoders -> GCN on the SNF graph of the raw graphs,
                  with SNF's cross-diffusion step as a loss on the encoders' similarity networks (models/snfgcn-e2e.py)
Comparison models:
  sGCN            GCN on one graph (--graph 1, 2, 3)
  iGCN            GCN on the SGF-weighted sum of the graphs
  eGCN            ensemble: mean of the sGCN scores of the graphs
  HAN             heterogeneous graph attention network (node- and semantic-level attention; models/han.py)
  LP              label propagation on the mean of the graphs (models/propagation.py)
  SGF             label propagation on the SGF-weighted sum of the graphs (the graph of iGCN)
  SNF             label propagation on the SNF-fused raw graphs (no GCN embeddings)
"""
import importlib.util
import os

PROPOSED = ["SNFGCN", "SNFGCN_star", "SNFGCN_P", "SNFGCN_P_star"]
E2E = ["SNFGCN-E2E"]
GCN_BASELINES = ["sGCN", "iGCN", "eGCN", "HAN"]
LP_BASELINES = ["LP", "SGF", "SNF"]
MODELS = PROPOSED + E2E + GCN_BASELINES + LP_BASELINES

# SNF options (models/fusion.snf) of the proposed models: (SGF-weighted cross-diffusion, SGF-weighted fusion)
SNF_VARIANTS = {"SNFGCN": (False, False), "SNFGCN_star": (False, True),
                "SNFGCN_P": (True, False), "SNFGCN_P_star": (True, True)}


def load_snfgcn_e2e():
    """the SNFGCNE2E class of models/snfgcn-e2e.py (a hyphenated file name, so not importable with import)"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snfgcn-e2e.py")
    spec = importlib.util.spec_from_file_location("models.snfgcn_e2e", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SNFGCNE2E
