"""Hyperparameter search of the models on the validation set (the settings in config/models/<model>.yaml).

  python -B hp_sweep.py                          # every model, in the order below (sGCN first: the others reuse it)
  python -B hp_sweep.py --models iGCN HAN        # some models
  JOBS: --jobs 4 (parallel runs, one CPU thread each), seeds: --seeds 0 1 2 3 4 (default; HAN, SNFGCN-E2E 0 1 2)
  The whole search took about 8 hours on 4 CPU cores (HAN and SNFGCN-E2E about half of it).

Rule: every candidate is run with seeds --seeds (default 0-4; each run covers the 4 label rates x 4 classes x 5 folds)
and ranked by its mean validation AUROC (over the label rates and seeds; sGCN also over its 3 graphs). The test set is
not used to choose. Candidates of the GCN models (sGCN, iGCN, HAN, the proposed models), starting from the original
code's settings (BASE):
  stage 1  one setting changed at a time (STAGE1; the proposed models also the SNF iterations and kernel width)
  stage 2  the best value of every setting that beat BASE in stage 1, together; then learning rate x weight decay around
           it (3 x 3)
Label propagation models (LP, SGF, SNF): a grid over mu (SNF also the SNF iterations).
HAN and SNFGCN-E2E, much slower, have fewer stage-1 candidates (HAN_STAGE1, E2E_STAGE1), stage 2 is only the
combination of the best values, and they were searched with seeds 0-2. The proposed variants SNFGCN_star, SNFGCN_P and
SNFGCN_P_star use the settings found for SNFGCN (they differ only in the fusion), so the search covers SNFGCN.
The proposed models and eGCN reuse the sGCN of config/models/sGCN.yaml, so sGCN is searched (and its yaml written) first.

Output: runs in <out>/<model>/<candidate>/ (finished runs are skipped, so an interrupted search resumes),
tables/hp_sweep_<model>.csv (every candidate, best first) and the best candidate printed at the end.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from models import PROPOSED  # noqa: E402

BASE = {"lr": 0.01, "weight_decay": 5e-4, "hidden": 8, "dropout": 0.0, "lr_decay": 0.95, "patience": 20,
        "epochs": 300}
STAGE1 = {"lr": [0.001, 0.003, 0.03, 0.1], "weight_decay": [0, 5e-5, 5e-3, 5e-2], "hidden": [16, 32, 64],
          "dropout": [0.5], "lr_decay": [0.99, 1.0], "patience": [50]}
SNF_BASE, SNF_STAGE1 = {"snf_iter": 20, "snf_mu": 0.5}, {"snf_iter": [5, 10, 40], "snf_mu": [0.3, 0.8]}
# HAN is about 20 times slower than a GCN (3 attention layers, 8 heads): no hidden size above 16 per head (128 in all) and
# no longer patience, and it was searched with seeds 0-2 (python -B hp_sweep.py --models HAN --seeds 0 1 2)
HAN_STAGE1 = {"lr": [0.001, 0.003, 0.03, 0.1], "weight_decay": [0, 5e-5, 5e-3, 5e-2], "hidden": [16],
              "dropout": [0.5], "lr_decay": [0.99, 1.0]}
# SNFGCN-E2E is also slow (the SNF loss in every training step): it starts from SNFGCN's settings with the SNF loss
# weight at 1 and varies the SNF loss weight (0 = without it), learning rate and weight decay; seeds 0-2, stage 2 only
# the combination of the best values
E2E_BASE = {"lr": 0.01, "weight_decay": 5e-4, "hidden": 64, "dropout": 0.0, "lr_decay": 0.95, "patience": 20,
            "epochs": 300, "snf_iter": 20, "snf_mu": 0.5, "snf_loss": 1.0}
E2E_STAGE1 = {"snf_loss": [0.0, 0.3, 3.0, 10.0], "lr": [0.003, 0.03], "weight_decay": [5e-5, 5e-3]}
SLOW = ("HAN", "SNFGCN-E2E")
HAN_BASE = {"heads": 8}
LP_MU = [0.1, 0.3, 1, 3, 10, 30, 100]
SHORT = {"lr": "lr", "weight_decay": "wd", "hidden": "h", "dropout": "do", "lr_decay": "dec", "patience": "pat",
         "epochs": "ep", "snf_iter": "it", "snf_mu": "mu", "lp_mu": "lpmu", "heads": "hd", "snf_loss": "sl"}
ORDER = ["sGCN", "iGCN", "SNFGCN", "LP", "SGF", "SNF", "HAN", "SNFGCN-E2E"]


def base_of(model):
    if model == "SNFGCN-E2E":
        return dict(E2E_BASE)
    if model in ("LP", "SGF"):
        return {"lp_mu": 1.0}
    if model == "SNF":
        return {"lp_mu": 1.0, "snf_iter": 20}
    b = dict(BASE)
    b.update(SNF_BASE if model in PROPOSED else {})
    b.update(HAN_BASE if model == "HAN" else {})
    return b


def name_of(cfg, base):
    diff = [f"{SHORT[k]}{cfg[k]:g}" for k in cfg if cfg[k] != base[k]]
    return "_".join(diff) or "base"


def flags_of(cfg):
    return [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}" if isinstance(v, float) else str(v))]


def runs_of(model, seeds):
    graphs = [1, 2, 3] if model == "sGCN" else [None]
    return [(s, g) for s in seeds for g in graphs]


def run_one(model, cfg, name, seed, graph, a):
    folder = f"sGCN_g{graph}" if graph else model
    done = os.path.join(a.out, model, name, folder, f"run_{seed}", "metrics.json")
    if os.path.exists(done):
        return
    cmd = [sys.executable, "-B", "run.py", "--model", model, "--seed", str(seed), "--threads", "1",
           "--output_dir", os.path.join(a.out, model), "--exp_name", name, "--cache_dir", a.cache] + flags_of(cfg)
    cmd += ["--graph", str(graph)] if graph else []
    log = os.path.join(a.out, model, name, f"{folder}_run_{seed}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"})
    if r.returncode != 0:
        print(f"  failed: {' '.join(cmd)} (see {log})", flush=True)


def evaluate(model, cfgs, a):
    """run every candidate {name: cfg} with every seed, return {name: (mean valid AUROC, row)}"""
    jobs = [(model, cfg, name, s, g) for name, cfg in cfgs.items() for s, g in runs_of(model, a.seeds)]
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda j: run_one(*j, a), jobs))
    out = {}
    for name, cfg in cfgs.items():
        ms = []
        for p in glob.glob(os.path.join(a.out, model, name, "*", "run_*", "metrics.json")):
            with open(p) as f:
                m = json.load(f)
            if m["seed"] in a.seeds:
                ms.append(m)
        if len(ms) < len(runs_of(model, a.seeds)):
            continue
        row = {"candidate": name, **cfg, "n_runs": len(ms)}
        for k in ("valid_auroc", "valid_auprc", "test_auroc", "test_auprc"):
            row[k] = sum(m[k] for m in ms) / len(ms)
        for r in ("1%", "5%", "10%", "20%"):
            row[f"valid_auroc@{r}"] = sum(m[f"valid_auroc@{r}"] for m in ms) / len(ms)
        out[name] = (row["valid_auroc"], row)
    return out


def search(model, a):
    base = base_of(model)
    cfgs = {}
    if model in ("LP", "SGF", "SNF"):
        for mu in LP_MU:
            for it in ([5, 10, 20, 40] if model == "SNF" else [None]):
                c = dict(base, lp_mu=float(mu), **({"snf_iter": it} if it else {}))
                cfgs[name_of(c, base)] = c
        res = evaluate(model, cfgs, a)
        stage = {n: "grid" for n in cfgs}
    else:
        if model in PROPOSED:                                # fill the sGCN cache once (eGCN trains the same sGCNs)
            evaluate("eGCN", {"prewarm": {}}, a)
        stage1 = ({"HAN": HAN_STAGE1, "SNFGCN-E2E": E2E_STAGE1}.get(model)
                  or dict(STAGE1, **(SNF_STAGE1 if model in PROPOSED else {})))
        cfgs["base"] = dict(base)
        for k, vals in stage1.items():
            for v in vals:
                c = dict(base, **{k: v})
                cfgs[name_of(c, base)] = c
        stage = {n: "1" for n in cfgs}
        res = evaluate(model, cfgs, a)
        print(f"[{model}] stage 1: " + ", ".join(f"{n} {res[n][0]:.4f}" for n in sorted(res, key=lambda n: -res[n][0])[:5]),
              flush=True)
        best = dict(base)
        for k, vals in stage1.items():                       # best value of every setting that beat BASE
            cand = [(res[name_of(dict(base, **{k: v}), base)][0], v) for v in vals]
            top = max(cand)
            if top[0] > res["base"][0]:
                best[k] = top[1]
        cfgs2 = {name_of(best, base): best}
        for lr in ((best["lr"] / 3, best["lr"], best["lr"] * 3) if model not in SLOW else ()):
            for wd in ((best["weight_decay"] / 10, best["weight_decay"], best["weight_decay"] * 10)
                       if best["weight_decay"] > 0 else (0, 5e-5, 5e-4)):
                c = dict(best, lr=float(f"{lr:.3g}"), weight_decay=float(f"{wd:.3g}"))
                cfgs2[name_of(c, base)] = c
        for n in cfgs2:
            stage.setdefault(n, "2")
        cfgs.update(cfgs2)
        res.update(evaluate(model, cfgs2, a))
    rows = [dict(res[n][1], stage=stage[n]) for n in sorted(res, key=lambda n: -res[n][0])]
    path = os.path.join(ROOT, "tables", f"hp_sweep_{model}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        cols = ["candidate", "stage"] + [c for c in rows[0] if c not in ("candidate", "stage")]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    top = rows[0]
    print(f"[{model}] best: {top['candidate']} (valid AUROC {top['valid_auroc']:.4f}, base "
          f"{res[name_of(base, base)][0]:.4f}) -> {path}\n  settings: "
          + " ".join(f"{k}={top[k]}" for k in base), flush=True)
    return top


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=ORDER, choices=ORDER + PROPOSED[1:])
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: 0-4 (HAN, SNFGCN-E2E: 0-2)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results/hp_sweep")
    ap.add_argument("--cache", default="results/cache")
    a = ap.parse_args()
    seeds = a.seeds
    for model in a.models:
        a.seeds = seeds or ([0, 1, 2] if model in SLOW else [0, 1, 2, 3, 4])
        search(model, a)


if __name__ == "__main__":
    main()
