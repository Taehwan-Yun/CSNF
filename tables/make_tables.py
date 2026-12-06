"""Markdown tables of the README from the summary.csv files of experiments.sh.

  python -B tables/make_tables.py [results/main]

Reads <dir>/tuned/summary.csv (and <dir>/original/summary.csv, <dir>/no_snf_loss/summary.csv when present) and prints,
for the test set, the seed mean ± standard deviation of AUROC and AUPRC per label rate and their mean over the label rates
(each seed's value is the mean over the 4 classes x 5 folds), the best of each column in bold, then the original-settings
comparison and SNFGCN-E2E with and without its SNF loss.
"""
import csv
import os
import sys

ROWS = [("LP", "LP"), ("SGF", "SGF"), ("SNF", "SNF"),
        ("sGCN_g1", "sGCN (그래프 1)"), ("sGCN_g2", "sGCN (그래프 2)"), ("sGCN_g3", "sGCN (그래프 3)"),
        ("iGCN", "iGCN"), ("eGCN", "eGCN"), ("HAN", "HAN"),
        ("SNFGCN", "**SNFGCN**"), ("SNFGCN_star", "**SNFGCN\\***"), ("SNFGCN_P", "**SNFGCN-P**"),
        ("SNFGCN_P_star", "**SNFGCN-P\\***"), ("SNFGCN-E2E", "**SNFGCN-E2E**")]
RATES = ["1%", "5%", "10%", "20%"]


def load(path):
    """{model: {'mean': row, 'std': row, 'n': seeds, 'runs': [seed rows]}} of a summary.csv"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = out.setdefault(r["model"], {"n": 0, "runs": []})
            if r["seed"] in ("mean", "std", "median"):
                d[r["seed"]] = r
            else:
                d["n"] += 1
                d["runs"].append(r)
    return out


def split_table(s, metric="auroc", searched=range(5)):
    """test metric (mean over the label rates) of the seeds used in the search (0-4) and of the others"""
    lines = ["| 모델 | seed 0–4 (탐색에 쓴 seed) | seed 5–9 (탐색에 안 쓴 seed) |", "|---|---|---|"]
    for m, name in ROWS:
        if m not in s:
            continue
        a = [float(r[f"test_{metric}"]) for r in s[m]["runs"] if int(r["seed"]) in searched]
        b = [float(r[f"test_{metric}"]) for r in s[m]["runs"] if int(r["seed"]) not in searched]
        if a and b:
            lines.append(f"| {name} | {sum(a) / len(a):.3f} | {sum(b) / len(b):.3f} |")
    return "\n".join(lines)


def table(s, metric, rows=ROWS):
    cols = [f"test_{metric}@{r}" for r in RATES] + [f"test_{metric}"]
    present = [(m, name) for m, name in rows if m in s and "mean" in s[m]]
    best = {c: max(float(s[m]["mean"][c]) for m, _ in present) for c in cols}
    lines = ["| 모델 | " + " | ".join(f"{r} 라벨" for r in RATES) + " | 평균 |", "|---" * (len(cols) + 1) + "|"]
    for m, name in present:
        cells = []
        for c in cols:
            mean, std = float(s[m]["mean"][c]), float(s[m]["std"][c])
            cell = f"{mean:.3f} ± {std:.3f}"
            cells.append(f"**{cell}**" if round(mean, 3) == round(best[c], 3) else cell)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/main"
    tuned = load(os.path.join(root, "tuned", "summary.csv"))
    seeds = sorted({v["n"] for v in tuned.values()})
    print(f"## AUROC (test, seeds per model: {seeds})\n\n{table(tuned, 'auroc')}\n")
    print(f"## AUPRC (test)\n\n{table(tuned, 'auprc')}\n")
    print(f"## AUROC (test, mean over the label rates) of the seeds used in the search and the others\n\n"
          f"{split_table(tuned)}\n")
    orig_path = os.path.join(root, "original", "summary.csv")
    if os.path.exists(orig_path):
        orig = load(orig_path)
        lines = ["| 모델 | 원래 코드 설정 | 튜닝한 설정 |", "|---|---|---|"]
        for m, name in ROWS:
            if m in orig and "mean" in orig[m] and m in tuned and "mean" in tuned[m]:
                o, t = orig[m], tuned[m]
                lines.append(f"| {name} | {float(o['mean']['test_auroc']):.3f} ± {float(o['std']['test_auroc']):.3f} | "
                             f"{float(t['mean']['test_auroc']):.3f} ± {float(t['std']['test_auroc']):.3f} |")
        print("## AUROC mean over the label rates: original settings vs tuned\n\n" + "\n".join(lines) + "\n")
    abl_path = os.path.join(root, "no_snf_loss", "summary.csv")
    if os.path.exists(abl_path) and "SNFGCN-E2E" in tuned:
        both = {"SNFGCN-E2E": tuned["SNFGCN-E2E"], "no": load(abl_path)["SNFGCN-E2E"]}
        rows = [("SNFGCN-E2E", "SNF 손실 있음"), ("no", "SNF 손실 없음 (`--snf_loss 0`)")]
        for metric in ("auroc", "auprc"):
            print(f"## SNFGCN-E2E with and without the SNF loss ({metric.upper()}, test)\n\n{table(both, metric, rows)}\n")


if __name__ == "__main__":
    main()
