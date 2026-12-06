"""CSNF entry point: one run = one model and one seed over every label rate (1, 5, 10, 20%), class and fold.

  python -B run.py                              # the proposed SNFGCN with the tuned settings (config/)
  python -B run.py --model iGCN --seed 3        # a comparison model, another seed (splits and weight init)
  python -B run.py --model sGCN --graph 2       # GCN on the second graph only
  python -B run.py --config none --original --exp_name original   # the original code's settings and training
  python -B run.py --label_rates 0.1 --folds 1 --output_dir /tmp/csnf_smoke   # quick check

All arguments: python -B run.py --help (utils/args.py). Options not given on the command line come from
config/models/<model>.yaml, then config/config.yaml (utils/setup.py). The run writes to
<output_dir>/<exp_name>/<model>/run_<seed>/ and rebuilds <output_dir>/<exp_name>/summary.csv (exp/exp_classification.py).
experiments.sh runs the runs of the README tables, hp_sweep.sh the search behind the settings.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.args import build_parser                      # noqa: E402
from utils.setup import prepare_args                     # noqa: E402
from exp.exp_classification import run                   # noqa: E402


def main():
    warnings.filterwarnings("ignore", message=".*least populated class.*")
    parser = build_parser()
    run(prepare_args(parser), parser)


if __name__ == "__main__":
    main()
