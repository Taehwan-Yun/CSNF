#!/usr/bin/env bash
# README 성능 비교표를 다시 만듭니다: 모델 14개 × seed 0–9(튜닝한 설정) + 원래 코드 설정 9개 × seed 0–9
# + SNF 손실을 뺀 SNFGCN-E2E × seed 0–9 = 240런.
# 저장소 루트에서:  bash experiments.sh       (CPU 4코어에서 3시간 안팎, 그중 HAN과 SNFGCN-E2E가 3분의 2쯤)
# - 결과: $OUT/tuned/<모델>/run_<seed>/ (config/models/<모델>.yaml의 튜닝한 설정),
#   $OUT/original/<모델>/run_<seed>/ (원래 코드의 설정과 학습 방식: --config none --original),
#   $OUT/no_snf_loss/SNFGCN-E2E/run_<seed>/ (SNFGCN-E2E의 튜닝한 설정에서 SNF 손실만 뺌: --snf_loss 0)
#   각 실험 폴더의 summary.csv에 seed별 값과 평균(mean)·표준편차(std)·중앙값(median)이 모입니다.
#   표 만들기: python -B tables/make_tables.py $OUT
# - 끝난 런(metrics.json이 있는 폴더)은 건너뛰므로, 중간에 멈췄으면 같은 명령으로 이어서 돌립니다.
#   seed 일부만: SEEDS="0 1 2" bash experiments.sh, 동시 실행 수: JOBS=2 bash experiments.sh
#   탐색에 쓰지 않은 seed로 확인: OUT=results/holdout SEEDS="10 11 12 13 14 15 16 17 18 19" EXPS=tuned bash experiments.sh
# - eGCN과 제안 모델은 sGCN 결과를 $CACHE에 저장해 다시 씁니다(값은 같음). 코드를 고쳤으면 $CACHE를 지우고 돌립니다.

PYTHON=${PYTHON:-python}
OUT=${OUT:-results/main}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
JOBS=${JOBS:-4}
CACHE=${CACHE:-results/cache}
EXPS=${EXPS:-"tuned original no_snf_loss"}

TUNED=${TUNED:-"eGCN SNFGCN SNFGCN_star SNFGCN_P SNFGCN_P_star SNFGCN-E2E iGCN HAN LP SGF SNF"}
ORIGINAL="eGCN SNFGCN SNFGCN_star SNFGCN_P SNFGCN_P_star iGCN"

jobs() {
  for SEED in $SEEDS; do
    if [[ " $EXPS " == *" tuned "* ]]; then
      for M in $TUNED; do echo "--seed $SEED --model $M --exp_name tuned"; done
      for G in 1 2 3; do echo "--seed $SEED --model sGCN --graph $G --exp_name tuned"; done
    fi
    if [[ " $EXPS " == *" original "* ]]; then
      for M in $ORIGINAL; do echo "--seed $SEED --model $M --exp_name original --config none --original"; done
      for G in 1 2 3; do echo "--seed $SEED --model sGCN --graph $G --exp_name original --config none --original"; done
    fi
    if [[ " $EXPS " == *" no_snf_loss "* ]]; then
      echo "--seed $SEED --model SNFGCN-E2E --exp_name no_snf_loss --snf_loss 0"
    fi
  done
}

run_one() {  # one run.py run; a finished run (metrics.json exists) is skipped quietly
  out=$(OMP_NUM_THREADS=1 $PYTHON -B run.py "$@" --threads 1 --output_dir "$OUT" --cache_dir "$CACHE" 2>&1) \
    || echo "$out" | grep -q "metrics.json exists" || echo "failed: run.py $*"
}
export -f run_one
export PYTHON OUT CACHE
jobs | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
$PYTHON -B tables/make_tables.py "$OUT"
