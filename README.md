# Convolutional Similarity Network Fusion on Multiplex Graphs
## Paper
This is the code for the [2024 INFORMS Annual Meeting](https://meetings.informs.org/wordpress/seattle2024/) Paper:  
Convolutional Similarity Network Fusion on Multiplex Graphs  
  
The figure below is a conceptual diagram of the proposed model.  

![Image](https://github.com/user-attachments/assets/a275edb5-5718-4524-b338-7852c041cf52)

## Abstract
Multiplex graphs denote a collection of graphs that share the same set of nodes but possess different sets of edges, depending on the data source. As data availability grows, utilizing data with diverse source information, such as multiplex graphs, becomes increasingly important. In particular, if each graph that makes up multiplex graphs has complementary information, it can contribute to better performance of machine learning models. Despite this advantage of complementary information, recent research on graph-based deep learning models has mainly focused on dealing with single graph rather than multiplex graphs. Therefore, we propose deep learning framework specialized for multiplex graphs using the Similarity Network Fusion (SNF) algorithm, which is one of the integration methods for structured data. In our proposed method, SNF is extended to the problem of multiplex graphs by exploiting the embedding process with graph convolution. As a results of experiments on toy and real-world datasets, the proposed method showed significantly better performance than comparison methods, and especially maintained high performance even in situations where there is little labeled data.

## 성능 비교

BRCA 환자 511명을 노드로 하는 다중 그래프 3개([data/README.md](data/README.md))에서, 클래스(4개)마다 그 클래스인지 아닌지를 맞히는 이진 노드 분류입니다. 라벨 비율은 학습에 쓰는 라벨 노드의 비율이고, 나머지 노드의 20%를 검증, 80%를 시험에 씁니다. 값은 시험 셋의 seed 0–9 평균 ± 표준편차이고, 한 seed의 값은 클래스 4개 × fold 5개의 평균입니다(`bash experiments.sh`). 굵은 글씨가 가장 높은 값입니다.

### AUROC

AUROC_TABLE

### AUPRC

AUPRC_TABLE

- 제안 모델: **SNFGCN**(sGCN의 노드 임베딩으로 만든 유사도 행렬을 SNF로 융합한 그래프에서 GCN), **SNFGCN\***(융합 마지막 단계에 SGF 가중치), **SNFGCN-P**(교차 확산에 SGF 가중치), **SNFGCN-P\***(둘 다).
- 비교 모델: LP·SGF·SNF는 각각 평균 그래프, SGF 가중합 그래프, 원래 그래프를 SNF로 융합한 그래프에서 라벨 전파입니다. sGCN은 그래프 하나의 GCN, iGCN은 SGF 가중합 그래프의 GCN, eGCN은 sGCN 3개의 평균, HAN은 다중 그래프용 attention 모델입니다.
- 모든 모델이 같은 분할을 씁니다. epoch는 검증 손실로, 하이퍼파라미터는 seed 0–4의 검증 AUROC로 골랐고(`hp_sweep.py`, `tables/hp_sweep_<모델>.csv`) 시험 셋은 고르는 데 쓰지 않았습니다. HOLDOUT_NOTE

### 원래 코드 설정과 비교

ORIGINAL_TABLE

- 원래 코드(`code/main.py`, 지금은 git 기록에만 있음)에서 고친 점: 손실에 softmax가 두 번 들어가던 것, early stopping 뒤 마지막 epoch 가중치를 쓰던 것(지금은 검증 손실이 가장 낮은 epoch), seed가 없어 다시 낼 수 없던 것, NumPy 2에서 나던 에러(`np.Inf`). 같은 초기 가중치로 학습하면 원래 코드와 AUC가 소수 넷째 자리까지 같습니다.

## 실행 방법

```bash
pip install -r requirements.txt               # Python 3.10 이상, CPU로 충분
python -B run.py                              # 제안 모델 SNFGCN, seed 0 → results/basic/SNFGCN/run_0/
python -B run.py --model iGCN --seed 3        # 다른 모델·seed (모델 목록: python -B run.py --help)
python -B run.py --model sGCN --graph 2       # 두 번째 그래프 하나만 쓰는 GCN
bash experiments.sh                           # README 표 전체 다시 만들기 → results/main/
python -B hp_sweep.py                         # 하이퍼파라미터 탐색 다시 하기 → tables/hp_sweep_<모델>.csv
```

- 한 번 실행하면 한 모델·한 seed로 라벨 비율 4개 × 클래스 4개 × fold 5개를 모두 돌립니다. 결과 폴더에 `folds.csv`(분할별 값), `metrics.json`(평균), 실험 폴더에 `summary.csv`(seed 평균·표준편차)가 생깁니다.
- 설정 우선순위: 명령줄 인자 > `config/models/<모델>.yaml`(튜닝한 값) > `config/config.yaml` > `utils/args.py`(원래 코드의 값). `--config none --original`이면 원래 코드와 같은 설정·학습 방식입니다.

## 디렉토리 구조

```
CSNF/
├── run.py              실행 진입점(한 모델, 한 seed)
├── experiments.sh      README 표를 다시 만드는 스크립트
├── hp_sweep.py         하이퍼파라미터 탐색
├── config/             config.yaml(공통 설정), models/<모델>.yaml(튜닝한 모델별 설정)
├── data/               BRCA_mod.pickle(데이터), dataset.py(읽기·분할), README.md(데이터 설명)
├── models/             gcn.py(GCN), han.py(HAN), fusion.py(SGF·SNF), propagation.py(라벨 전파)
├── exp/                exp_classification.py(모델별 학습·평가 흐름)
├── utils/              인자(args.py), 설정 읽기(setup.py), 지표(metrics.py), 결과 요약(results.py)
├── tables/             make_tables.py(README 표 만들기), hp_sweep_<모델>.csv(탐색 결과)
└── results/            실행 결과(git에 올리지 않음)
```

## 참고문헌

- Wang, Bo, et al. "Similarity network fusion for aggregating data types on a genomic scale." Nature Methods 11.3 (2014). (SNF)
- Kipf, Thomas N., and Max Welling. "Semi-supervised classification with graph convolutional networks." ICLR 2017. (GCN)
- Wang, Xiao, et al. "Heterogeneous graph attention network." WWW 2019. (HAN)
- Zhou, Dengyong, et al. "Learning with local and global consistency." NeurIPS 2004. (LP)
