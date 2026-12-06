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

| 모델 | 1% 라벨 | 5% 라벨 | 10% 라벨 | 20% 라벨 | 평균 |
|---|---|---|---|---|---|
| LP | 0.819 ± 0.009 | 0.874 ± 0.008 | 0.894 ± 0.005 | 0.914 ± 0.003 | 0.875 ± 0.004 |
| SGF | 0.811 ± 0.009 | 0.866 ± 0.008 | 0.888 ± 0.005 | 0.914 ± 0.003 | 0.869 ± 0.004 |
| SNF | 0.853 ± 0.017 | 0.923 ± 0.005 | 0.936 ± 0.005 | 0.947 ± 0.003 | 0.915 ± 0.004 |
| sGCN (그래프 1) | 0.767 ± 0.010 | 0.877 ± 0.007 | 0.908 ± 0.005 | 0.933 ± 0.004 | 0.871 ± 0.004 |
| sGCN (그래프 2) | 0.582 ± 0.023 | 0.619 ± 0.016 | 0.633 ± 0.013 | 0.661 ± 0.006 | 0.624 ± 0.011 |
| sGCN (그래프 3) | 0.732 ± 0.017 | 0.840 ± 0.010 | 0.873 ± 0.006 | 0.897 ± 0.004 | 0.835 ± 0.006 |
| iGCN | 0.795 ± 0.012 | 0.896 ± 0.004 | 0.924 ± 0.004 | 0.948 ± 0.002 | 0.891 ± 0.003 |
| eGCN | 0.805 ± 0.015 | 0.902 ± 0.004 | 0.926 ± 0.005 | 0.946 ± 0.002 | 0.895 ± 0.003 |
| HAN | 0.777 ± 0.021 | 0.906 ± 0.002 | 0.937 ± 0.003 | 0.954 ± 0.003 | 0.893 ± 0.006 |
| **SNFGCN** | **0.857 ± 0.020** | **0.935 ± 0.002** | **0.951 ± 0.002** | **0.962 ± 0.001** | **0.926 ± 0.005** |
| **SNFGCN\*** | 0.838 ± 0.020 | 0.926 ± 0.004 | 0.946 ± 0.003 | 0.960 ± 0.001 | 0.918 ± 0.005 |
| **SNFGCN-P** | 0.855 ± 0.020 | 0.934 ± 0.002 | 0.950 ± 0.002 | **0.962 ± 0.001** | 0.925 ± 0.005 |
| **SNFGCN-P\*** | 0.836 ± 0.020 | 0.925 ± 0.004 | 0.945 ± 0.003 | 0.960 ± 0.001 | 0.917 ± 0.005 |

### AUPRC

| 모델 | 1% 라벨 | 5% 라벨 | 10% 라벨 | 20% 라벨 | 평균 |
|---|---|---|---|---|---|
| LP | 0.637 ± 0.014 | 0.726 ± 0.016 | 0.764 ± 0.009 | 0.808 ± 0.008 | 0.734 ± 0.007 |
| SGF | 0.620 ± 0.015 | 0.710 ± 0.017 | 0.751 ± 0.008 | 0.807 ± 0.008 | 0.722 ± 0.007 |
| SNF | 0.684 ± 0.024 | 0.806 ± 0.007 | 0.839 ± 0.012 | 0.867 ± 0.007 | 0.799 ± 0.008 |
| sGCN (그래프 1) | 0.586 ± 0.023 | 0.724 ± 0.014 | 0.775 ± 0.012 | 0.823 ± 0.008 | 0.727 ± 0.009 |
| sGCN (그래프 2) | 0.323 ± 0.017 | 0.348 ± 0.015 | 0.361 ± 0.011 | 0.391 ± 0.007 | 0.356 ± 0.009 |
| sGCN (그래프 3) | 0.541 ± 0.025 | 0.671 ± 0.020 | 0.726 ± 0.016 | 0.770 ± 0.007 | 0.677 ± 0.009 |
| iGCN | 0.611 ± 0.019 | 0.771 ± 0.009 | 0.828 ± 0.008 | 0.873 ± 0.006 | 0.771 ± 0.006 |
| eGCN | 0.635 ± 0.028 | 0.759 ± 0.012 | 0.808 ± 0.010 | 0.857 ± 0.007 | 0.765 ± 0.009 |
| HAN | 0.575 ± 0.030 | 0.775 ± 0.011 | 0.839 ± 0.009 | 0.880 ± 0.003 | 0.767 ± 0.009 |
| **SNFGCN** | **0.701 ± 0.030** | **0.827 ± 0.007** | **0.867 ± 0.009** | **0.894 ± 0.005** | **0.823 ± 0.009** |
| **SNFGCN\*** | 0.675 ± 0.027 | 0.813 ± 0.006 | 0.858 ± 0.007 | 0.892 ± 0.004 | 0.810 ± 0.007 |
| **SNFGCN-P** | 0.698 ± 0.030 | 0.826 ± 0.008 | **0.867 ± 0.009** | **0.894 ± 0.005** | 0.821 ± 0.009 |
| **SNFGCN-P\*** | 0.672 ± 0.027 | 0.812 ± 0.006 | 0.857 ± 0.007 | 0.892 ± 0.004 | 0.808 ± 0.007 |

- 제안 모델: **SNFGCN**(sGCN의 노드 임베딩으로 만든 유사도 행렬을 SNF로 융합한 그래프에서 GCN), **SNFGCN\***(융합 마지막 단계에 SGF 가중치), **SNFGCN-P**(교차 확산에 SGF 가중치), **SNFGCN-P\***(둘 다).
- 비교 모델: LP·SGF·SNF는 각각 평균 그래프, SGF 가중합 그래프, 원래 그래프를 SNF로 융합한 그래프에서 라벨 전파입니다. sGCN은 그래프 하나의 GCN, iGCN은 SGF 가중합 그래프의 GCN, eGCN은 sGCN 3개의 평균, HAN은 다중 그래프용 attention 모델입니다.
- 모든 모델이 같은 분할을 씁니다. epoch는 검증 손실로, 하이퍼파라미터는 seed 0–4의 검증 AUROC로 골랐고(HAN은 느려서 seed 0–2와 더 적은 후보, 제안 모델 변형 3개는 SNFGCN의 설정을 그대로 씀, `hp_sweep.py`, `tables/hp_sweep_<모델>.csv`) 시험 셋은 고르는 데 쓰지 않았습니다. 탐색에 쓰지 않은 seed 5–9만 봐도 평균 AUROC가 seed 0–4와 거의 같습니다(그래프 2의 sGCN 0.010, 나머지 0.004 이하 차이).
- SNFGCN이 모든 라벨 비율에서 AUROC·AUPRC 모두 가장 높습니다. 가장 가까운 비교 모델은 원래 그래프를 SNF로 융합해 라벨 전파한 SNF입니다(평균 AUROC 0.915 대 0.926).

### 원래 코드 설정과 비교

| 모델 | 원래 코드 설정 | 튜닝한 설정 |
|---|---|---|
| sGCN (그래프 1) | 0.870 ± 0.005 | 0.871 ± 0.004 |
| sGCN (그래프 2) | 0.610 ± 0.008 | 0.624 ± 0.011 |
| sGCN (그래프 3) | 0.834 ± 0.005 | 0.835 ± 0.006 |
| iGCN | 0.888 ± 0.003 | 0.891 ± 0.003 |
| eGCN | 0.892 ± 0.005 | 0.895 ± 0.003 |
| **SNFGCN** | 0.924 ± 0.005 | 0.926 ± 0.005 |
| **SNFGCN\*** | 0.913 ± 0.005 | 0.918 ± 0.005 |
| **SNFGCN-P** | 0.923 ± 0.005 | 0.925 ± 0.005 |
| **SNFGCN-P\*** | 0.912 ± 0.005 | 0.917 ± 0.005 |

값은 시험 AUROC의 라벨 비율 평균(seed 0–9 평균 ± 표준편차)입니다. 원래 코드 설정은 `--config none --original`(원래 코드의 하이퍼파라미터와 학습 방식)입니다.

- 원래 코드([6456390의 code/main.py](https://github.com/Taehwan-Yun/CSNF/blob/6456390/code/main.py), 지금은 git 기록에만 있음)에서 고친 점: 손실에 softmax가 두 번 들어가던 것, early stopping 뒤 마지막 epoch 가중치를 쓰던 것(지금은 검증 손실이 가장 낮은 epoch), seed가 없어 다시 낼 수 없던 것, NumPy 2에서 나던 에러(`np.Inf`). `--original`로 같은 초기 가중치에서 학습하면 원래 코드와 AUC가 소수 넷째 자리까지 같습니다.
- 튜닝으로 오른 폭은 0.001–0.014로 작습니다. seed 사이 표준편차도 0.003–0.011로 원래부터 작았습니다.

## 실행 방법

```bash
pip install -r requirements.txt               # Python 3.10 이상, CPU로 충분
python -B run.py                              # 제안 모델 SNFGCN, seed 0 → results/basic/SNFGCN/run_0/
python -B run.py --model iGCN --seed 3        # 다른 모델·seed (모델 목록: python -B run.py --help)
python -B run.py --model sGCN --graph 2       # 두 번째 그래프 하나만 쓰는 GCN
bash experiments.sh                           # README 표 전체 다시 만들기(CPU 4코어에서 2시간 안팎) → results/main/
python -B hp_sweep.py                         # 하이퍼파라미터 탐색 다시 하기(6시간 안팎) → tables/hp_sweep_<모델>.csv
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
