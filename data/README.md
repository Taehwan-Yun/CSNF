## 데이터

`BRCA_mod.pickle`: 유방암(BRCA) 환자 511명을 노드로 하는 다중 그래프(multiplex graph) 3개와 환자별 아형 라벨입니다. 아래 그림이 데이터 설명입니다.

![Image](https://github.com/user-attachments/assets/e4abc0cc-b628-4259-be81-2c3b549fbd15)

- `W_total`: 511 × 511 가중 인접 행렬 3개(scipy sparse, 데이터 출처별 그래프, 노드당 이웃 5개 이상의 대칭 kNN 그래프)
- `label`: 클래스 0–3(환자 수 248, 98, 112, 53), `Index`: 환자 ID, `Test`: 코드에서 쓰지 않는 ID 목록
- 읽기와 분할: `dataset.py`. 클래스마다 one-vs-rest 이진 분류이고, 노드 특징 없이(단위 행렬) 그래프만 씁니다.
