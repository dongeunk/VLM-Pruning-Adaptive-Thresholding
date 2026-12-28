# AgilePruner 복잡도 지표 교체 — 연구 요약

## 연구 목적과 가설

이미지의 Effective Rank를 계산하는 비용을 줄이기 위해, 픽셀 기반 Laplacian Variance가 AgilePruner의 복잡도 입력을 대체할 수 있는지 평가했다. 원논문 Appendix B.2에서 이미 비교한 Attention Entropy를 TinyLLaVA에 이식하고, Fixed Complexity와 픽셀 기반 Laplacian Variance를 비교군으로 확장했다. [원논문](https://openreview.net/forum?id=2NLkhPex1M) 핵심 가설은 계산 절감이 종단 간 효율에 반영되며 정확도가 유지되는지와, 지표가 바뀌면 적응형 임계값이 실제로 어떤 토큰을 보존하는지였다.

## 핵심 성능표

| 방법 | K64 (%) | K128 (%) | Joint (%) |
| --- | ---: | ---: | ---: |
| ERank-Old | 93.74 | 96.36 | 95.05 |
| ERank-Mean | 94.73 | 96.14 | 95.44 |
| AttEntropy-Mean | 94.67 | 96.32 | 95.50 |
| Fixed-1 | 94.53 | 95.73 | 95.13 |
| Laplacian Default | 93.08 | 96.09 | 94.58 |
| Laplacian Tuned | 92.67 | 97.43 | 95.05 |

표는 TinyLLaVA 본평가 부분집합의 Full 대비 평균 상대 성능이다. Joint는 반올림 전 두 예산 점수의 동일 가중 평균이다. ERank-Old는 공식 정규화 규칙을 TinyLLaVA에 이식한 비교군이며 원논문 전체 재현은 아니다. Mean Default의 네 주요 대비에서 낮은 점추정치를 관찰했지만 보정 구간 모두 0을 포함했다. [전체 표 및 원본 신뢰구간](EXPERIMENT_RESULTS.md)

## 관찰과 결론

- **측정 대상.** 픽셀 Laplacian은 특징 공간이나 Attention 구조와 달랐다. 개발셋 상위 11장의 Laplacian 값이 합의 32.93%였다. 본평가 473/679장에서 Mean Laplacian 계수가 Mean ERank보다 낮았다. Pearson 상관은 ERank–Entropy 0.622, ERank–Laplacian 0.284, Entropy–Laplacian 0.132였다. [상관계수](../results/complexity-correlations.csv)
- **적응형 임계값.** Default K64/K128에서 ERank-Mean의 평균 상한 도달률은 71.83%/82.97%, Fixed-1은 72.91%/83.93%였다. ERank·Entropy와 Fixed-1의 정확도 차이는 불확실했으며, 상한이 복잡도 계수의 직접 영향을 제한했을 가능성이 있다. Fixed-1은 복잡도만 고정하며 순위에 따라 임계값은 변한다.
- **선택 메커니즘.** Tuned의 K64→K128 추가 토큰 중 97.97%가 Backfill이었다. 같은 Tuned 방법의 평균 상대 성능은 92.67%→97.43%였고 ERank-Mean과의 K128 대조는 +1.28%p [−1.89, +4.46]이었다. 동일 High에서 ERank, Entropy, Fixed-1 역시 대량 Backfill을 사용했고 네 지표의 K128 Attention Top-K Jaccard는 0.858–0.862였다. 다른 보충 규칙 대비 정확도 효과와 세 High 방법의 전체 정확도는 검증하지 않았다.
- **효율.** K64에서 ERank-Mean 7.84ms, Laplacian Default 1.62ms, Attention Entropy 0.16ms였다. Laplacian Default의 6.22ms 절감은 ERank-Mean E2E 평균의 약 0.46%였고 실제 E2E 절감으로 이어지지 않았다.
- **범위.** 고정 부분집합과 한 TinyLLaVA 모델을 사용했다. 개발셋 110장(POPE의 경우 10개 이미지 cluster)으로 두 예산 65개 설정을 비교했으므로 선택 편향이 가능하다. 기존 ERank-Old K128에서는 Backfill이 이미지의 67.75%, 토큰 예산의 16.39%에 나타났으나 Tuned 수준의 대규모 보충은 관찰되지 않았다. 알고리즘 변경 없이 연구를 종료했으며 보충 규칙의 독립 정확도 효과와 순수 Attention Top-K 본평가 비교는 미검증이다.

[전체 공개 보고서](RESEARCH_REPORT_KO.md) · [재현 범위](REPRODUCE.md)
