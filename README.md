# VLM Visual Token Pruning — Image Complexity and Token Budget in Adaptive Thresholding

**이미지의 픽셀 변화(Laplacian)가 AgilePruner의 복잡도 계산을 대체할 수 있을까?**

처음에는 Effective Rank를 계산하는 비용을 줄이기 위해 Laplacian Variance를 사용했다. 단순 교체로는 성능이 떨어졌다. 임계값을 높이자 K128에서는 점수가 올랐지만 K64에서는 더 떨어졌다. 그 차이를 이해하려고 어떤 토큰을 제거하고 다시 채웠는지, 일부 이미지가 정규화 평균에 얼마나 영향을 줬는지 살펴봤다.

정규화 방식을 바꾸면서 새로운 질문이 생겼다. **성능이 오른 이유는 이미지마다 복잡도를 구분했기 때문일까, 임계값이 올라가는 속도를 바꿨기 때문일까?**

[연구 요약](docs/RESEARCH_SUMMARY_KO.md) · [Part I · Laplacian 개선](#part-i) · [Part II · 이미지 적응성 검증](#part-ii) · [실험 결과 파일](results/README.md) · [재현 방법](docs/REPRODUCE.md)

## 1. 핵심 연구 결과

### 1.1 Laplacian을 어떻게 바꾸면 성능이 향상됐나?

K64와 K128은 남기는 시각 토큰 수다. 각 점수는 토큰 576개를 모두 사용한 모델(Full) 대비 세 벤치마크의 평균 상대 성능이다. 두 예산 평균은 반올림 전 K64와 K128 점수를 더해 2로 나눈 값이다.

| 방법 | 바꾼 조건 | K64 (%) | K128 (%) | 두 예산 평균 (%) |
| --- | --- | ---: | ---: | ---: |
| ERank-Mean | 특징의 다양성 | 94.732 | 96.144 | 95.438 |
| AttEntropy-Mean | Attention 분포의 엔트로피 | 94.666 | 96.325 | 95.495 |
| Laplacian Default | 개발셋 전체 평균으로 정규화 | 93.078 | 96.089 | 94.583 |
| Laplacian Tuned | α와 임계값 상한을 함께 높임 | 92.668 | **97.428** | 95.048 |
| Laplacian-Trimmed | 평균 계산에서 상위 10% 제외 | 94.121 | 96.458 | 95.289 |
| Laplacian-Trimmed + 상한 1.05 | 정규화 후 복잡도 계수도 제한 | **94.823** | 97.112 | **95.968** |

상위 10%를 평균 계산에서만 제외한 Laplacian-Trimmed는 K128에서 ERank와 AttEntropy를 앞섰다. 위 표의 마지막 행처럼 Laplacian-Trimmed에만 계수 상한 1.05를 적용하면 K64에서도 두 기본 비교군을 앞섰다.

**네 방법 모두에 동일한 계수 상한 1.05를 적용했을 때도 Laplacian-Trimmed가 두 예산 평균 95.968%로 1위를 기록했다.** 이때 K64 1위는 ERank-Mean, K128 1위는 Laplacian-Trimmed였다. [동일 상한 비교표](#cap-105)

상·하한을 바꿔 가며 비교한 30개 조건 중 Laplacian-Trimmed가 ERank와 AttEntropy를 동시에 앞선 조건은 **K128에서 21개, K64에서 1개**였다. [30개 조건 전체 성능표](results/matched-grid30/README.md) · [정규화 분석](docs/NORMALIZATION_ANALYSIS.md)

### 1.2 이미지마다 복잡도를 계산하는 것이 유리했나?

복잡도 계수의 상·하한을 풀고 다섯 방법에 같은 α 후보 25개를 적용했다. 방법별 최고점을 비교하면 K64에서는 AttEntropy(94.846%)가 Fixed(94.748%)를 앞섰고, K128에서는 Fixed(97.646%)가 가장 높았다. 이미지별 복잡도를 계산하는 방식이 두 예산에서 일관되게 앞서지는 않았다.

### 1.3 토큰 예산에 따라 적절한 α가 달라지는가?

**다섯 방법 모두 K64에서 최고점을 기록한 α가 K128보다 컸다.** α가 클수록 같은 이미지에서 유사한 패치를 제거하는 임계값이 더 빠르게 올라간다.

아래 α와 점수는 본평가 전체에서 예산별로 고른 최고점이다. 마지막 열은 별도로 진행한 5-Fold 교차검증에서 K64에 더 큰 α를 선택한 횟수다.

| 방법 | K64 α | K64 (%) | K128 α | K128 (%) | K64 α > K128 α (교차검증) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed (C=1) | 0.0080 | 94.748 | 0.0050 | **97.646** | 5/5 |
| ERank | 0.0080 | 94.781 | 0.0035 | 97.470 | 5/5 |
| AttEntropy | 0.0075 | **94.846** | 0.0050 | 97.278 | 5/5 |
| Laplacian | 0.0115 | 94.569 | 0.0095 | 97.315 | 5/5 |
| Laplacian-Trimmed | 0.0085 | 94.569 | 0.0070 | 97.214 | 4/5 |

교차검증에서도 **25개 조합 중 24개**에서 K64에 더 큰 α를 선택했다. 다섯 방법이 같은 이미지를 공유하고 Fold마다 α 선택에 쓴 이미지도 일부 겹치므로, 25번의 독립 실험으로 해석할 수는 없다.

예산에 따라 선택된 α가 달라져도 예산별 조절이 항상 유리하지는 않았다. 교차검증에서 Fixed의 두 예산 평균은 공통 α일 때 95.338%, 예산별 α일 때 95.038%였다. 동일 상·하한 비교와 α 비교 모두 다중 비교 보정 후 성능 우위는 확인되지 않았다. [교차검증 결과](docs/CROSS_VALIDATION.md) · [Fold별 α](results/alpha-sweep/policies.csv)

## 2. 연구 배경

[AgilePruner 논문](https://openreview.net/forum?id=2NLkhPex1M)은 이미지 복잡도에 따라 유사한 토큰을 제거하는 기준을 조절한다. 원논문의 Appendix B.2, Table 11에서는 특징의 스펙트럼을 계산하는 Effective Rank와 이미 계산한 Attention을 이용하는 Attention Entropy를 비교했다.

여기서는 **모델 입력 이미지에서 바로 계산할 수 있는 Laplacian Variance**를 세 번째 지표로 추가했다. 복잡도 측정 비용, 최종 토큰 구성, 질문 응답 성능을 따로 확인했다.

## 3. 실험 설계

| 항목 | 설정 |
| --- | --- |
| 모델 및 입력 | TinyLLaVA 1.4B · FP16 · 336×336 · 시각 토큰 576개 |
| 개발셋 | 110장 · 160문항. 정규화 기준 계산과 초기 설정 탐색에 사용 |
| 본평가 | 679장 · 1,074문항. POPE 방식 474문항, GQA 300문항, TextVQA 300문항 |
| 평균 상대 성능 | POPE 방식 F1, GQA 정확도, TextVQA 정확도를 각각 Full 점수로 나눈 뒤 동일 가중 평균 × 100 |
| 기본 설정 | α = 0.01, 임계값 상한 = 0.25 |

CLS Attention이 높은 패치부터 선택한다. 현재 선택한 패치의 **최초 Attention 순위**를 $r$이라 하면 제거 임계값은 다음과 같다.

$$
\tau_r=\min(\alpha\, C_{\mathrm{image}}\,r,\ \tau_{\max}),\qquad r=1,\ldots,576.
$$

선택한 패치와의 cosine distance가 임계값보다 작은 후보를 제거한다. 임계값이 클수록 더 많은 후보가 제거될 수 있다. K개를 고르기 전에 후보가 소진되면 아직 선택하지 않은 패치를 원래 Attention 순으로 채운다. 이를 **Backfill**이라 부른다.

**복잡도 계수의 상한**은 $C$를 제한해 이미지별 임계값의 증가 속도를 조절한다. **임계값 자체의 상한**은 $\tau_{\max}$로, 최종 제거 기준이 이 값을 넘지 않게 한다. Fixed에서도 순위 $r$에 따라 임계값이 변한다. [방법과 평가 세부 사항](docs/METHODOLOGY.md)

<a id="part-i"></a>

## Part I. 이미지 복잡도 지표의 대체 및 개선

### 4. 단순 교체와 임계값 튜닝

**단순 교체에서 가장 크게 떨어진 곳은 K64의 TextVQA였다.** ERank에서 Laplacian으로 바꾸자 POPE 방식 F1은 73.19로 같았지만 GQA는 60.00 → 59.33, TextVQA는 42.37 → 40.63으로 낮아졌다.

K64에서 복잡도 계산은 7.84 → 1.62 ms로 빨라졌다. 그러나 전체 추론 시간은 1,350.84 → 1,354.07 ms였다. Attention Entropy의 계산 시간은 0.16 ms였다. [30장 지연 측정](docs/EXPERIMENT_RESULTS.md#latency)

**Laplacian에 맞게 임계값을 조절하면 어떨까?** 개발셋에서 처음 42개 조합을 비교하고 23개를 추가했다. 두 예산 평균이 가장 높은 설정은 α=0.04, 임계값 상한 0.50이었다. 이를 본평가에 적용하자 Default 대비 K64는 **−0.41%p**, K128은 **+1.34%p**였다.

| Laplacian 설정 | K64 Backfill 발생 이미지 | K64 평균 보충 수 | K128 Backfill 발생 이미지 | K128 평균 보충 수 |
| --- | ---: | ---: | ---: | ---: |
| Default | 0.74% | 0.03개 | 47.42% | 10.90개 |
| Tuned | 93.96% | 25.74개 | 99.26% | 88.45개 |

Tuned에서 토큰 수를 64개에서 128개로 늘렸을 때 **추가 토큰의 97.97%가 Attention 순으로 보충됐다.** 임계값을 높이면 유사한 패치를 더 많이 제거하지만, 후보가 소진되면 앞서 제거한 패치도 다시 들어올 수 있다. 이 현상만으로 두 예산의 점수 차이를 설명할 수는 없다.

[초기 성능과 신뢰구간](docs/EXPERIMENT_RESULTS.md) · [개발셋 탐색](docs/EXPERIMENT_RESULTS.md#development-grid) · [Greedy와 Backfill 구성](figures/greedy-and-backfill-primary.png)

### 5. 이미지 분포를 보고 정규화를 다시 설계하다

#### 5.1 같은 이미지가 다르게 평가되는 이유

![Laplacian과 Effective Rank가 다르게 평가할 수 있는 선명한 반복 무늬와 흐린 거리 풍경](figures/complexity-disagreement-example.jpg)

왼쪽처럼 경계가 선명한 반복 무늬는 Laplacian이 높아도 특징의 다양성이 낮을 수 있다. 오른쪽처럼 여러 객체가 있어도 초점이 흐리거나 대비가 낮으면 Laplacian은 작을 수 있다. 그림은 설명용으로 생성한 예시다.

실제 본평가에서 Laplacian이 상위 25%이면서 Effective Rank가 하위 25%인 이미지는 **18장**, 반대는 **16장**이었다. [지표별 상관과 분포 분석](docs/RESEARCH_REPORT_KO.md#complexity-findings)

#### 5.2 큰 계수만 자르면 충분할까?

![복잡도 계수의 누적 분포. 주황색 Laplacian의 분포가 가장 넓다](figures/complexity-ecdf.png)

가로축은 개발셋 평균으로 나눈 계수, 세로축은 그 값 이하인 이미지 비율이다. ERank와 AttEntropy는 1 근처에서 급격히 올라가고, Laplacian은 넓게 퍼져 있다.

개발셋에서 **상위 11장이 Laplacian 값 총합의 32.93%를 차지했다.** 큰 값 몇 개가 평균을 끌어올리면서 그 평균으로 나눈 나머지 이미지의 계수가 작아졌다. 본평가 679장 중 473장에서 Laplacian 계수가 ERank보다 작았다.

먼저 큰 계수에 1.5, 2.0, 3.0의 상한을 씌웠다. Backfill은 일부 줄었지만 Tuned의 K64 하락은 해소되지 않았다. **이미 작아진 계수는 상한을 씌워도 그대로다.** 다음 실험에서는 평균을 계산하는 단계부터 바꿨다.

#### 5.3 개발셋의 큰 값만 평균 계산에서 빼면?

| 평균 계산에서 제외한 상위 비율 | 제외한 개발 이미지 | K64 (%) | K128 (%) |
| --- | ---: | ---: | ---: |
| 0% | 0장 | 93.078 | 96.089 |
| 5% | 6장 | 93.967 | 96.178 |
| **10%** | **11장** | **94.121** | **96.458** |
| 15% | 17장 | 93.927 | 95.463 |

평가 이미지는 모두 유지했고 계수 상·하한은 적용하지 않았다. 10%를 제외하자 개발셋 계수의 중앙값은 **0.695 → 0.933**으로 이동했다. 15%에서는 중앙값이 1.015에 더 가까워졌지만 K128 점수는 떨어졌다. 이후 상위 10% 제외 방식을 **Laplacian-Trimmed**로 표기한다.

#### 5.4 극단값 제외 후 기존 복잡도 지표와의 비교

네 방법 모두 α=0.01, 임계값 상한 0.25로 고정하고 복잡도 계수에는 상·하한을 적용하지 않았다. Laplacian-Mean은 1.1의 Laplacian Default와 같은 설정이다.

| 방법 | K64 (%) | K128 (%) | 두 예산 평균 (%) |
| --- | ---: | ---: | ---: |
| ERank-Mean | **94.732** | 96.144 | 95.438 |
| AttEntropy-Mean | 94.666 | 96.325 | **95.495** |
| Laplacian-Mean | 93.078 | 96.089 | 94.583 |
| Laplacian-Trimmed | 94.121 | **96.458** | 95.289 |

상위 10%를 정규화 평균 계산에서 제외하자 Laplacian-Mean 대비 K64는 1.043%p, K128은 0.369%p 높아졌다. **K128에서는 Laplacian-Trimmed가 가장 높았다.** K64에서는 ERank-Mean이, 두 예산 평균에서는 AttEntropy-Mean이 가장 높았다.

다중 비교 보정 후 평균 상대 성능의 개선은 통계적으로 확인되지 않았다. 다음으로 복잡도 계수의 범위를 조절하면 K64에서도 기존 두 지표를 앞설 수 있는지 살펴봤다.

[기본 비교군 원본](results/normalization/grid120-performance-all.csv) · [정규화 제외율별 원본](results/normalization/initial-trim-performance.csv)

### 6. 같은 계수 범위에서 비교해도 유리할까?

Laplacian의 제외율과 상·하한을 조합해 중복을 뺀 192개 설정을 살펴봤다. 아래 그림은 그중 10% 제외 조건의 일부다. **K64는 아래쪽의 높은 하한에서, K128은 왼쪽 위의 낮은 하한과 낮은 상한에서** 높은 점수가 모였다.

![상위 10% 제외 후 K64와 K128의 30개 하한·상한별 상대 성능](figures/trimmed-bounds.png)

Laplacian에만 유리한 설정을 찾았을 가능성을 점검하기 위해 네 방법에 같은 30개 범위를 적용했다.

<a id="cap-105"></a>

#### 6.1 네 방법에 동일한 상한 1.05를 적용한 결과

5.4와 같은 α=0.01, 임계값 상한 0.25를 유지했다. 네 방법 모두 복잡도 계수의 하한을 0으로 두고 상한을 1.05로 설정했다.

| 방법 | K64 (%) | K128 (%) | 두 예산 평균 (%) |
| --- | ---: | ---: | ---: |
| ERank-Mean | **95.126** | 96.053 | 95.590 |
| AttEntropy-Mean | 94.666 | 96.325 | 95.495 |
| Laplacian-Mean | 93.906 | 96.526 | 95.216 |
| Laplacian-Trimmed | 94.823 | **97.112** | **95.968** |

**두 예산 평균 1위는 Laplacian-Trimmed(95.968%)로, 2위 ERank-Mean보다 0.378%p 높았다.** K64에서는 ERank-Mean이 앞섰지만 K128에서는 Laplacian-Trimmed가 더 큰 차이로 앞섰다.

이 순위는 해당 조건에서 관측한 점수 기준이다. 다중 비교 보정 후 두 방법의 성능 차이는 통계적으로 확인되지 않았다. [원본 순위](results/matched-grid30/ranking-average.csv) · [신뢰구간](results/matched-grid30/bootstrap-results.csv)

#### 6.2 상·하한 30개 조건 전체 비교

상한 1.05에서 나타난 경향이 다른 범위에서도 이어지는지 확인하기 위해 예산별로 30개 조건의 평균과 단독 1위 횟수를 비교했다.

| 방법 | K64 30개 평균 (%) | K128 30개 평균 (%) | K64 단독 1위 | K128 단독 1위 |
| --- | ---: | ---: | ---: | ---: |
| ERank-Mean | **94.995** | 96.125 | **28** | 3 |
| AttEntropy-Mean | 94.666 | 96.268 | 0 | 6 |
| Laplacian-Mean | 94.041 | 96.394 | 0 | 6 |
| Laplacian-Trimmed | 94.532 | **96.533** | 1 | **15** |

[K64 전체 표](results/matched-grid30/README.md#k64) · [K128 전체 표](results/matched-grid30/README.md#k128) · [두 예산 평균](results/matched-grid30/README.md#average)

특히 하한이 0, 0.25, 0.50인 **18개 조건 모두에서 K128은 Trimmed가 ERank와 AttEntropy를 앞섰고, K64는 ERank가 Trimmed를 앞섰다.** K128에서 Trimmed가 두 지표를 앞선 21개 중 일반 Laplacian까지 앞선 경우는 15개였다.

두 예산에서 모두 기존 지표를 앞선 유일한 범위는 **0.90~1.00**이었다. 이 범위에서 Fixed-1과 선택한 패치의 평균 Jaccard 유사도는 K64 **0.954**, K128 **0.978**이었다.

**거의 같은 토큰을 고른다면 이미지별 복잡도를 계산할 필요가 있을까?** [정규화 실험과 30개 조건 상세](docs/NORMALIZATION_ANALYSIS.md)

<a id="part-ii"></a>

## Part II. 이미지 적응형 임계값의 필요성 검증

### 7. 계수를 고정하거나 이미지끼리 섞어 보기

- **Fixed**는 모든 이미지에 같은 계수를 준다. 복잡도 계산을 생략해도 어느 정도 성능이 나오는지 확인한다.
- **Shuffled**는 계수의 분포를 유지한 채 이미지 사이에서 값을 섞는다. 각 이미지에 자기 계수를 연결하는 일이 얼마나 중요한지 확인한다.

상한 1.05를 적용한 Laplacian-Trimmed는 30회 섞은 평균보다 K64에서 **+0.889%p**, K128에서 **+0.686%p** 높았다. 두 차이의 동시 95% 신뢰구간은 모두 0을 포함했다.

사전에 지정한 **Fixed 후보 25개 중** K64에서는 C=0.80, K128에서는 C=0.50의 점수가 가장 높았다. 그런데 α=0.01에서 C=0.50을 고정하는 것은 C=1에서 α=0.005를 쓰는 것과 같다. **Fixed의 계수를 탐색했다면 이미지별 방식에도 같은 α 탐색 기회를 줘야 한다.** [Fixed와 Shuffled 비교](docs/FIXED_AND_SHUFFLED.md)

### 8. 다섯 방법의 α를 같은 범위에서 탐색하다

![다섯 방법의 α별 평균 상대 성능. 각 패널의 큰 점은 방법별 최고점](figures/matched-alpha.png)

임계값 상한을 0.25로 고정하고 계수 제한을 풀었다. 다섯 방법 모두 K64의 최고점이 K128보다 큰 α에서 나타났다. 다만 같은 α에서 Fixed를 앞선 횟수는 방법과 예산에 따라 달랐다.

계수 제한이 없으면 Trimmed는 모든 Laplacian 계수를 약 **1.342배**로 키운다. 이미지 순위는 그대로다. 따라서 정규화로 얻은 성능 변화에는 **α를 키운 효과**도 들어 있다. [25개 α의 점수와 비교](docs/MATCHED_ALPHA_SWEEP.md)

### 9. α가 커질수록 다양한 토큰이 남을까?

K128에서는 다섯 방법 모두 선택한 토큰의 Effective Rank가 중간 α에서 정점을 찍고 감소했다. 같은 이미지에서 α를 한 단계 높인 뒤 Backfill이 늘어난 경우만 살펴봤다. 이 중 **Effective Rank가 낮아진 비율은 방법에 따라 63.0~67.9%였다.**

Greedy 결과를 고정하고 보충 규칙만 바꾸자 K128에서 다양성 기준 보충은 Attention 보충보다 Effective Rank가 높았지만 Attention 보존율은 낮았다. 대체 규칙은 CPU로 토큰 구성만 비교했다. [보충 규칙별 수치와 한계](docs/BACKFILL_ANALYSIS.md)

### 10. 이미지와 토큰 예산 중 무엇에 맞춰 조절할까?

같은 표본에서 α를 고르고 채점하면 후보가 많은 방법에 유리하다. 그래서 이미지 단위로 5개 그룹을 만들고, 4개에서 α를 고른 뒤 남은 그룹을 평가했다. 표는 두 예산 평균이며, 이미지별 지표가 여러 개인 행은 각 열에서 가장 높은 지표를 함께 표시했다.

| 이미지별 C | 예산별 α | 본평가 사후 최고 (%) | 5-Fold 교차검증 (%) |
| --- | --- | ---: | ---: |
| 고정 | 공통 | Fixed 95.778 | Fixed 95.338 |
| 사용 | 공통 | AttEntropy 95.752 | ERank 95.245 |
| 고정 | 별도 | **Fixed 96.197** | Fixed 95.038 |
| 사용 | 별도 | ERank 96.125 | **Laplacian 95.475** |

사후 최고는 예산별 Fixed였지만 교차검증에서는 **일반 Laplacian과 예산별 α** 조합이 가장 높았다. 공통 Fixed와의 차이는 약 0.14%p였다. 교차검증에서 α 선택을 분리했어도 같은 표본에서 연구 방향과 지표를 여러 번 비교했다. [전체 10개 방식과 신뢰구간](docs/CROSS_VALIDATION.md)

## 11. 결론과 한계

- **Laplacian 대체**에서 정규화와 계수 범위가 중요했다. 같은 상·하한에서 K128은 Trimmed, K64는 ERank가 평균적으로 높았다.
- **예산별 α 선택**에서 다섯 방법의 최고점이 같은 방향으로 이동했다. 교차검증에서는 예산별 조절이 항상 유리하지 않았다.
- **해석 범위**는 TinyLLaVA 한 모델과 반복 사용한 부분집합에 한정된다. 후속 정책 비교 126개의 동시 95% 신뢰구간은 모두 0을 포함했다. 방법 간 우월성이나 동등성을 확정할 수 없다.

POPE 방식 문항은 COCO val2014 주석으로 구성한 자체 객체 존재 질문이다. 공식 전체 POPE 결과와 직접 비교하기 어렵고, 사람의 최종 라벨 검토는 완료되지 않았다.

## 12. 재현 방법과 참고 자료

[공개 집계 검증](docs/REPRODUCE.md) · [결과 파일 안내](results/README.md) · [초기 실험의 가설과 반례](docs/HYPOTHESIS_VERIFICATION.md) · [초기 보고서](docs/RESEARCH_REPORT_KO.md) · [개편 전 저장소](https://github.com/dongeunk/VLM-Pruning-Adaptive-Thresholding/tree/a728fdfe93eadef784b8923d2199b42f5b7b81a0)

공개 집계로 주요 표와 그래프를 확인할 수 있다. 이미지별 캐시, 문항별 응답, 전체 GPU 추론 환경은 공개 범위에서 제외했다.


- [AgilePruner — ICLR 2026 논문](https://openreview.net/forum?id=2NLkhPex1M) · [비교에 사용한 공식 구현](https://github.com/cvsp-lab/AgilePruner/tree/6829283ded10bdec58361512a32676c71bbd17d3)
- [TinyLLaVA 모델 체크포인트](https://huggingface.co/bczhou/tiny-llava-v1-hf/tree/70f28eb22f0265a8a41858f6aebc1928cedd53eb)
- [POPE 논문](https://arxiv.org/abs/2305.10355) · [GQA](https://cs.stanford.edu/people/dorarad/gqa/) · [TextVQA](https://textvqa.org/)
- [관련 연구 포트폴리오 — Sensitivity & Coverage](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage) · [제3자 고지](THIRD_PARTY_NOTICES.md)
