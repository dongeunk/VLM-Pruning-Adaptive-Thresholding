# VLM Visual Token Pruning — Image Complexity and Adaptive Thresholding

**AgilePruner의 이미지 복잡도 지표를 Laplacian Variance로 대체하면 정확도를 유지하면서 추론 효율을 높일 수 있는가?**

TinyLLaVA 1.4B · 576개 시각 토큰 · K64/K128 · 본평가 679장·1,074문항 · 개발셋 110장·160문항

## 1. 핵심 연구 결과 (Key Findings)

- **복잡도 지표:** Laplacian Variance는 Effective Rank보다 계산 비용이 낮았지만, 정확도와 종단 간 추론 시간 모두에서 대체할 명확한 이점을 확인하지 못했다.
- **Adaptive Threshold의 역할:** Effective Rank, Attention Entropy, Fixed-1의 성능 차이가 작았으며, 세 방법 모두 Greedy 선택 단계의 상당 부분에서 임계값 상한에 도달했다. 복잡도 지표의 영향이 상한에 의해 제한될 가능성을 시사한다.
- **Backfill 메커니즘:** 높은 임계값 설정에서 Laplacian뿐 아니라 다른 복잡도 지표에서도 Attention Backfill이 크게 증가했다. 높은 임계값에서 최종 선택이 Attention Top-K에 가까워지는 현상을 관찰했다.

| 방법 | K64 (%) | K128 (%) |
| --- | ---: | ---: |
| ERank-Mean | **94.73** | 96.14 |
| AttEntropy-Mean | 94.67 | 96.32 |
| Fixed-1 | 94.53 | 95.73 |
| Laplacian Default | 93.08 | 96.09 |
| Laplacian Tuned | 92.67 | **97.43** |

평균 상대 성능은 각 벤치마크의 점수를 해당 벤치마크의 Full 점수로 나눈 뒤 동일 가중 평균한 값이다. 굵은 값은 열별 최고 점추정치이며, 통계적으로 우월함을 뜻하지 않는다.

![K64와 K128에서 ERank-Mean, AttEntropy-Mean, Fixed-1 및 두 Laplacian 설정의 Full 대비 평균 상대 성능](figures/main-relative-performance-primary.png)

[연구 요약](docs/RESEARCH_SUMMARY_KO.md) · [상세 보고서](docs/RESEARCH_REPORT_KO.md) · [전체 성능과 신뢰구간](docs/EXPERIMENT_RESULTS.md) · [가설 검증표](docs/HYPOTHESIS_VERIFICATION.md)

## 2. 연구 배경 (Research Motivation)

AgilePruner는 Attention 순위와 이미지 복잡도로 유사 패치의 제거 임계값을 조절한다. Effective Rank는 특징 공간의 스펙트럼 다양성을 측정하며, 이를 계산하려면 스펙트럼 연산이 필요하다. 원논문은 Appendix B.2, Table 11에서 Attention Entropy를 대체 복잡도 지표로 이미 비교했으며, LLaVA-1.5에서 Effective Rank 기반 방식과 유사한 평균 상대 성능을 보고했다.

본 연구는 이를 TinyLLaVA 1.4B에 이식하고, 픽셀 공간에서 계산 가능한 Laplacian Variance와 복잡도 계수를 고정한 Fixed-1까지 비교 범위를 확장했다. 복잡도를 계산하는 비용뿐 아니라 복잡도에 따라 제거 임계값을 조절하는 방식이 실제 토큰 선택 및 질문 응답 성능에 미치는 영향을 검증했다. [AgilePruner, ICLR 2026 — Appendix B.2](https://openreview.net/forum?id=2NLkhPex1M)

## 3. 실험 설계 (Experimental Setup)

| 항목 | 설정 |
| --- | --- |
| 모델 | TinyLLaVA 1.4B |
| 시각 토큰 | Full 576개, K64·K128 |
| 본평가 | 679장·1,074문항: POPE 방식 79장·474문항, GQA 300장·300문항, TextVQA 300장·300문항 |
| 개발셋 | 110장·160문항 |
| 통계 | 이미지 단위 paired cluster bootstrap 10,000회, 가설군별 다중 비교 보정 |

같은 Attention 내림차순과 cosine distance를 사용하면서 복잡도 계수만 변경한다. 토큰의 최초 Attention 순위를 $r_t$라 하면 임계값은 다음과 같다.

$$
\tau_t=\min(\tau_{\max},\alpha r_t C),\qquad r_t\in\{1,\ldots,576\}.
$$

높은 Attention의 살아 있는 후보를 선택한 뒤 해당 후보와의 거리가 임계값보다 작은 후보를 제거한다. 후보가 부족하면 최초 Attention 순위에서 아직 선택되지 않은 토큰으로 보충한다(Backfill). 기존 CUDA 동점 순서와 원래 패치 위치를 유지했다.

| 방법 | 복잡도 측정 기준 | 복잡도 계수 ($C$) |
| --- | --- | --- |
| ERank-Mean | 시각 토큰의 특징 다양성 | $E/\mu_E$ |
| AttEntropy-Mean | Attention 분포의 엔트로피 | $H/\mu_H$ |
| Laplacian | 이미지의 Laplacian 분산 | $L/\mu_L$ |
| Fixed-1 | 복잡도 측정 없음 | $1$ |

Mean Normalization에서 $\mu_E$, $\mu_H$, $\mu_L$은 각 복잡도 지표의 고정된 개발셋 평균이다. Fixed-1은 복잡도 계수만 고정하며, 임계값은 Attention 순위에 따라 변한다. 공식 구현의 Effective Rank 기준값 90 대신 개발셋 평균을 사용하는 공통 비교 조건이며, 원논문 전체 재현은 아니다. 기존 보조 정규화 실험의 집계는 원본 기록으로 보존했다.

POPE 방식 본평가는 COCO val2014 주석으로 별도 구성한 객체 존재 질문이며 공식 전체 POPE 데이터셋을 사용한 점수가 아니다. 사람의 최종 라벨 검토는 완료되지 않았다. 공식 논문의 모델·평가 범위와 다르다. [정규화 수식·평가 표본·계측 조건](docs/METHODOLOGY.md)

## 4. 이미지 복잡도 분석 (Complexity Analysis)

Laplacian이 Effective Rank와 다른 토큰 선택 결과를 보이는 이유를 알아보기 위해, **이미지 복잡도 순위가 얼마나 비슷한지**와 **정규화한 계수의 분포가 어떻게 다른지**를 살펴봤다.

### 4.1 복잡도 지표 간 상관관계

본평가 679장에서 세 지표의 Pearson 상관계수를 비교했다.

| 지표 | Effective Rank | Attention Entropy | Laplacian Variance |
| --- | ---: | ---: | ---: |
| Effective Rank | 1.000 | 0.622 | 0.284 |
| Attention Entropy | 0.622 | 1.000 | 0.132 |
| Laplacian Variance | 0.284 | 0.132 | 1.000 |

Effective Rank와 Attention Entropy의 상관계수는 0.622인 반면, Laplacian과 두 지표의 상관계수는 각각 0.284와 0.132로 더 낮았다. 이는 픽셀의 밝기 변화량을 측정하는 Laplacian이 토큰 특징의 다양성 및 Attention 분포와 다른 정보를 담을 수 있음을 보여준다. 상관계수만으로 어떤 지표가 의미적 복잡도를 더 정확히 측정하는지 판단할 수는 없다.

[원본 상관계수 및 Spearman 상관](results/complexity-correlations.csv)

### 4.2 동일한 이미지에 대한 복잡도 순위 차이

본평가 이미지 679장을 각 지표의 값에 따라 정렬했다. 한 지표에서는 상위 25%, 다른 지표에서는 하위 25%에 속하는 이미지를 확인했다.

| 복잡도 순위 | 이미지 수 |
| --- | ---: |
| Laplacian 상위 25% · Effective Rank 하위 25% | 18장 |
| Laplacian 하위 25% · Effective Rank 상위 25% | 16장 |

![반복 경계와 낮은 대비에서 복잡도 측정이 어긋날 수 있는 이유를 설명한 한글 개념도](figures/complexity-disagreement-concept-ko.png)

왼쪽은 반복적인 선명한 경계가 픽셀 변화량을 높여도 토큰 특징의 다양성은 낮을 수 있는 경우이고, 오른쪽은 밝기 변화가 작더라도 다양한 시각적 특징을 포함할 수 있는 경우다. 그림의 패턴은 개념 설명용이며 실제 벤치마크 이미지나 모델 입력이 아니다. 18장과 16장은 실제 순위 비교에서 얻은 집계다.

### 4.3 평균 정규화 이후 복잡도 분포 (ECDF)

![개발셋과 본평가에서 복잡도 계수의 누적 분포](figures/complexity-ecdf.png)

**그래프 읽는 법**

- 왼쪽: 개발셋 110장 / 오른쪽: 본평가 679장
- 가로축: 복잡도 원본 값을 해당 지표의 개발셋 평균으로 나눈 계수 $C$. 점선인 $C=1$은 개발셋 평균에 해당한다.
- 세로축: 해당 계수 이하인 이미지의 누적 비율. 예를 들어 세로축 0.5에서 곡선과 만나는 가로축 값은 중앙값이다.
- 파란색: Effective Rank / 초록색: Attention Entropy / 주황색: Laplacian Variance. 곡선이 빠르게 상승하면 값이 좁은 구간에 몰려 있고, 넓게 퍼져 상승하면 이미지별 값의 차이가 크다는 의미다.

| 정규화된 복잡도 계수 | 개발셋 중앙값 | 본평가 중앙값 | 본평가 $C<1$ 비율 |
| --- | ---: | ---: | ---: |
| Effective Rank | 1.010 | 1.003 | 48.90% |
| Attention Entropy | 1.004 | 1.002 | 48.75% |
| Laplacian | 0.695 | 0.673 | 67.16% |

세 지표 모두 개발셋 평균을 1로 맞췄지만 분포의 형태는 다르다. Effective Rank와 Attention Entropy는 1 주변에 집중된 반면, Laplacian은 넓게 퍼져 있고 오른쪽 꼬리가 길다. 개발셋 상위 11장(10%)이 Laplacian 값 총합의 **32.93%**를 차지할 정도로 일부 이미지의 값이 컸다. 본평가에서는 **473/679장(69.66%)**의 Laplacian 계수가 동일 이미지의 Effective Rank 계수보다 낮았다.

이는 동일한 Attention 순위와 Default 설정에서도 Laplacian의 작은 복잡도 계수가 제거 임계값의 증가를 늦출 수 있음을 뜻한다. 단, 임계값 상한과 이전 선택·제거 경로에 따라 실제 토큰 선택은 달라지며, 이 분포만으로 최종 정확도 차이의 원인을 확정할 수는 없다.

[분포 통계 원본](results/complexity-distribution.csv) · [상세 분석](docs/RESEARCH_REPORT_KO.md#complexity-findings) · [계수 산점도](figures/complexity-coefficient-scatter.png)

## 5. Adaptive Threshold와 Backfill 분석

### 5.1 고정 복잡도와 임계값 상한

Default는 α=0.01, τ_max=0.25다. $C=1$인 예에서 최초 Attention 순위 25부터 임계값이 상한에 도달한다. High(α=0.04, τ_max=0.50)에서는 순위 13부터 상한에 도달한다.

본평가에서 Default의 Greedy 선택 단계 중 상한에 도달한 비율을 이미지별로 계산 후 평균하면 다음과 같다.

| 방법 | K64 | K128 |
| --- | ---: | ---: |
| ERank-Mean | 71.83% | 82.97% |
| AttEntropy-Mean | 72.35% | 83.50% |
| Fixed-1 | 72.91% | 83.93% |
| Laplacian Default | 49.72% | 68.80% |

ERank-Mean과 AttEntropy-Mean의 Fixed-1 대비 평균 상대 성능 차이는 K64/K128에서 각각 +0.20/+0.41%p 및 +0.14/+0.60%p였고, 네 보정 신뢰구간은 모두 0을 포함했다. 많은 Greedy 단계에서 공통 상한 0.25가 적용되어 복잡도 계수의 직접 영향이 제한되었을 가능성이 있다. 초기 선택 및 제거 경로의 차이는 이후에도 영향을 줄 수 있으므로 이 관찰만으로 성능 차이의 원인을 확정할 수 없다. [상한 도달 비율 원본 CSV](results/matched-threshold-summary.csv) · [Fixed-1 통계 대비](docs/EXPERIMENT_RESULTS.md#paired-effects)

### 5.2 하이퍼파라미터 탐색

개발셋에서 42개 조합을 평가한 뒤 23개를 추가해 총 65개를 비교했다. 두 예산의 공동 최고 설정은 **α=0.04, τ_max=0.50**으로 유지됐다. 개발셋 Joint는 104.80%였으나 본평가에서는 Default 대비 K64 −0.41%p, K128 +1.34%p였다. 작은 개발셋의 반복 사용에 따른 선택 편향과 과적합 가능성이 있다. [개발셋 Heatmap](figures/development-joint-heatmap.png) · [전체 탐색 및 보정 구간](docs/EXPERIMENT_RESULTS.md#development-grid)

### 5.3 높은 임계값에서 나타나는 Backfill

같은 High 설정(α=0.04, τ_max=0.50)을 네 복잡도 방식에 적용해 토큰 선택 경로를 비교했다.

| 복잡도 | K64 평균 Backfill | K128 평균 Backfill | K128 Attention Top-K와 Jaccard |
| --- | ---: | ---: | ---: |
| ERank-Mean | 31.04 | 94.70 | 0.862 |
| AttEntropy-Mean | 31.12 | 94.77 | 0.861 |
| Fixed-1 | 31.10 | 94.74 | 0.861 |
| Laplacian Tuned | 25.74 | 88.45 | 0.858 |

![방법별 K64 및 K128 Greedy 토큰과 Backfill 토큰의 평균 구성](figures/greedy-and-backfill-primary.png)

Laplacian Tuned의 Backfill은 K64 예산의 40.22%, K128의 69.10%였다. K64에서 K128로 늘린 추가 43,456개 중 **42,575개(97.97%)**가 Attention Backfill이었다. Default 대비 High에서 네 지표 모두 Attention Top-K와의 Jaccard가 증가했다. 이는 높은 제거 임계값 설정이 후보 소진과 결합할 때 이미 제거했던 고Attention 패치를 다시 선택하는 현상이 여러 지표에서 나타난다는 관찰이다.

같은 Tuned 설정의 성능은 92.67%→97.43%로 증가했지만, 다른 보충 규칙과 같은 Greedy prefix에서 정확도를 비교하지 않아 Attention Backfill 자체의 독립적인 정확도 효과는 확인하지 못했다. Laplacian 이외 세 High 비교군은 선택 과정만 평가했고, 전체 정확도는 산출하지 않았다. α와 상한을 동시에 바꾸었으므로 개별 효과도 분리되지 않는다. [추가 토큰 경로·예산 상호작용](docs/RESEARCH_REPORT_KO.md#backfill-findings) · [동일 High 비교](figures/matched-threshold-backfill.png)

## 6. 성능 및 추론 효율 (Performance & Efficiency)

### 성능 해석

- Tuned의 ERank-Mean 대비 K64 −2.06%p [보정 CI −5.68, +1.45], K128 +1.28%p [−1.89, +4.46], Joint −0.39%p [−3.04, +2.08]였다. 모든 구간은 0을 포함한다. 차이의 방향이 불확실하며, 동등성이나 비열등성이 입증된 것은 아니다.
- **POPE F1:** Tuned는 ERank-Mean보다 거짓 양성이 두 예산 모두 18건 적었다. 거짓 음성은 늘었고 F1 차이의 구간은 0을 포함했다. K128의 Default 대비 F1 차이는 +2.72%p [보정 CI +0.58, +5.02]였다. 객체 존재 질문에 한한 관찰이다.
- **GQA / TextVQA:** Default Laplacian의 K64 상대 하락에 TextVQA가 가장 크게 기여했다. Tuned K64는 ERank-Mean보다 선택 Effective Rank와 공간 점유율이 낮았으나 평균 쌍별 거리는 더 컸다. 선택 지표가 정확도 차이를 일으켰는지는 미확인이다.

[벤치마크별 점수·보정 신뢰구간·오류 유형](docs/EXPERIMENT_RESULTS.md)

### 복잡도 계산 비용과 종단 간 추론

| K64 방법 | 복잡도 계산 (ms) | E2E (ms) |
| --- | ---: | ---: |
| ERank-Mean | 7.84 | 1,350.84 |
| AttEntropy-Mean | 0.16 | 1,343.26 |
| Fixed-1 | 0.00 | 1,343.22 |
| Laplacian Default | 1.62 | 1,354.07 |
| Laplacian Tuned | 1.68 | 1,340.07 |

Default Laplacian은 ERank-Mean의 복잡도 계산 시간보다 약 79.3% 낮았지만, 절감한 6.22ms는 해당 ERank-Mean E2E 평균의 약 0.46%였다. 이미 계산한 Attention을 이용한 Entropy는 0.16ms로 더 저렴했다. Default의 복잡도 계산 절감은 E2E 절감으로 이어지지 않았다. 대표 30장·조건별 60회 독립 측정의 기술 비교이며 생성 길이와 실행 세션의 영향이 있다. 캐시와 재사용을 포함한 정확도 원장 처리 시간과는 구분한다. [K128 및 지연 계측 상세](docs/EXPERIMENT_RESULTS.md#latency)

![가지치기 시간과 종단 간 추론 시간 비교](figures/latency.png)

## 7. 결론 및 한계 (Conclusion & Limitations)

이번 TinyLLaVA 부분집합에서 Laplacian Variance로 기존 복잡도 지표를 대체할 명확한 정확도 또는 종단 간 추론 이점을 확인하지 못했다. 대신 복잡도 지표 간 차이, 고정 복잡도 비교, 임계값 상한 및 후보 소진과 Attention Backfill의 관계를 분석했다.

단일 모델·고정 평가 부분집합, 작은 개발셋과 반복 사용, Laplacian 위주의 비대칭 탐색, 주석 기반 POPE 표본, 소수 이미지의 효율 계측이 해석 범위를 제한한다. 본 연구는 Backfill 규칙을 변경하지 않고 종료했으며, 보충 방식의 독립적 효과나 순수 Attention Top-K의 본평가 비교는 후속 연구로 남아 있다. Fixed-1은 복잡도만 고정한 조건이지 순위와 무관한 고정 임계값 비교가 아니다.

[전체 연구 보고서](docs/RESEARCH_REPORT_KO.md) · [가설별 근거와 반대 증거](docs/HYPOTHESIS_VERIFICATION.md)

## 8. 재현 방법과 참고 자료 (Reproducibility & References)

공개 자료로 집계 파일 무결성을 확인하고 성능 요약 및 개념 그림을 다시 그릴 수 있다. 합성 fixture로 선택·채점·Bootstrap 핵심 로직을 확인할 수 있으며, 기존 토큰 선택과 응답 평가를 다시 계산하려면 별도 확보한 캐시와 문항별 응답이 필요하다. 새 GPU 환경에서 전체 성능을 재현하는 코드와 데이터는 공개 범위에 포함되지 않는다.

[환경 설정 및 검증 명령](docs/REPRODUCE.md) · [공개 결과 파일 안내](results/README.md) · [원본 집계와 그림 SHA-256](results/ARCHIVED_SHA256.json)

- [AgilePruner — ICLR 2026 논문](https://openreview.net/forum?id=2NLkhPex1M) · [비교에 사용한 공식 구현](https://github.com/cvsp-lab/AgilePruner/tree/6829283ded10bdec58361512a32676c71bbd17d3)
- [TinyLLaVA 모델 체크포인트](https://huggingface.co/bczhou/tiny-llava-v1-hf/tree/70f28eb22f0265a8a41858f6aebc1928cedd53eb)
- [POPE 논문](https://arxiv.org/abs/2305.10355) · [GQA](https://cs.stanford.edu/people/dorarad/gqa/) · [TextVQA](https://textvqa.org/)
- [관련 연구 포트폴리오 — Sensitivity & Coverage](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage) · [제3자 고지](THIRD_PARTY_NOTICES.md)
