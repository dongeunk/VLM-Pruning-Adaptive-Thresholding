# VLM Visual Token Pruning — Image Complexity and Adaptive Thresholding

**AgilePruner의 이미지 복잡도 지표를 Laplacian Variance로 대체하면 정확도를 유지하면서 추론 효율을 높일 수 있는가?**

TinyLLaVA 1.4B · 576개 시각 토큰 · K64/K128 · 본평가 679장·1,074문항 · 개발셋 110장·160문항

## 1. 핵심 연구 결과 (Key Findings)

- **복잡도 지표:** Laplacian Variance는 Effective Rank보다 계산 비용이 낮았지만, 정확도와 종단 간 추론 시간 모두에서 대체할 명확한 이점을 확인하지 못했다.
- **Adaptive Threshold의 역할:** Effective Rank, Attention Entropy, Fixed-1의 성능 차이가 작았으며, 세 방법 모두 Greedy 선택 단계의 상당 부분에서 임계값 상한에 도달했다. 복잡도 지표의 영향이 상한에 의해 제한될 가능성을 시사한다.
- **Backfill 메커니즘:** 높은 임계값 설정에서 Laplacian뿐 아니라 다른 복잡도 지표에서도 Attention Backfill이 크게 증가했다. 높은 임계값에서 최종 선택이 Attention Top-K에 가까워지는 현상을 관찰했다.

| 방법 | K64 (%) | K128 (%) | Joint (%) |
| --- | ---: | ---: | ---: |
| ERank-Old (공식 정규화 방식 이식) | 93.74 | 96.36 | 95.05 |
| ERank-Mean | **94.73** | 96.14 | 95.44 |
| AttEntropy-Mean | 94.67 | 96.32 | **95.50** |
| Fixed-1 | 94.53 | 95.73 | 95.13 |
| Laplacian Default | 93.08 | 96.09 | 94.58 |
| Laplacian Tuned | 92.67 | **97.43** | 95.05 |

평균 상대 성능은 각 벤치마크의 점수를 해당 벤치마크의 Full 점수로 나눈 뒤 동일 가중 평균한 값이다. Joint는 반올림 전 K64·K128 평균 상대 성능의 동일 가중 평균을 소수 둘째 자리까지 표시했다. 굵은 값은 열별 최고 점추정치이며, 통계적으로 우월함을 뜻하지 않는다. ERank-Old는 공식 정규화 규칙을 TinyLLaVA에 이식한 비교군이며 원논문 전체 재현은 아니다.

![K64와 K128에서 ERank-Old, ERank-Mean, Entropy, Fixed 및 Laplacian의 Full 대비 평균 상대 성능](figures/main-relative-performance.png)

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

| 비교 지표 | 입력과 측정 대상 |
| --- | --- |
| Effective Rank | post-projector 특징의 중심화 스펙트럼 다양성 |
| Attention Entropy | 576개 CLS→패치 Attention 분포가 퍼진 정도 |
| Laplacian Variance | 실제 336×336 입력 crop의 회색조 Laplacian 응답 분산 |
| Fixed-1 | 이미지별 복잡도 추정 없이 $C=1$ (순위에 따라 임계값은 여전히 변함) |

Mean Normalization은 각 지표를 고정된 개발셋 평균으로 나눈다. Old Normalization은 공식 Effective Rank 기준값 90의 스케일을 사용한다. ERank-Old와 ERank-Mean을 두어 정규화 변경의 영향과 지표 교체의 영향을 구분했다.

POPE 방식 본평가는 COCO val2014 주석으로 별도 구성한 객체 존재 질문이며 공식 전체 POPE 데이터셋을 사용한 점수가 아니다. 사람의 최종 라벨 검토는 완료되지 않았다. 공식 논문의 모델·평가 범위와 다르다. [정규화 수식·평가 표본·계측 조건](docs/METHODOLOGY.md)

## 4. 이미지 복잡도 분석 (Complexity Analysis)

본평가 679장의 Pearson 상관계수는 다음과 같다.

| 지표 | Effective Rank | Attention Entropy | Laplacian Variance |
| --- | ---: | ---: | ---: |
| Effective Rank | 1.000 | 0.622 | 0.284 |
| Attention Entropy | 0.622 | 1.000 | 0.132 |
| Laplacian Variance | 0.284 | 0.132 | 1.000 |

Laplacian은 ERank·Entropy와 상대적으로 낮은 상관을 보였다. 이는 픽셀의 국소 변화량과 특징 스펙트럼 또는 Attention 분포가 서로 다른 신호를 담는다는 관찰과 일치한다. 어느 지표가 실제 의미적 복잡도를 더 정확히 측정하는지는 이 상관만으로 판단할 수 없다. [원본 상관계수 및 Spearman 상관](results/complexity-correlations.csv)

개발셋 상위 11장이 Laplacian 값 합의 **32.93%**를 차지했다. 평균 정규화 뒤 본평가 **473/679장**의 Laplacian 계수가 ERank보다 낮았다. 상반된 사분위에 두 지표가 들어간 실제 이미지 그룹은 각각 18장과 16장이었다. 선명한 반복 경계나 낮은 대비는 특징의 의미적 다양성과 다른 신호를 낼 수 있다. 아래 도식은 개념 설명용이며 실제 벤치마크 사진이나 모델 입력을 사용하지 않았다.

![픽셀 변화와 특징 다양성의 차이를 설명하는 자체 제작 개념도](figures/complexity-disagreement-concept.png)

![개발셋과 본평가에서 복잡도 계수의 누적 분포](figures/complexity-ecdf.png)

[분포와 순위 불일치](docs/RESEARCH_REPORT_KO.md#complexity-findings) · [계수 산점도](figures/complexity-coefficient-scatter.png)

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

![방법별 K64 및 K128 Greedy 토큰과 Backfill 토큰의 평균 구성](figures/greedy-and-backfill.png)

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

단일 모델·고정 평가 부분집합, 작은 개발셋과 반복 사용, Laplacian 위주의 비대칭 탐색, 주석 기반 POPE 표본, 소수 이미지의 효율 계측이 해석 범위를 제한한다. 기존 ERank-Old K128에서 Backfill은 이미지의 67.75%에 발생했지만 예산 내 토큰 비율은 16.39%였으며 Tuned와 같은 대규모 보충은 관찰되지 않았다. 본 연구는 Backfill 규칙을 변경하지 않고 종료했으며, 보충 방식의 독립적 효과나 순수 Attention Top-K의 본평가 비교는 후속 연구로 남아 있다. Fixed-1은 복잡도만 고정한 조건이지 순위와 무관한 고정 임계값 비교가 아니다.

[전체 연구 보고서](docs/RESEARCH_REPORT_KO.md) · [가설별 근거와 반대 증거](docs/HYPOTHESIS_VERIFICATION.md)

## 8. 재현 방법과 참고 자료 (Reproducibility & References)

공개 자료로 집계 파일 무결성을 확인하고 성능 요약 및 개념 그림을 다시 그릴 수 있다. 합성 fixture로 선택·채점·Bootstrap 핵심 로직을 확인할 수 있으며, 기존 토큰 선택과 응답 평가를 다시 계산하려면 별도 확보한 캐시와 문항별 응답이 필요하다. 새 GPU 환경에서 전체 성능을 재현하는 코드와 데이터는 공개 범위에 포함되지 않는다.

[환경 설정 및 검증 명령](docs/REPRODUCE.md) · [공개 결과 파일 안내](results/README.md) · [원본 집계와 그림 SHA-256](results/ARCHIVED_SHA256.json)

- [AgilePruner — ICLR 2026 논문](https://openreview.net/forum?id=2NLkhPex1M) · [비교에 사용한 공식 구현](https://github.com/cvsp-lab/AgilePruner/tree/6829283ded10bdec58361512a32676c71bbd17d3)
- [TinyLLaVA 모델 체크포인트](https://huggingface.co/bczhou/tiny-llava-v1-hf/tree/70f28eb22f0265a8a41858f6aebc1928cedd53eb)
- [POPE 논문](https://arxiv.org/abs/2305.10355) · [GQA](https://cs.stanford.edu/people/dorarad/gqa/) · [TextVQA](https://textvqa.org/)
- [관련 연구 포트폴리오 — Sensitivity & Coverage](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage) · [제3자 고지](THIRD_PARTY_NOTICES.md)
