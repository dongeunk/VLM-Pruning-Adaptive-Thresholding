# 공개 결과 파일

## 후속 실험

문서에서는 ERank, AttEntropy, Laplacian으로 줄여 쓴다. 원본 CSV와 검증 코드에서는 평균 정규화를 뜻하는 기존 식별자 접미사 `-Mean`을 유지했다.

원래 전달된 집계 CSV는 파일명만 정리해 보관했다. 다음 세 폴더의 CSV는 [별도 SHA-256 목록](FOLLOWUP_SHA256.json)으로 검증한다. 이 목록은 공개 시점의 파일 무결성을 확인하며 실험 PC의 전체 원장 해시와 구분한다.

| 자료 | 포함 범위 | 정밀도 |
| --- | --- | --- |
| [초기 정규화](normalization/initial-trim-performance.csv) · [개발 순위](normalization/development-ranking-64.csv) | 개발셋과 본평가 구분, 확장 순위는 개발셋만 사용 | 제공 CSV 원본 |
| [K64](normalization/ranking-k64.csv) · [K128](normalization/ranking-k128.csv) | Grid84와 Grid120의 중복 제거 후 예산별 192행 | 제공 CSV 원본 |
| [성능 및 기준선](normalization/grid120-performance-all.csv) · [Fixed-1과 일치도](normalization/fixed1-comparison.csv) · [선택 경로](normalization/selection-mechanism.csv) | Grid120 연구의 집계. 선택·일치도는 각각 120개 × 두 예산 | 제공 CSV 원본 |
| [같은 상·하한 전체 성능표](matched-grid30/README.md) · [원본 6개](matched-grid30/README.md#files) | 4개 방법 × 30개 조건, 예산별·평균 순위, 핵심 4개 조건, 방법별 승패, 신뢰구간 | 제공 CSV 원본 |
| [기존 30개 조건 요약](normalization/matched-summary.csv) | 기존 보고서의 반올림 수치 보존. Laplacian 평균은 원본 재계산 시 95.218% | 결과 보고서 요약 |
| [Fixed 25개](alpha-sweep/fixed-expanded.csv) · [다섯 방법 α별 점수](alpha-sweep/performance.csv) | α별 Full 대비 평균 상대 성능(%) | 보고서의 소수 셋째 자리 |
| [α=0.0125](alpha-sweep/selection-at-0125.csv) · [보충 전략](alpha-sweep/backfill-strategy.csv) | 전체 이미지와 보충 발생 조건의 모집단이 다름 | 보고서 표시 정밀도 |
| [정책 비교](alpha-sweep/policies.csv) | 사후 결과 10행, 교차검증 10행. oof의 α는 Fold 0~4 순서로 / 구분 | 보고서의 점수 세 자리, α 실제 단위 |

상위 제외율은 개발셋 통계에만 적용했다. 순위표에서 빈 상한은 제한 없음이다. 원본의 mean_relative는 % 단위이고 delta 열은 %p다. 같은 조건의 결과가 보고서 간 마지막 자릿수에서 다르면 원본 CSV를 우선한다. 평균과 차이는 반올림 전 값으로 계산한 보고서 수치와 표시된 점수로 다시 계산한 값이 다를 수 있다.

계수 상한 단독 실험과 Shuffled의 신뢰구간은 각각 [정규화](../docs/NORMALIZATION_ANALYSIS.md)와 [대조군](../docs/FIXED_AND_SHUFFLED.md) 문서에 보고서 수치로 수록했다. [검증과 그림 재생성](../docs/REPRODUCE.md)

## 초기 연구 보관 자료

이 폴더는 기존 연구의 집계 CSV를 원본 정밀도로 제공한다. [ARCHIVED_SHA256.json](ARCHIVED_SHA256.json)의 경로는 저장소 루트 기준이며, 검증된 집계와 원래 그림의 복사본 해시다. 문서에는 비교에 필요한 표시 자릿수를 사용한다. 주요 비교에서 제외한 보조 정규화 조건(Old 계열)도 원본 CSV와 보관 그림에 유지했다. 새 주요 비교 전용 그림은 [성능](../figures/main-relative-performance-primary.png) 및 [Greedy/Backfill](../figures/greedy-and-backfill-primary.png)이며, [이전 성능 그림](../figures/main-relative-performance.png)·[이전 Backfill 그림](../figures/greedy-and-backfill.png)은 해시 검증용 보관본이다. 비공개 캐시와 응답 원장은 포함되지 않는다.

| 내용 | 파일 |
| --- | --- |
| 본평가 및 개발셋 전체 성능 | [main-and-development-performance.csv](main-and-development-performance.csv) |
| 65개 조합의 두 예산 공동 집계 | [development-65-joint-grid.csv](development-65-joint-grid.csv) |
| 각 개발 설정의 벤치마크 성능 | [development-grid-benchmark-performance.csv](development-grid-benchmark-performance.csv) |
| 주 지표·Fixed·정규화 비교의 보정 구간 | [mean-normalization-bootstrap.csv](mean-normalization-bootstrap.csv) |
| Old·Tuned·확장 grid의 구간 | [old](old-normalization-bootstrap.csv) · [Tuned](tuned-bootstrap.csv) · [확장](extended-grid-bootstrap.csv) |
| 예산 상호작용 | [Default](default-budget-interaction-bootstrap.csv) · [Tuned](tuned-budget-interaction-bootstrap.csv) |
| 복잡도 분포, 코호트 이동과 지표 상관 | [분포](complexity-distribution.csv) · [이동](complexity-cohort-shift.csv) · [상관](complexity-correlations.csv) |
| 특징 및 공간 다양성 | [요약](feature-spatial-summary.csv) · [paired 비교](feature-spatial-paired-bootstrap.csv) |
| 예산·임계값·Backfill | [예산별 요약](backfill-summary.csv) · [K64→K128](backfill-by-budget.csv) · [동일 High](matched-threshold-summary.csv) |
| 선택 일치 및 기존 응답 재사용 범위 | [토큰 overlap](matched-threshold-overlap.csv) · [overlap 변화](matched-threshold-overlap-change.csv) · [입력 일치](matched-threshold-reuse-summary.csv) |
| POPE 오류 | [혼동행렬](pope-confusion.csv) · [오류 전환](pope-error-transitions.csv) · [Bootstrap](pope-bootstrap.csv) |
| 독립 추론 지연 | [기존 정규화·평균 정규화·고정 계수](latency-old-mean-fixed.csv) · [Tuned 및 비교군](latency-tuned-and-baselines.csv) |

이 파일은 기존 연구의 결과를 담는다. 저장소 준비 단계에서 새로운 모델 추론, 정확도 평가, 하이퍼파라미터 탐색은 수행하지 않았다.
