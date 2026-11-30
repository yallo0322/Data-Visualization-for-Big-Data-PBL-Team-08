# Data-Visualization-for-Big-Data-PBL-Team-08

This repository includes lab files and visualization projects for the Data Visualization for Big Data course

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yallo0322/Data-Visualization-for-Big-Data-PBL-Team-08/blob/main/notebooks/seoul_sales_structure_colab.ipynb)
[![Data](https://img.shields.io/badge/Data-서울%20열린데이터광장-A11E4B)](https://data.seoul.go.kr/dataList/OA-15572/S/1/datasetView.do)
[![Web Demo](https://img.shields.io/badge/Web%20Demo-열기-00AD9F)](https://soft-bonbon-b21a5e.netlify.app)

---

## 매출의 크기가 아닌 구성: 서울 상권의 시간대·고객층 매출 집중도와 다음 분기 폐업률

*Not How Much but How: Time-of-Day and Customer-Age Concentration of Sales and Next-Quarter Business Closure in Seoul's Commercial Districts*

서울시 상권분석서비스 공개 자료(2021–2025년)로 **매출이 어느 시간대와 어느 연령층에서 발생하는지**를 허핀달-허쉬만 지수(HHI)로 측정하고, 그 구조가 다음 분기 폐업률과 어떤 관계를 보이는지 분석한 코드입니다. 원본 ZIP을 넣고 실행하면 전처리, 변수 생성, 그림, 패널 분석, 결과 ZIP 생성까지 한 번에 끝납니다.

- **웹 시연:** https://soft-bonbon-b21a5e.netlify.app
- **연구진:** 민소윤, 정지효, 문지훈 (덕성여자대학교 데이터사이언스학과)
- **발표:** 2026 (사)ICT플랫폼학회 학술대회

## 주요 결과

| | 결과 |
|---|---|
| 표본 | 상권 1,496개 × 업종 63개 × 20개 분기, 270,963개 관측치 |
| 시간대 집중도 | 5분위별 다음 분기 폐업률이 중간 구간(2.83–2.86%)에서 가장 낮고 양 끝(3.08–3.24%)에서 높은 U자형 |
| 고정효과 회귀 | 5개 구조 지표 중 **고객층 집중도만 유의**: 1표준편차 증가 시 다음 분기 폐업률 +0.142%p (95% CI 0.075–0.209) |
| 해석 | 고객층이 원래 좁은 것이 아니라 **평소보다 좁아지는 것**이 위험 신호 |

![그림 1. 시간대 매출 집중도 5분위별 다음 분기 폐업률](figures/fig1_time_hhi_bins.png)

![그림 2. 상권×업종 및 분기 고정효과 패널 회귀 결과](figures/fig2_panel_coefficients.png)

## 폴더 구조

```
seoul-sales-structure/
├── README.md
├── requirements.txt
├── notebooks/
│   └── seoul_sales_structure_colab.ipynb   # 코랩에서 위에서부터 차례로 실행
├── src/
│   ├── seoul_all_in_one.py                 # 전체 분석 (전처리 → 그림 → 패널 분석 → 결과 ZIP)
│   ├── fig1_redesign.py                    # 논문용 그림 1 (시간대 집중도 구간별 폐업률)
│   └── fig2_redesign.py                    # 논문용 그림 2 (고정효과 계수 + 수치 표)
├── data/
│   └── README.md                           # 원본 데이터 내려받는 방법
├── results/
│   ├── README.md                           # 결과 파일 읽는 방법
│   ├── tables/                             # 분석 결과 표 (CSV)
│   └── figures/                            # 분석 그림 12종 (PNG)
├── demo/
│   ├── index.html                          # 인터랙티브 웹 시연 페이지
│   └── demo_qr.png                         # 웹 시연 QR 코드
└── figures/                                # README용 그림
```

## 웹 시연

브라우저에서 바로 열리는 인터랙티브 페이지입니다. 시간대·고객층 집중도별 폐업률을 직접 살펴보고, 계산기에서 값을 바꿔 볼 수 있습니다.

- 주소: https://soft-bonbon-b21a5e.netlify.app
- 파일: [`demo/index.html`](demo/index.html) (내려받아 더블클릭해도 열립니다. 그래프는 인터넷 연결이 필요합니다)

<img src="figures/demo_qr.png" width="180" alt="웹 시연 QR 코드">

## 분석 결과 파일

`results/`에는 논문에 쓴 최종 실행 결과가 들어 있습니다. 코드를 다시 실행하지 않아도 확인할 수 있습니다.

| 파일 | 내용 |
|---|---|
| `results/tables/panel_coefficients.csv` | 고정효과 회귀계수, 95% 신뢰구간, p값, FDR q값 (그림 2, 표 1) |
| `results/tables/03_hhi_bins_table.csv` | 시간대·고객층 집중도 5분위별 다음 분기 폐업률 (그림 1) |
| `results/tables/sample_flow.csv` | 표본이 줄어드는 단계별 관측치 수 |
| `results/tables/prediction_metrics.csv` | 예측 비교 결과 (MAE) |
| `results/tables/variable_dictionary.csv` | 변수 정의 |
| `results/tables/quality_log.csv` | 데이터 점검 기록 |
| `results/figures/` | 분석 그림 12종 |

## 데이터

원본 데이터는 용량 때문에 저장소에 넣지 않았습니다. 서울 열린데이터광장에서 아래 두 자료의 **2021–2025년 연도별 ZIP 10개**를 내려받으세요. 자세한 파일 목록은 [`data/README.md`](data/README.md)에 있습니다.

| 자료 | 링크 | 제공 |
|---|---|---|
| 서울시 상권분석서비스(추정매출-상권) | [OA-15572](https://data.seoul.go.kr/dataList/OA-15572/S/1/datasetView.do) | 서울신용보증재단 (매출은 신한카드 내국인 결제 기반 추정치) |
| 서울시 상권분석서비스(점포-상권) | [OA-15577](https://data.seoul.go.kr/dataList/OA-15577/S/1/datasetView.do) | 서울신용보증재단 |

두 자료 모두 공공누리 제1유형(출처표시)으로 공개되어 있습니다.

## 실행 방법

### 코랩 (추천)

1. `notebooks/seoul_sales_structure_colab.ipynb`를 코랩에서 엽니다. 위의 **Open in Colab** 배지를 누르면 바로 열립니다.
2. 위에서부터 셀을 차례로 실행합니다.
3. 전체 분석 셀에서 파일 선택창이 뜨면 원본 ZIP 10개를 한꺼번에 선택합니다.
4. 분석이 끝나면 결과 ZIP이 자동으로 내려받아집니다. 그림 1·2 셀은 논문용 그림을 다시 그린 뒤 `_v2.zip`을 내려받습니다.

### 내 컴퓨터

```bash
pip install -r requirements.txt

# 원본 ZIP 10개를 seoul_raw_zip/ 폴더에 넣은 뒤 저장소 최상위에서 실행
mkdir -p seoul_raw_zip
python src/seoul_all_in_one.py

# 논문용 그림 다시 그리기 (가장 최근 결과 폴더를 자동으로 찾음)
python src/fig1_redesign.py
python src/fig2_redesign.py
```

결과는 `seoul_structure_results_날짜_시간/` 폴더와 같은 이름의 ZIP으로 저장됩니다.

## 분석 흐름

1. **불러오기와 검사:** ZIP 안의 CSV를 인코딩(CP949·UTF-8)과 열 이름 차이를 맞춰 읽고, 결측·중복·이상값을 `quality_log.csv`에 기록
2. **결합:** 기준 분기, 상권 코드, 서비스 업종 코드로 추정매출과 점포 자료 결합 (매출 439,141행 전부 일치)
3. **표본:** 매출이 있고 점포 수 5개 이상인 상권×업종×분기
4. **변수 생성:** 현재 분기까지의 자료만으로 계산하고, 결과 변수는 바로 다음 분기 폐업률 (다음 분기 기록이 없는 행은 폐업으로 간주하지 않고 제외)
5. **기술 분석:** 시간대 집중도 5분위별 폐업률과 상권 단위 부트스트랩 95% 신뢰구간 (400회)
6. **패널 분석:** 상권×업종 고정효과 + 분기 고정효과, 상권 단위 군집 표준오차 (`linearmodels.PanelOLS`), 거짓발견률 보정
7. **예측 비교:** 매출 규모만 쓴 모형과 구조 변수를 더한 모형의 두 분기 뒤 폐업률 예측 오차 비교
8. **저장:** 그림(650dpi PNG + PDF), 표(CSV), 실행 코드, 코랩 노트북을 결과 ZIP으로 묶음

## 주요 변수

| 변수 | 정의 |
|---|---|
| 다음 분기 폐업률 | t+1분기에 관측된 원자료 폐업률(%) |
| 시간대 집중도 | 6개 시간대(00–06, 06–11, 11–14, 14–17, 17–21, 21–24시) 매출 비중의 HHI = Σ sₖ² |
| 고객층 집중도 | 6개 연령대(10대–60대 이상) 매출 비중의 HHI |
| 매출 변동성 | 최근 연속 4개 분기 매출의 변동계수 |
| 과열 신호 | 전년 동기 대비 점포 수 증가율에서 매출 증가율을 뺀 값(%p) |
| 시간 구조 변화 | 전 분기 대비 시간대 매출 비중 분포의 젠슨-섀넌 발산 |

## 주요 설정 (`src/seoul_all_in_one.py` 맨 위)

| 설정 | 기본값 | 설명 |
|---|---|---|
| `MIN_STORES` | 5 | 점포 수가 이보다 적은 칸은 제외 |
| `BOOTSTRAPS` | 400 | 신뢰구간 계산용 부트스트랩 반복 횟수 |
| `PREDICTION_HORIZON` | 2 | 예측 비교에서 몇 분기 뒤 폐업률을 맞힐지 |
| `FOCUS_INDUSTRY` | `""` | 업종 이름 일부(예: `"커피"`)를 적으면 그 업종만 분석 |
| `SAVE_BIG_DATA` | `False` | 결합된 분석용 원자료 사본을 결과 ZIP에 넣을지 여부 (넣으면 오래 걸림) |
| `DPI` | 650 | 그림 해상도 |

## 해석할 때 주의할 점

- 상권×업종 단위로 집계된 자료이므로 결과를 개별 점포의 생존 확률로 해석할 수 없습니다.
- 매출은 한 카드사의 내국인 결제 기반 추정치로, 현금 결제와 외국인 소비가 빠져 있습니다.
- 관측 자료에서 얻은 조건부 관계이며 인과효과가 아닙니다.
- 구조 변수를 더해도 예측 오차 개선은 작습니다(평균절대오차 4.041%p → 4.027%p). 예측 도구보다는 보조 신호로 보는 것이 적절합니다.
- 그림 1은 업종을 통제하지 않은 평균입니다.

## 데이터 출처 표시

서울특별시, 서울시 상권분석서비스(추정매출-상권)·(점포-상권), 서울 열린데이터광장, 공공누리 제1유형.

## 인용

민소윤, 정지효, 문지훈 (2026). 서울 상권의 매출 집중도와 다음 분기 폐업률의 관계: 패널 고정효과 기반 실증분석. (사)ICT플랫폼학회 학술대회.
