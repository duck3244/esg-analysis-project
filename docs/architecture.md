# ESG Analysis Project — Architecture

## 1. 개요

본 프로젝트는 **AI 기반 ESG(Environment / Social / Governance) 데이터 분석 시스템**으로,
시계열 ESG 점수를 예측하는 **LSTM 모델**과 한국어 ESG 보고서를 정성 분석하는
**로컬 LLM(KoGPT2)** 을 단일 웹 애플리케이션으로 통합합니다.

- **Backend** — FastAPI + PyTorch (CUDA, RTX 4060 최적화)
- **Frontend** — React 18 + TypeScript + Vite + TanStack Query + Tailwind
- **Communication** — REST(JSON) + SSE(학습 로그 스트리밍)
- **Deployment** — 단일 사용자(MVP). Vite dev 서버가 `/api`를 FastAPI(8000)로 프록시

---

## 2. 최상위 디렉터리 구조

```
esg-analysis-project/
├── backend/                      # FastAPI 서버 + ML 파이프라인
│   ├── app/                      # 웹 레이어 (FastAPI)
│   │   ├── main.py               # FastAPI entry, lifespan, CORS, router 등록
│   │   ├── paths.py              # 백엔드 기준 경로 상수
│   │   ├── api/                  # HTTP 라우터 (data, train, predict, llm, eval, health)
│   │   ├── services/             # 도메인 서비스 (job_store, trainer, predictor, llm_service)
│   │   └── schemas/              # (예약) Pydantic 모델
│   ├── src/                      # ML 모듈 (CLI에서도 단독 사용 가능)
│   │   ├── data_collection/      # ESGDataCollector — yfinance / 합성 데이터
│   │   ├── modeling/             # LLMESGAnalyzer — KoGPT2 기반 정성 분석
│   │   └── evaluation/           # ESGEvaluator — 메트릭/시각화/리포트
│   ├── config/                   # config.yaml, config_rtx4060.yaml
│   ├── data/{raw,processed}/     # 원본 CSV, 학습/검증/테스트 분할
│   ├── models/                   # lstm_esg_best.pth, scaler.pkl, scaler_columns.pkl
│   ├── outputs/{reports,visualizations}/  # 평가 리포트(MD), PNG 플롯
│   ├── preprocess.py             # 결측치/래그/롤링 + StandardScaler 학습
│   └── train.py                  # LSTM 학습 스크립트(엔트리포인트)
├── frontend/                     # React SPA
│   └── src/
│       ├── App.tsx, main.tsx
│       ├── pages/                # Dashboard / Data / Train / Predict / LLMAnalyze / Reports
│       ├── components/           # Layout, MetricsCard, LossChart, LogStream
│       └── api/                  # axios client + REST endpoints + 타입 정의
└── docs/                         # 본 문서 (architecture.md, uml.md)
```

---

## 3. 레이어드 아키텍처 (Backend)

백엔드는 **3개 레이어**로 분리되며, 각 레이어는 위에서 아래로만 의존합니다.

```
┌──────────────────────────────────────────────────────────────────┐
│  API Layer (app/api/*.py)                                        │
│   • FastAPI 라우터, 요청 검증(Pydantic), HTTP 상태 코드 매핑      │
│   • data / train / predict / llm / eval / health                 │
└───────────────────────┬──────────────────────────────────────────┘
                        │ 함수 호출
                        ▼
┌──────────────────────────────────────────────────────────────────┐
│  Service Layer (app/services/*.py)                               │
│   • job_store     — 인메모리 학습 잡 상태 (TrainJob, Queue)       │
│   • trainer       — subprocess(train.py) 실행 + 로그 캡처         │
│   • predictor     — LSTM 체크포인트 싱글톤 + 테스트셋 예측        │
│   • llm_service   — KoGPT2 지연 로딩(lazy singleton)              │
└───────────────────────┬──────────────────────────────────────────┘
                        │ import / subprocess
                        ▼
┌──────────────────────────────────────────────────────────────────┐
│  ML / Data Layer (backend/src/, train.py, preprocess.py)         │
│   • ESGDataCollector  — 데이터 수집/합성                          │
│   • preprocess_esg_data — feature engineering + scaling          │
│   • LSTM_ESG, ESGDataset, prepare_sequences — 학습/예측 코어      │
│   • LLMESGAnalyzer    — KoGPT2 + keyword baseline                │
│   • ESGEvaluator      — 메트릭/플롯/리포트                        │
└──────────────────────────────────────────────────────────────────┘
```

### 의존성 규칙
- `app/api` 는 `app/services` 만 호출하고 `src/` 또는 `train.py` 를 직접 import 하지 않습니다.
- `app/services/predictor` 는 `train.py` 의 `LSTM_ESG / ESGDataset / prepare_sequences` 를
  재사용해 학습/추론 코드 중복을 막습니다.
- `app/services/trainer` 는 `train.py` 를 **subprocess** 로 실행해 GPU 메모리 누수와
  CLI/웹 동작 차이를 동시에 해결합니다.

---

## 4. Frontend 아키텍처

SPA(Single Page App) 구조이며, **상태 관리 = TanStack Query** 가 기본축입니다.

```
┌────────────────────────────────────────────────────────────────┐
│  main.tsx                                                      │
│   QueryClientProvider ── BrowserRouter ── <App />              │
└──────────────────────┬─────────────────────────────────────────┘
                       ▼
┌────────────────────────────────────────────────────────────────┐
│  App.tsx — react-router-dom v7 라우트 정의                      │
│   /          Dashboard                                         │
│   /data      Data         (CSV upload, preprocess 실행)         │
│   /train     Train        (학습 시작, SSE 로그, Loss 차트)       │
│   /predict   Predict      (테스트셋 메트릭/산점도)               │
│   /llm       LLMAnalyze   (보고서 텍스트 → ESG 점수)             │
│   /reports   Reports      (마크다운 리포트 + PNG)                │
└──────────────────────┬─────────────────────────────────────────┘
                       ▼
┌────────────────────────────────────────────────────────────────┐
│  components/Layout.tsx — 사이드 네비 + 백엔드 헬스 표시          │
│  components/LogStream.tsx — EventSource(SSE) 구독, 자동 스크롤   │
│  components/LossChart.tsx — recharts LineChart(train/val loss)  │
│  components/MetricsCard.tsx — 단일 메트릭 카드                   │
└──────────────────────┬─────────────────────────────────────────┘
                       ▼
┌────────────────────────────────────────────────────────────────┐
│  api/client.ts — axios 인스턴스 (baseURL=/api, timeout=60s)      │
│  api/endpoints.ts — 백엔드 API 1:1 래퍼                          │
│  api/types.ts — 손으로 작성한 응답 타입 정의                      │
└────────────────────────────────────────────────────────────────┘
```

### 데이터 페칭 패턴
- **단발 호출 / mutate** : `useMutation` (예: 업로드, 전처리, 학습 시작, 예측)
- **주기 갱신** : `useQuery` + `refetchInterval` (예: `/health` 10초, 학습 상태 1초)
- **로그 스트리밍** : `EventSource` 직접 사용. SSE 이벤트는 `log` / `done` / `ping`.

---

## 5. 핵심 도메인 흐름

### 5.1 데이터 → 모델 학습 흐름

```
[User]
  │ 1. CSV 업로드 (Data 페이지)
  ▼
POST /api/data/upload ──► data/raw/esg_timeseries.csv 저장
  │
  │ 2. Preprocess 클릭
  ▼
POST /api/data/preprocess ─ subprocess ─► preprocess.py
                                          ├─ lag(1,3,7), rolling(3,7) feature 생성
                                          ├─ split (company | time)
                                          ├─ StandardScaler.fit(train만)
                                          └─ models/scaler.pkl, scaler_columns.pkl
                                            data/processed/{train,val,test}_data.csv
  │
  │ 3. Train 시작 (Train 페이지)
  ▼
POST /api/train/start ──► trainer.start()
                          ├─ job_store.create() → TrainJob(uuid)
                          ├─ thread: subprocess(train.py)
                          │            └─ stdout → job.push_line(line)
                          │                          └─ "Epoch [N/M] train=.. val=.." 파싱
                          └─ 완료 시 predictor.reload()  ← 새 가중치 반영
  │
  ▼  (병렬)
GET /api/train/{id}/logs (SSE) ──► EventSource로 실시간 라인 스트리밍
GET /api/train/{id}/status (poll 1s) ──► last_metric → LossChart 갱신
```

### 5.2 추론 흐름

```
POST /api/predict/test
  └─ predictor.predict_test()
       ├─ test_csv 로드
       ├─ prepare_sequences(...) — LSTM 입력용 (B, L, F) 텐서
       ├─ model(sequences) ──► standardized 예측
       ├─ inverse_transform via saved scaler ──► 원본 ESG 점수 스케일
       └─ {metrics_standardized, metrics_original, samples(<=200)}
                                                       ▲
                                                       │ recharts ScatterChart
                                          [Predict.tsx] 산점도 (actual vs predicted)
```

### 5.3 LLM 분석 흐름

```
POST /api/llm/analyze {company_name, report_text}
  └─ llm_service.get()       ← 첫 호출에서 KoGPT2 lazy load (~5–10s)
       └─ LLMESGAnalyzer.analyze_report(...)
            ├─ KoGPT2 generate(prompt)
            ├─ 키워드 기반 baseline 점수 (E/S/G)
            ├─ "N점" 패턴이 3개 이상이면 그 값을 우선 적용
            └─ {environment, social, governance, total_esg, analysis}
```

> ✅ **Robustness**: KoGPT2 출력이 깨져도 키워드 baseline 으로 항상 점수 반환.

### 5.4 평가/리포트 흐름

```
$ python src/evaluation/evaluator.py   (CLI 만 — 현재 API 트리거 없음)
   └─ outputs/reports/evaluation_report.md
   └─ outputs/visualizations/{predictions.png, error_distribution.png}

[Reports 페이지]
  GET /api/eval/report          → markdown 텍스트
  GET /api/eval/plot/{name}     → PNG 파일 (predictions | error_distribution)
```

---

## 6. 상태 관리 & 동시성

| 상태                | 위치                         | 수명                     |
|---------------------|------------------------------|--------------------------|
| LSTM 모델 + scaler   | `predictor._state` (싱글톤)  | 프로세스 수명             |
| KoGPT2              | `llm_service._INSTANCE`      | 프로세스 수명 (지연 로딩)  |
| Train job 메타데이터 | `job_store._JOBS`            | 프로세스 수명 (In-Memory) |
| 로그 라인           | `TrainJob.lines` (cap 5000)  | 잡 수명                   |
| 로그 큐(SSE 소비용)  | `TrainJob.log_queue`         | 잡 수명, SENTINEL 로 종료 |

- **스레딩**: `trainer.run` 은 데몬 스레드. `job_store` 는 `_LOCK` 으로 dict 보호.
- **lazy + double-checked locking**: `llm_service.get()` 첫 호출 비용을 lock 으로 직렬화.
- **재현성**: `train.py` 는 config 의 `system.seed / deterministic / benchmark` 적용.
- **혼합 정밀도**: `lstm.mixed_precision = true` 일 때 `torch.amp.autocast + GradScaler` 사용.

---

## 7. 설정 & 경로

- 설정 우선순위: `config/config_rtx4060.yaml` → `config/config.yaml`
- 경로 상수는 `app/paths.py` 의 `BACKEND_DIR` 기준 — uvicorn 실행 위치와 무관.
- 모델 아티팩트: `models/lstm_esg_best.pth` 에 다음을 함께 저장
  - `model_state_dict, model_config(input/hidden/num_layers/dropout)`
  - `feature_columns, target_column, sequence_length`
  - 학습 시점 `train_loss, val_loss, epoch, optimizer_state_dict`

---

## 8. 보안 / 운영 메모

- **CORS** 는 `http://localhost:5173` 만 허용 (Vite 개발 서버 전용).
- **인증/인가 없음** — MVP, 단일 사용자 기준.
- **API 키 불필요** — KoGPT2 로컬 모델이 기본. OpenAI/Anthropic 경로는 fallback.
- **파일 업로드** 는 `.csv` 만 허용 (확장자 화이트리스트, 크기 제한 없음 — 추후 보강 필요).
- **subprocess 사용**: `data/preprocess`, `train/start` 가 Python 인터프리터(`sys.executable`)
  로 같은 venv 의 스크립트를 실행. 사용자 입력은 인자로 전달하지 않음 → 명령어 주입 위험 낮음.

---

## 9. 확장 포인트

| 영역             | 현재                        | 확장 방향                              |
|------------------|----------------------------|----------------------------------------|
| 잡 영속성        | In-memory dict             | Redis/SQLite 로 영속 + 다중 사용자       |
| 인증             | 없음                       | OAuth/JWT, 미들웨어                     |
| LLM              | KoGPT2(0.5B) 로컬          | Llama-3 / Qwen 등 + LoRA fine-tune      |
| 데이터 소스       | yfinance + 합성             | DART, Bloomberg ESG, 사내 DB             |
| 평가 트리거       | CLI                        | `/api/eval/run` 엔드포인트              |
| 타입 동기화       | 손으로 작성한 `types.ts`   | `openapi-typescript` 로 자동 생성       |
| 배포             | dev 서버 2개 (5173 + 8000) | 단일 컨테이너(빌드된 SPA + FastAPI)      |
