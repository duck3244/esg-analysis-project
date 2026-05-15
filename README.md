# ESG Analysis Project

**AI 기반 ESG (Environment · Social · Governance) 데이터 분석 풀스택 애플리케이션**

LSTM 시계열 모델로 ESG 점수를 예측하고, 한국어 로컬 LLM(KoGPT2)으로 ESG 보고서를
정성 분석합니다. FastAPI 백엔드와 React SPA 프론트엔드로 구성된 단일 사용자 MVP입니다.

![ESG Analysis Project Demo](./demo.png)

---

## ✨ 주요 특징

- 🤖 **LSTM 시계열 예측** — 6개 피처 기반 ESG 점수 예측, 회사 단위/시간 단위 분할 지원
- 🆓 **로컬 LLM 분석** — API 키 없이 KoGPT2로 한국어 보고서 분석 + 키워드 baseline fallback
- ⚡ **RTX 4060 최적화** — 혼합 정밀도(AMP), gradient clipping, ReduceLROnPlateau
- 📊 **누수 없는 전처리** — `StandardScaler` 를 train 에만 fit, 첫 `MAX_LAG` 행 제거로 미래 누수 차단
- 🖥️ **웹 UI** — 업로드 → 전처리 → 학습(SSE 실시간 로그) → 예측 → LLM 분석 → 리포트 한 흐름
- 🧪 **이중 메트릭** — 표준화 공간 + 원본 ESG 스케일 모두 보고 (MSE/RMSE/MAE/R²/MAPE)

---

## 🚀 빠른 시작

### 사전 요구사항
- Python 3.10 (CUDA 12.1 빌드 PyTorch 권장)
- Node.js 18+ / `pnpm`(권장) 또는 `npm`
- (선택) NVIDIA GPU + CUDA 12.1 — CPU 에서도 동작

### 1. Backend 설치 & 실행

```bash
cd backend

# 가상환경
python3 -m venv venv
source venv/bin/activate

# 의존성 (CUDA 12.1 빌드 PyTorch 포함)
pip install -r requirements.txt

# 서버 기동 (개발)
uvicorn app.main:app --reload --port 8000
```

→ FastAPI 가 `http://127.0.0.1:8000` 에서 기동, OpenAPI 문서는 `/docs`.

### 2. Frontend 설치 & 실행

```bash
cd frontend
pnpm install        # 또는 npm install
pnpm dev            # Vite 개발 서버 → http://localhost:5173
```

Vite 가 `/api` 요청을 `127.0.0.1:8000` 으로 프록시합니다 (`vite.config.ts`).

### 3. 사용 흐름

1. **Data** 페이지에서 `esg_timeseries.csv` 업로드 → `Preprocess` 클릭
2. **Train** 페이지에서 `Start training` → SSE 로그 + Loss 차트 실시간 확인
3. **Predict** 페이지에서 `Run on test set` → 메트릭/산점도 확인
4. **LLM Analyze** 페이지에서 보고서 텍스트 입력 → E/S/G 점수
5. **Reports** 페이지에서 마크다운 리포트 + PNG 플롯 (CLI 로 `evaluator.py` 1회 실행 필요)

### 합성 데이터로 바로 시작하기

```bash
cd backend
python src/data_collection/collector.py   # data/raw/esg_timeseries.csv 생성
python preprocess.py                       # 전처리 + scaler 학습
python train.py                            # LSTM 학습
python src/evaluation/evaluator.py         # 리포트 + 플롯 생성
```

---

## 📂 프로젝트 구조

```
esg-analysis-project/
├── backend/
│   ├── app/                       # FastAPI 웹 레이어
│   │   ├── main.py                # entry, lifespan, CORS, router 등록
│   │   ├── paths.py               # BACKEND_DIR 기준 경로 상수
│   │   ├── api/                   # data · train · predict · llm · eval · health
│   │   └── services/              # job_store · trainer · predictor · llm_service
│   ├── src/
│   │   ├── data_collection/       # ESGDataCollector (yfinance / 합성)
│   │   ├── modeling/              # LLMESGAnalyzer (KoGPT2)
│   │   └── evaluation/            # ESGEvaluator (메트릭/플롯/리포트)
│   ├── config/                    # config.yaml, config_rtx4060.yaml
│   ├── data/{raw,processed}/      # CSV
│   ├── models/                    # lstm_esg_best.pth, scaler.pkl, scaler_columns.pkl
│   ├── outputs/{reports,visualizations}/
│   ├── preprocess.py              # ⭐ 전처리 (lag/rolling + StandardScaler)
│   ├── train.py                   # ⭐ LSTM 학습 (config 주도)
│   └── requirements.txt
├── frontend/                      # React 18 + TS + Vite + TanStack Query + Tailwind
│   └── src/
│       ├── App.tsx, main.tsx
│       ├── pages/                 # Dashboard · Data · Train · Predict · LLMAnalyze · Reports
│       ├── components/            # Layout · LogStream(SSE) · LossChart · MetricsCard
│       └── api/                   # axios client + endpoint 래퍼 + 타입 정의
└── docs/
    ├── architecture.md            # 레이어드 아키텍처 / 데이터 흐름 / 상태·동시성
    └── uml.md                     # Mermaid: Component / Class / Sequence / State
```

---

## 🌐 API 요약

| Method · Path                  | 설명                                     |
|--------------------------------|------------------------------------------|
| `GET  /api/health`             | 헬스체크 + `model_loaded` + 디바이스 정보   |
| `POST /api/data/upload`        | CSV 업로드(`esg_timeseries.csv`)         |
| `POST /api/data/preprocess`    | `preprocess.py` 서브프로세스 실행         |
| `GET  /api/data/summary`       | raw / train / val / test 행수·컬럼 메타  |
| `POST /api/train/start`        | 학습 잡 생성 → `{job_id}`                |
| `GET  /api/train/{id}/status`  | 잡 상태 + 최신 `last_metric`             |
| `GET  /api/train/{id}/logs`    | SSE 로 실시간 로그 스트리밍                |
| `POST /api/predict/test`       | 테스트셋 추론 + 메트릭(표준화/원본)        |
| `POST /api/predict/reload`     | 모델 체크포인트 강제 재로드                |
| `POST /api/llm/analyze`        | `{company_name, report_text}` → E/S/G 점수 |
| `GET  /api/eval/report`        | `outputs/reports/evaluation_report.md`   |
| `GET  /api/eval/plot/{name}`   | `predictions` / `error_distribution` PNG |

대화형 스펙: `http://127.0.0.1:8000/docs` (Swagger UI).

---

## ⚙️ 설정

설정 우선순위: `backend/config/config_rtx4060.yaml` → `backend/config/config.yaml`

```yaml
data:
  split_strategy: "company"   # 또는 "time" — 회사 분할 vs 시간 분할
  split_ratios: [0.7, 0.15, 0.15]

lstm:
  hidden_size: 128
  num_layers: 2
  dropout: 0.2
  sequence_length: 30
  batch_size: 32
  epochs: 100
  learning_rate: 0.001
  # 확장 옵션
  mixed_precision: true       # CUDA + AMP
  gradient_clip: 1.0
  num_workers: 4
  pin_memory: true

system:
  seed: 42
  deterministic: false
  benchmark: true
```

---

## 📈 성능 기준값 (RTX 4060 8GB · 합성 데이터)

| 작업          | 소요 시간   | GPU 메모리 | 비고                        |
|---------------|-------------|------------|------------------------------|
| 데이터 생성    | ~30초       | -          | 3,650 records (10 cos × 365) |
| 전처리         | ~1분        | -          | scaler.pkl 저장               |
| LSTM 학습      | 10–15분     | 2–3GB      | best val loss 0.3–1.0        |
| LLM 콜드스타트 | 5–10초      | ~0.5GB     | KoGPT2 첫 호출 시 1회         |
| LLM 추론       | <2초        | ~0.5GB     | 이후 캐시된 인스턴스 재사용    |

---

## 🧠 모델 아티팩트

`models/lstm_esg_best.pth` 에는 학습/추론 재현에 필요한 모든 정보가 함께 저장됩니다.

- `model_state_dict`, `optimizer_state_dict`
- `model_config` (input/hidden/num_layers/dropout)
- `feature_columns`, `target_column`, `sequence_length`
- 최고 epoch 의 `train_loss`, `val_loss`

`models/scaler.pkl` + `models/scaler_columns.pkl` 로 표준화 ↔ 원본 ESG 스케일 변환을
정확히 복원합니다.

---

## 🔧 문제 해결

| 증상                            | 원인 / 해결                                                       |
|---------------------------------|--------------------------------------------------------------------|
| `Validation sequences: 0`        | `python preprocess.py` 미실행 또는 `sequence_length` 가 너무 큼     |
| Loss 가 비정상적으로 큼          | `models/scaler.pkl` 누락 — `preprocess.py` 재실행                   |
| Dashboard 의 Model 상태가 `idle` | 학습 미실행. Train 페이지에서 학습 후 자동 reload 또는 `/predict/reload` |
| `/eval/report` 404               | `python src/evaluation/evaluator.py` 1회 실행 필요                  |
| GPU OOM                          | `config/*.yaml` 의 `lstm.batch_size` 축소                          |
| CORS 오류                        | 프론트가 5173 이 아닌 포트면 `app/main.py` 의 `allow_origins` 수정  |

---

## 📚 추가 문서

- [`docs/architecture.md`](docs/architecture.md) — 레이어드 아키텍처, 데이터 흐름, 동시성/상태 모델, 확장 포인트
- [`docs/uml.md`](docs/uml.md) — Mermaid 다이어그램 (Component · Class · Sequence · State)

---

## 🛠️ 기술 스택

**Backend** — FastAPI · Pydantic · Uvicorn · sse-starlette · PyTorch · Transformers
(KoGPT2) · scikit-learn · pandas · joblib · matplotlib · seaborn

**Frontend** — React 18 · TypeScript · Vite · TanStack Query v5 · React Router v7 ·
axios · recharts · Tailwind CSS · zustand

---

## 📝 라이선스

본 저장소의 `LICENSE` 파일 참조.
