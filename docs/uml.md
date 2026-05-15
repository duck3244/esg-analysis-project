# ESG Analysis Project — UML Diagrams

본 문서는 시스템을 4가지 관점(Component / Class / Sequence / State)에서
[Mermaid](https://mermaid.js.org/) 문법으로 시각화합니다. GitHub/IDE 마크다운
프리뷰에서 그대로 렌더링됩니다.

---

## 1. Component Diagram — 시스템 전체 구성

```mermaid
flowchart LR
    subgraph Browser["Browser (User)"]
        UI["React SPA<br/>Vite dev :5173"]
    end

    subgraph FE["Frontend"]
        Pages["pages/<br/>Dashboard, Data, Train,<br/>Predict, LLMAnalyze, Reports"]
        Comp["components/<br/>Layout · LogStream · LossChart · MetricsCard"]
        APIc["api/<br/>client.ts · endpoints.ts · types.ts"]
        RQ["TanStack Query<br/>(useQuery / useMutation)"]
    end

    subgraph BE["Backend — FastAPI :8000"]
        Routers["app/api<br/>health · data · train · predict · llm · eval"]
        subgraph Services["app/services"]
            JS[(job_store<br/>In-memory)]
            Trainer["trainer<br/>subprocess + thread"]
            Predictor["predictor<br/>LSTM singleton"]
            LLMSvc["llm_service<br/>KoGPT2 lazy singleton"]
        end
        subgraph ML["ML / Data Layer"]
            Preproc["preprocess.py"]
            Train["train.py<br/>(LSTM_ESG, prepare_sequences)"]
            Collector["src/data_collection<br/>ESGDataCollector"]
            Analyzer["src/modeling<br/>LLMESGAnalyzer"]
            Eval["src/evaluation<br/>ESGEvaluator"]
        end
    end

    subgraph Storage["File System (backend/)"]
        Raw[("data/raw/<br/>esg_timeseries.csv")]
        Proc[("data/processed/<br/>train · val · test")]
        Models[("models/<br/>lstm_esg_best.pth<br/>scaler.pkl, scaler_columns.pkl")]
        Outputs[("outputs/<br/>reports/*.md<br/>visualizations/*.png")]
    end

    UI --> Pages
    Pages --> Comp
    Pages --> RQ
    RQ --> APIc
    APIc -- "/api/* (REST + SSE)" --> Routers

    Routers --> JS
    Routers --> Trainer
    Routers --> Predictor
    Routers --> LLMSvc

    Trainer -. spawns .-> Train
    Predictor -- "load_state_dict" --> Models
    Predictor -- "read" --> Proc
    Preproc -- "writes" --> Proc
    Preproc -- "fit + dump scaler" --> Models
    Train -- "save best ckpt" --> Models
    Collector -- "writes" --> Raw
    LLMSvc --> Analyzer
    Eval -- "writes" --> Outputs
    Routers -- "read MD / PNG" --> Outputs
```

---

## 2. Class Diagram — 핵심 도메인

```mermaid
classDiagram
    direction TB

    %% ===== ML core (train.py) =====
    class LSTM_ESG {
        +int input_size
        +int hidden_size
        +int num_layers
        +float dropout
        +nn.LSTM lstm
        +nn.Linear fc1
        +nn.Linear fc2
        +forward(x) Tensor
    }
    class ESGDataset {
        +Tensor sequences
        +Tensor targets
        +__len__() int
        +__getitem__(idx) Tuple
    }
    class prepare_sequences {
        <<function>>
        +df, features, target, L → (X, y)
    }

    %% ===== Service Layer =====
    class TrainJob {
        +str id
        +str status
        +datetime started_at
        +datetime finished_at
        +int return_code
        +str error
        +Popen proc
        +list lines
        +Queue log_queue
        +dict last_metric
        +push_line(line)
        +close()
        -_extract_metric(line)
    }
    class job_store {
        <<module>>
        -dict _JOBS
        -Lock _LOCK
        +create() TrainJob
        +get(id) TrainJob
        +list_ids() list
        +SENTINEL
    }
    class trainer {
        <<module>>
        +start() str
    }
    class predictor {
        <<module>>
        -_State _state
        +try_load() bool
        +reload() bool
        +is_loaded() bool
        +device_name() str
        +predict_test() dict
        -_inverse_target(arr) ndarray
    }
    class _State {
        +LSTM_ESG model
        +StandardScaler scaler
        +list scaler_cols
        +list feature_columns
        +str target_column
        +int sequence_length
        +torch.device device
    }
    class llm_service {
        <<module>>
        -LLMESGAnalyzer _INSTANCE
        -Lock _LOCK
        +get() LLMESGAnalyzer
        +is_ready() bool
    }

    %% ===== Domain (src/) =====
    class ESGDataCollector {
        +str output_path
        +collect_stock_esg_data(tickers, start, end) DataFrame
        +collect_company_reports(urls) dict
        +generate_synthetic_data(n_companies, n_periods) DataFrame
        +save_data(df, filename)
    }
    class LLMESGAnalyzer {
        +str model_name
        +str device
        +bool use_local
        +tokenizer
        +model
        +__init__(config_path, use_local)
        -_load_local_model()
        -_generate_local(prompt) str
        +create_esg_analysis_prompt(text) str
        +analyze_report(text, company, use_anthropic) dict
        +generate_esg_summary(results) str
        +extract_key_metrics(text) dict
        +save_analysis(result, out_path)
        -_keyword_score(text, kws)$ int
    }
    class ESGEvaluator {
        +str output_path
        +evaluate_lstm_model(model, loader, device) Tuple
        +plot_predictions(actuals, preds)
        +plot_error_distribution(actuals, preds)
        +plot_esg_trends(df, companies)
        +plot_esg_comparison(df)
        +generate_evaluation_report(metrics, llm) str
        +save_report(text, filename)
    }

    %% ===== Routers (FastAPI) =====
    class api_data {
        <<router>>
        +POST /upload
        +POST /preprocess
        +GET  /summary
    }
    class api_train {
        <<router>>
        +POST /start
        +GET  /jobs
        +GET  /:id/status
        +GET  /:id/logs  -- SSE
    }
    class api_predict {
        <<router>>
        +POST /test
        +POST /reload
    }
    class api_llm {
        <<router>>
        +POST /analyze
        +GET  /status
    }
    class api_eval {
        <<router>>
        +GET /report
        +GET /plot/:name
    }

    %% ===== Relationships =====
    job_store o-- TrainJob : stores (1..*)
    trainer ..> job_store : create / mutate
    trainer ..> predictor : reload on success
    predictor *-- _State
    predictor ..> LSTM_ESG : load_state_dict
    predictor ..> ESGDataset : DataLoader
    predictor ..> prepare_sequences

    llm_service ..> LLMESGAnalyzer : lazy create

    api_data ..> Preproc : subprocess
    api_train ..> trainer
    api_train ..> job_store
    api_predict ..> predictor
    api_llm ..> llm_service
    api_eval ..> ESGEvaluator : (output files only)

    class Preproc {
        <<script>>
        preprocess_esg_data()
    }
```

---

## 3. Sequence Diagram — 학습 실행 (SSE 포함)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as Train.tsx
    participant LS as LogStream.tsx
    participant API as /api/train/*
    participant T as trainer
    participant JS as job_store
    participant P as subprocess(train.py)
    participant PR as predictor

    U->>FE: Click "Start training"
    FE->>API: POST /train/start
    API->>T: trainer.start()
    T->>JS: create() → TrainJob(id)
    T-->>API: job_id
    API-->>FE: {job_id, status: pending}

    par 실시간 로그 스트리밍
        FE->>LS: render <LogStream jobId={id}/>
        LS->>API: GET /train/{id}/logs (SSE)
        API->>JS: get(id)
        loop running
            P-->>T: stdout line
            T->>JS: push_line(line)
            JS-->>API: queue.put(line)
            API-->>LS: event: "log", data: line
            LS-->>FE: setLines([...])
        end
        Note over JS,API: 종료 시 SENTINEL → event:"done"
    and 1초 주기 상태 폴링
        loop while running
            FE->>API: GET /train/{id}/status
            API->>JS: get(id)
            JS-->>API: status + last_metric
            API-->>FE: {status, last_metric}
            FE-->>FE: LossChart points 갱신
        end
    end

    P-->>T: exit(code)
    T->>JS: status = completed/failed
    alt completed
        T->>PR: predictor.reload()
        PR-->>T: ok
    end
    T->>JS: close() (큐에 SENTINEL)
    API-->>LS: event: "done"
    LS->>LS: EventSource.close()
```

---

## 4. Sequence Diagram — 예측 (Predict on test set)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as Predict.tsx
    participant API as /api/predict/test
    participant PR as predictor
    participant M as LSTM_ESG
    participant FS as filesystem

    U->>FE: Click "Run on test set"
    FE->>API: POST /predict/test
    API->>PR: predict_test()
    alt model not loaded
        PR-->>API: error("model_not_loaded")
        API-->>FE: 409
    else loaded
        PR->>FS: read data/processed/test_data.csv
        PR->>PR: prepare_sequences(...)
        loop batches
            PR->>M: forward(seq) → preds_std
        end
        PR->>FS: read models/scaler.pkl, scaler_columns.pkl
        PR->>PR: inverse_transform → preds_orig
        PR-->>API: {metrics_std, metrics_original, samples}
        API-->>FE: 200 + JSON
        FE-->>U: ScatterChart 렌더 + MetricsCard
    end
```

---

## 5. Sequence Diagram — LLM 분석

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as LLMAnalyze.tsx
    participant API as /api/llm/analyze
    participant LS as llm_service
    participant A as LLMESGAnalyzer
    participant HF as KoGPT2 (HF Hub)

    U->>FE: 입력 후 "Analyze"
    FE->>API: POST {company_name, report_text}
    API->>LS: get()
    alt 인스턴스 미생성 (cold start)
        LS->>A: __init__(use_local=True)
        A->>HF: from_pretrained("skt/kogpt2-base-v2")
        HF-->>A: tokenizer + model
        A-->>LS: ready
    end
    LS-->>API: analyzer
    API->>A: analyze_report(text, company)
    A->>A: _generate_local(prompt)
    A->>A: keyword baseline + "N점" 패턴 파싱
    A-->>API: {env, social, gov, total_esg, analysis}
    API-->>FE: 200 + JSON
    FE-->>U: 4-카드 + 모델 원문 표시
```

---

## 6. Sequence Diagram — 전처리

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as Data.tsx
    participant API as /api/data/preprocess
    participant PP as subprocess(preprocess.py)
    participant FS as filesystem

    U->>FE: Click "Preprocess"
    FE->>API: POST /data/preprocess
    API->>FS: RAW_CSV 존재 확인
    alt 미존재
        API-->>FE: 400 "No raw CSV"
    else 존재
        API->>PP: spawn (cwd=BACKEND_DIR)
        PP->>FS: read data/raw/esg_timeseries.csv
        PP->>PP: ffill/bfill + time features
        PP->>PP: lag(1,3,7) + rolling(3,7)
        PP->>PP: drop first MAX_LAG rows / company
        PP->>PP: split (company | time)
        PP->>PP: StandardScaler.fit(train)
        PP->>FS: save scaler.pkl + scaler_columns.pkl
        PP->>FS: write train/val/test CSV
        PP-->>API: stdout + exit(0)
        API-->>FE: {status, rows, log_tail}
        FE-->>U: 결과 JSON 표시
    end
```

---

## 7. State Diagram — TrainJob 라이프사이클

```mermaid
stateDiagram-v2
    [*] --> pending : job_store.create()
    pending --> running : Popen(train.py) 시작
    running --> completed : returncode == 0
    running --> failed : returncode ≠ 0 / Exception
    completed --> [*] : predictor.reload() 후 close()
    failed --> [*] : error 기록 후 close()

    note right of running
        push_line() 마다
        - lines 리스트(append, cap=5000)
        - log_queue.put(line)
        - "Epoch [..]" 패턴이면
          last_metric 갱신
    end note

    note right of completed
        log_queue.put(SENTINEL)
        SSE 핸들러가 event:"done" 송출
    end note
```

---

## 8. State Diagram — Predictor 싱글톤

```mermaid
stateDiagram-v2
    [*] --> Unloaded : 프로세스 시작
    Unloaded --> Loaded : try_load() 성공 (lifespan 또는 reload())
    Unloaded --> Unloaded : 모델/scaler 파일 없음
    Loaded --> Loaded : reload() 성공 (학습 완료 콜백)
    Loaded --> Unloaded : reload() 실패
```

---

## 9. 도식 범례

| 표기                       | 의미                                          |
|--------------------------|-----------------------------------------------|
| `<<router>>`             | FastAPI APIRouter                              |
| `<<module>>`             | Python 모듈(파일 단위 싱글톤 / 함수 모음)        |
| `<<function>>`           | 자유 함수                                       |
| `<<script>>`             | `__main__` 으로도 실행되는 스크립트             |
| `o--`                    | 컴포지션 (소유, 수명 동일)                       |
| `..>`                    | 의존 (호출/사용)                                |
| `(SSE)` / `event:"log"`   | Server-Sent Events 통신                        |

---

> **갱신 가이드**
> - 새로운 라우터를 추가하면 §1 Component 와 §2 Class 의 router 박스만 갱신.
> - 새로운 도메인 객체를 만들면 §2 Class 다이어그램을 우선 갱신.
> - 비동기/스트리밍 흐름이 바뀌면 §3 또는 §7 다이어그램을 우선 갱신.
