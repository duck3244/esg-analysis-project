// Hand-written API types. For Phase 2, generate via:
//   pnpm dlx openapi-typescript http://localhost:8000/openapi.json -o src/api/types.ts

export interface HealthResponse {
  ok: boolean;
  model_loaded: boolean;
  device: string;
}

export interface DataSummary {
  raw: { rows: number; columns: string[] } | null;
  train: { rows: number; columns: string[] } | null;
  val: { rows: number; columns: string[] } | null;
  test: { rows: number; columns: string[] } | null;
  processed_dir: string;
}

export interface PreprocessResponse {
  status: string;
  train_rows: number | null;
  val_rows: number | null;
  test_rows: number | null;
  log_tail: string;
}

export interface TrainStartResponse {
  job_id: string;
  status: string;
}

export interface TrainStatus {
  id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  started_at: string | null;
  finished_at: string | null;
  return_code: number | null;
  error: string | null;
  last_metric: {
    epoch?: number;
    total_epochs?: number;
    train_loss?: number;
    val_loss?: number;
  };
  lines_captured: number;
}

export interface Metrics {
  mse: number;
  rmse: number;
  mae: number;
  r2: number;
  mape: number;
}

export interface PredictTestResponse {
  metrics_standardized: Metrics;
  metrics_original: Metrics | null;
  n_sequences: number;
  samples: {
    predicted_std: number[];
    actual_std: number[];
    predicted_original: number[] | null;
    actual_original: number[] | null;
  };
}

export interface LLMAnalyzeResponse {
  company_name: string;
  analyzed_at: string;
  model_used: string;
  environment: { score: number };
  social: { score: number };
  governance: { score: number };
  total_esg: number;
  analysis: string;
}
