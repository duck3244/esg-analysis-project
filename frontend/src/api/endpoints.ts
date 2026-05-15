import { api } from './client';
import type {
  DataSummary,
  HealthResponse,
  LLMAnalyzeResponse,
  PredictTestResponse,
  PreprocessResponse,
  TrainStartResponse,
  TrainStatus,
} from './types';

export const getHealth = () => api.get<HealthResponse>('/health').then(r => r.data);

export const getDataSummary = () =>
  api.get<DataSummary>('/data/summary').then(r => r.data);

export const uploadDataCsv = (file: File) => {
  const fd = new FormData();
  fd.append('file', file);
  return api.post('/data/upload', fd).then(r => r.data);
};

export const runPreprocess = () =>
  api.post<PreprocessResponse>('/data/preprocess').then(r => r.data);

export const startTrain = () =>
  api.post<TrainStartResponse>('/train/start').then(r => r.data);

export const getTrainStatus = (jobId: string) =>
  api.get<TrainStatus>(`/train/${jobId}/status`).then(r => r.data);

export const predictTest = () =>
  api.post<PredictTestResponse>('/predict/test').then(r => r.data);

export const analyzeReport = (company_name: string, report_text: string) =>
  api
    .post<LLMAnalyzeResponse>('/llm/analyze', { company_name, report_text })
    .then(r => r.data);

export const getReportMd = () =>
  api.get<string>('/eval/report', { transformResponse: r => r }).then(r => r.data);

// Build a URL the browser can directly load (e.g. <img src=...>)
export const plotUrl = (name: 'predictions' | 'error_distribution') =>
  `/api/eval/plot/${name}?ts=${Date.now()}`;

// Build URL for EventSource (SSE)
export const trainLogStreamUrl = (jobId: string) => `/api/train/${jobId}/logs`;
