import { useQuery } from '@tanstack/react-query';
import { getDataSummary, getHealth } from '@/api/endpoints';
import MetricsCard from '@/components/MetricsCard';

export default function Dashboard() {
  const health = useQuery({ queryKey: ['health'], queryFn: getHealth });
  const summary = useQuery({ queryKey: ['data', 'summary'], queryFn: getDataSummary });

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-semibold">Dashboard</h2>
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricsCard
          label="Model"
          value={health.data?.model_loaded ? 'Loaded' : 'Not loaded'}
          tone={health.data?.model_loaded ? 'good' : 'warn'}
          hint={health.data?.device}
        />
        <MetricsCard
          label="Raw rows"
          value={summary.data?.raw?.rows ?? '—'}
        />
        <MetricsCard
          label="Train / Val / Test"
          value={
            summary.data
              ? `${summary.data.train?.rows ?? 0} / ${summary.data.val?.rows ?? 0} / ${summary.data.test?.rows ?? 0}`
              : '—'
          }
        />
        <MetricsCard
          label="Processed dir"
          value={summary.data?.processed_dir ?? '—'}
          hint="backend-relative"
        />
      </div>
      <div className="rounded border border-slate-700 bg-slate-800 p-4 text-sm text-slate-300">
        <h3 className="mb-2 font-semibold text-slate-100">Quick start</h3>
        <ol className="list-inside list-decimal space-y-1 text-slate-400">
          <li>Data 페이지에서 CSV 업로드 후 전처리 실행</li>
          <li>Train 페이지에서 학습 시작 → 실시간 로그 확인</li>
          <li>Predict 페이지에서 test set 메트릭 조회</li>
          <li>LLM Analyze 페이지에서 ESG 보고서 텍스트 분석</li>
          <li>Reports 페이지에서 마크다운/플롯 확인</li>
        </ol>
      </div>
    </div>
  );
}
