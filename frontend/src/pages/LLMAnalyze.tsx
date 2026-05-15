import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { analyzeReport } from '@/api/endpoints';
import MetricsCard from '@/components/MetricsCard';

const SAMPLE = `반도체 생산 과정에서 물 재활용률을 90%까지 높였습니다. 탄소 배출량을 전년 대비 20% 감소시켰습니다. 직원 복지 프로그램을 강화하여 만족도가 상승했습니다. 이사회 다양성을 증진하고 투명한 지배구조를 운영하고 있습니다.`;

export default function LLMAnalyze() {
  const [company, setCompany] = useState('SK하이닉스');
  const [text, setText] = useState(SAMPLE);

  const m = useMutation({
    mutationFn: () => analyzeReport(company, text),
  });

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-semibold">LLM Analyze</h2>
      <section className="rounded border border-slate-700 bg-slate-800 p-4">
        <label className="mb-2 block text-sm">
          Company
          <input
            value={company}
            onChange={e => setCompany(e.target.value)}
            className="mt-1 block w-full rounded border border-slate-600 bg-slate-900 px-2 py-1 text-sm"
          />
        </label>
        <label className="mt-3 block text-sm">
          Report text
          <textarea
            value={text}
            onChange={e => setText(e.target.value)}
            rows={8}
            className="mt-1 block w-full rounded border border-slate-600 bg-slate-900 px-2 py-1 font-mono text-sm"
          />
        </label>
        <button
          onClick={() => m.mutate()}
          disabled={m.isPending}
          className="mt-3 rounded bg-brand-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-brand-700 disabled:opacity-50"
        >
          {m.isPending ? 'Analyzing (cold start may take ~10s)…' : 'Analyze'}
        </button>
      </section>

      {m.data && (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <MetricsCard label="Environment" value={m.data.environment.score} />
            <MetricsCard label="Social" value={m.data.social.score} />
            <MetricsCard label="Governance" value={m.data.governance.score} />
            <MetricsCard
              label="Total ESG"
              value={m.data.total_esg.toFixed(1)}
              tone="good"
            />
          </div>
          <section className="rounded border border-slate-700 bg-slate-800 p-4">
            <h3 className="mb-2 font-semibold">Model output ({m.data.model_used})</h3>
            <pre className="max-h-72 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-3 text-xs text-slate-300">
              {m.data.analysis}
            </pre>
          </section>
        </>
      )}

      {m.error && (
        <p className="text-sm text-rose-400">{(m.error as Error).message}</p>
      )}
    </div>
  );
}
