import { useQuery } from '@tanstack/react-query';
import { getReportMd, plotUrl } from '@/api/endpoints';

export default function Reports() {
  const report = useQuery({ queryKey: ['eval', 'report'], queryFn: getReportMd, retry: false });

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-semibold">Reports</h2>

      <section className="rounded border border-slate-700 bg-slate-800 p-4">
        <h3 className="mb-2 font-semibold">Evaluation report (markdown)</h3>
        {report.isError ? (
          <p className="text-sm text-amber-400">
            Report not found. Run `python src/evaluation/evaluator.py` in backend first.
          </p>
        ) : (
          <pre className="max-h-96 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-3 text-xs text-slate-300">
            {report.data ?? 'loading…'}
          </pre>
        )}
      </section>

      <section className="grid gap-4 lg:grid-cols-2">
        <div className="rounded border border-slate-700 bg-slate-800 p-3">
          <h4 className="mb-2 text-sm font-semibold">predictions.png</h4>
          <img src={plotUrl('predictions')} alt="predictions" className="w-full rounded" />
        </div>
        <div className="rounded border border-slate-700 bg-slate-800 p-3">
          <h4 className="mb-2 text-sm font-semibold">error_distribution.png</h4>
          <img
            src={plotUrl('error_distribution')}
            alt="error distribution"
            className="w-full rounded"
          />
        </div>
      </section>
    </div>
  );
}
