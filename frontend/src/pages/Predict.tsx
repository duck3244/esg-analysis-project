import { useMutation } from '@tanstack/react-query';
import { predictTest } from '@/api/endpoints';
import MetricsCard from '@/components/MetricsCard';
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';

export default function Predict() {
  const m = useMutation({ mutationFn: predictTest });

  const samples =
    m.data?.samples?.predicted_original && m.data.samples.actual_original
      ? m.data.samples.predicted_original.map((p, i) => ({
          actual: m.data!.samples.actual_original![i],
          predicted: p,
        }))
      : [];

  const orig = m.data?.metrics_original;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-semibold">Predict</h2>
        <button
          onClick={() => m.mutate()}
          disabled={m.isPending}
          className="rounded bg-brand-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-brand-700 disabled:opacity-50"
        >
          {m.isPending ? 'Predicting…' : 'Run on test set'}
        </button>
      </div>

      {m.error && (
        <p className="text-sm text-rose-400">{(m.error as Error).message}</p>
      )}

      {orig && (
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
          <MetricsCard label="R²" value={orig.r2.toFixed(4)} tone="good" />
          <MetricsCard label="RMSE" value={orig.rmse.toFixed(3)} />
          <MetricsCard label="MAE" value={orig.mae.toFixed(3)} hint="ESG score units" />
          <MetricsCard label="MAPE" value={`${orig.mape.toFixed(2)}%`} />
          <MetricsCard label="Sequences" value={m.data!.n_sequences} />
        </div>
      )}

      {samples.length > 0 && (
        <section>
          <h3 className="mb-2 font-semibold">Predicted vs Actual (original scale)</h3>
          <div className="h-96 rounded border border-slate-700 bg-slate-800 p-3">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid stroke="#334155" />
                <XAxis dataKey="actual" type="number" stroke="#94a3b8" name="actual" />
                <YAxis dataKey="predicted" type="number" stroke="#94a3b8" name="predicted" />
                <ZAxis range={[30, 30]} />
                <Tooltip
                  contentStyle={{ background: '#0f172a', border: '1px solid #334155' }}
                />
                <Scatter data={samples} fill="#0d9488" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}
    </div>
  );
}
