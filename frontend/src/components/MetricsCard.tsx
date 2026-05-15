interface Props {
  label: string;
  value: string | number;
  hint?: string;
  tone?: 'default' | 'good' | 'warn';
}

export default function MetricsCard({ label, value, hint, tone = 'default' }: Props) {
  const valueColor =
    tone === 'good' ? 'text-emerald-400' : tone === 'warn' ? 'text-amber-400' : 'text-slate-100';
  return (
    <div className="rounded-lg border border-slate-700 bg-slate-800 p-4">
      <div className="text-xs uppercase tracking-wide text-slate-400">{label}</div>
      <div className={`mt-1 text-2xl font-semibold ${valueColor}`}>{value}</div>
      {hint && <div className="mt-1 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}
