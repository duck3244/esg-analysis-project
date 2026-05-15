import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

interface Point {
  epoch: number;
  train_loss?: number;
  val_loss?: number;
}

export default function LossChart({ points }: { points: Point[] }) {
  return (
    <div className="h-72 rounded border border-slate-700 bg-slate-800 p-3">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={points}>
          <XAxis dataKey="epoch" stroke="#94a3b8" />
          <YAxis stroke="#94a3b8" />
          <Tooltip
            contentStyle={{ background: '#0f172a', border: '1px solid #334155' }}
            labelStyle={{ color: '#cbd5e1' }}
          />
          <Line dataKey="train_loss" stroke="#0d9488" dot={false} name="train" />
          <Line dataKey="val_loss" stroke="#f59e0b" dot={false} name="val" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
