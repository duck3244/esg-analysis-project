import { useEffect, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { getTrainStatus, startTrain } from '@/api/endpoints';
import LogStream from '@/components/LogStream';
import LossChart from '@/components/LossChart';

interface Point {
  epoch: number;
  train_loss?: number;
  val_loss?: number;
}

export default function Train() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [points, setPoints] = useState<Point[]>([]);

  const start = useMutation({
    mutationFn: startTrain,
    onSuccess: r => {
      setJobId(r.job_id);
      setPoints([]);
    },
  });

  const status = useQuery({
    queryKey: ['train', jobId],
    queryFn: () => getTrainStatus(jobId!),
    enabled: !!jobId,
    refetchInterval: q => {
      const s = q.state.data?.status;
      return s === 'running' || s === 'pending' ? 1000 : false;
    },
  });

  useEffect(() => {
    const m = status.data?.last_metric;
    if (!m?.epoch) return;
    setPoints(prev => {
      if (prev.length && prev[prev.length - 1].epoch === m.epoch) return prev;
      return [...prev, { epoch: m.epoch!, train_loss: m.train_loss, val_loss: m.val_loss }];
    });
  }, [status.data?.last_metric]);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-semibold">Train</h2>
        <button
          onClick={() => start.mutate()}
          disabled={start.isPending || status.data?.status === 'running'}
          className="rounded bg-brand-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-brand-700 disabled:opacity-50"
        >
          {status.data?.status === 'running' ? 'Running…' : 'Start training'}
        </button>
      </div>

      {jobId && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <Info label="Job ID" value={jobId} />
          <Info label="Status" value={status.data?.status ?? '—'} />
          <Info
            label="Epoch"
            value={
              status.data?.last_metric.epoch
                ? `${status.data.last_metric.epoch} / ${status.data.last_metric.total_epochs}`
                : '—'
            }
          />
        </div>
      )}

      {jobId && points.length > 0 && (
        <section>
          <h3 className="mb-2 font-semibold">Loss curves</h3>
          <LossChart points={points} />
        </section>
      )}

      {jobId && (
        <section>
          <h3 className="mb-2 font-semibold">Logs</h3>
          <LogStream jobId={jobId} />
        </section>
      )}
    </div>
  );
}

function Info({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded border border-slate-700 bg-slate-800 p-3">
      <div className="text-xs uppercase text-slate-500">{label}</div>
      <div className="mt-1 font-mono text-sm">{value}</div>
    </div>
  );
}
