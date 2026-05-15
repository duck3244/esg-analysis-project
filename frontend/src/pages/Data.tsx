import { useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { getDataSummary, runPreprocess, uploadDataCsv } from '@/api/endpoints';

export default function Data() {
  const qc = useQueryClient();
  const fileRef = useRef<HTMLInputElement>(null);
  const [uploadResult, setUploadResult] = useState<unknown>(null);

  const summary = useQuery({ queryKey: ['data', 'summary'], queryFn: getDataSummary });

  const upload = useMutation({
    mutationFn: (file: File) => uploadDataCsv(file),
    onSuccess: data => {
      setUploadResult(data);
      qc.invalidateQueries({ queryKey: ['data', 'summary'] });
    },
  });

  const preprocess = useMutation({
    mutationFn: runPreprocess,
    onSuccess: () => qc.invalidateQueries({ queryKey: ['data', 'summary'] }),
  });

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-semibold">Data</h2>

      <section className="rounded border border-slate-700 bg-slate-800 p-4">
        <h3 className="mb-3 font-semibold">1. Upload CSV (esg_timeseries.csv)</h3>
        <input
          ref={fileRef}
          type="file"
          accept=".csv"
          className="text-sm text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-brand-600 file:px-3 file:py-1.5 file:text-white"
          onChange={e => {
            const f = e.target.files?.[0];
            if (f) upload.mutate(f);
          }}
        />
        {upload.isPending && <p className="mt-2 text-sm text-slate-400">Uploading…</p>}
        {uploadResult ? (
          <pre className="mt-3 max-h-40 overflow-auto rounded bg-slate-950 p-2 text-xs">
            {JSON.stringify(uploadResult, null, 2)}
          </pre>
        ) : null}
      </section>

      <section className="rounded border border-slate-700 bg-slate-800 p-4">
        <h3 className="mb-3 font-semibold">2. Run preprocess.py</h3>
        <button
          onClick={() => preprocess.mutate()}
          disabled={preprocess.isPending}
          className="rounded bg-brand-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-brand-700 disabled:opacity-50"
        >
          {preprocess.isPending ? 'Running…' : 'Preprocess'}
        </button>
        {preprocess.error ? (
          <p className="mt-2 text-sm text-rose-400">
            {(preprocess.error as Error).message}
          </p>
        ) : null}
        {preprocess.data ? (
          <pre className="mt-3 max-h-60 overflow-auto rounded bg-slate-950 p-2 text-xs">
            {JSON.stringify(preprocess.data, null, 2)}
          </pre>
        ) : null}
      </section>

      <section className="rounded border border-slate-700 bg-slate-800 p-4">
        <h3 className="mb-3 font-semibold">Current state</h3>
        <pre className="max-h-80 overflow-auto rounded bg-slate-950 p-2 text-xs">
          {summary.data ? JSON.stringify(summary.data, null, 2) : 'loading…'}
        </pre>
      </section>
    </div>
  );
}
