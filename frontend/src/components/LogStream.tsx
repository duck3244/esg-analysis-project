import { useEffect, useRef, useState } from 'react';
import { trainLogStreamUrl } from '@/api/endpoints';

interface Props {
  jobId: string;
  onDone?: (status: string) => void;
}

export default function LogStream({ jobId, onDone }: Props) {
  const [lines, setLines] = useState<string[]>([]);
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setLines([]);
    const es = new EventSource(trainLogStreamUrl(jobId));
    es.addEventListener('log', e => {
      setLines(prev => [...prev, (e as MessageEvent).data]);
    });
    es.addEventListener('done', e => {
      onDone?.((e as MessageEvent).data);
      es.close();
    });
    es.onerror = () => es.close();
    return () => es.close();
  }, [jobId, onDone]);

  useEffect(() => {
    if (boxRef.current) {
      boxRef.current.scrollTop = boxRef.current.scrollHeight;
    }
  }, [lines]);

  return (
    <div
      ref={boxRef}
      className="h-80 overflow-y-auto rounded border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-slate-300"
    >
      {lines.length === 0 ? (
        <div className="text-slate-500">waiting for logs…</div>
      ) : (
        lines.map((l, i) => <div key={i}>{l}</div>)
      )}
    </div>
  );
}
