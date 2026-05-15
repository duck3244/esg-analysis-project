import { NavLink, Outlet } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { getHealth } from '@/api/endpoints';

const NAV = [
  { to: '/', label: 'Dashboard' },
  { to: '/data', label: 'Data' },
  { to: '/train', label: 'Train' },
  { to: '/predict', label: 'Predict' },
  { to: '/llm', label: 'LLM Analyze' },
  { to: '/reports', label: 'Reports' },
];

export default function Layout() {
  const { data: health } = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
    refetchInterval: 10_000,
  });

  return (
    <div className="flex h-full">
      <aside className="w-56 shrink-0 border-r border-slate-700 bg-slate-900 px-4 py-6">
        <div className="mb-6">
          <h1 className="text-xl font-bold text-brand-500">ESG Analyst</h1>
          <p className="text-xs text-slate-500">MVP · single user</p>
        </div>
        <nav className="space-y-1">
          {NAV.map(n => (
            <NavLink
              key={n.to}
              to={n.to}
              end={n.to === '/'}
              className={({ isActive }) =>
                `block rounded px-3 py-2 text-sm transition ${
                  isActive
                    ? 'bg-brand-600 text-white'
                    : 'text-slate-300 hover:bg-slate-800'
                }`
              }
            >
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="mt-8 rounded border border-slate-700 bg-slate-800 p-3 text-xs">
          <div className="mb-1 text-slate-400">Backend</div>
          {health ? (
            <>
              <div className="flex justify-between">
                <span>Model</span>
                <span className={health.model_loaded ? 'text-emerald-400' : 'text-amber-400'}>
                  {health.model_loaded ? 'loaded' : 'idle'}
                </span>
              </div>
              <div className="mt-1 truncate text-slate-400">{health.device}</div>
            </>
          ) : (
            <span className="text-rose-400">disconnected</span>
          )}
        </div>
      </aside>
      <main className="flex-1 overflow-y-auto px-8 py-6">
        <Outlet />
      </main>
    </div>
  );
}
