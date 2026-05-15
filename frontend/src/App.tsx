import { Route, Routes } from 'react-router-dom';
import Layout from '@/components/Layout';
import Dashboard from '@/pages/Dashboard';
import Data from '@/pages/Data';
import Train from '@/pages/Train';
import Predict from '@/pages/Predict';
import LLMAnalyze from '@/pages/LLMAnalyze';
import Reports from '@/pages/Reports';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="/data" element={<Data />} />
        <Route path="/train" element={<Train />} />
        <Route path="/predict" element={<Predict />} />
        <Route path="/llm" element={<LLMAnalyze />} />
        <Route path="/reports" element={<Reports />} />
      </Route>
    </Routes>
  );
}
