import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from '@/components/Layout'
import { Configuration } from '@/pages/Configuration'
import { Dashboard } from '@/pages/Dashboard'
import { Monitoring } from '@/pages/Monitoring'
import { Performance } from '@/pages/Performance'
import { Portfolio } from '@/pages/Portfolio'
import { Ranking } from '@/pages/Ranking'
import { Trades } from '@/pages/Trades'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="ranking" element={<Ranking />} />
        <Route path="portfolio" element={<Portfolio />} />
        <Route path="trades" element={<Trades />} />
        <Route path="performance" element={<Performance />} />
        <Route path="system" element={<Monitoring />} />
        <Route path="configuration" element={<Configuration />} />
        <Route path="model" element={<Navigate to="/system" replace />} />
        <Route path="*" element={<p className="text-sm text-muted-foreground">There is no page at this address.</p>} />
      </Route>
    </Routes>
  )
}
