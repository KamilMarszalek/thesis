import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { vi } from 'vitest'

type Reply = unknown | { status: number; body?: unknown }

/** Mocks fetch: maps a path (without query) to a JSON body or {status}. Unknown paths answer 404. */
export function mockApi(routes: Record<string, Reply>) {
  const calls: string[] = []
  const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const url = String(input)
    calls.push(url)
    const path = url.split('?')[0] ?? url
    const reply = routes[path]
    if (reply === undefined) return new Response('{"detail":"Not Found"}', { status: 404 })
    if (reply && typeof reply === 'object' && 'status' in (reply as object)) {
      const r = reply as { status: number; body?: unknown }
      return new Response(JSON.stringify(r.body ?? {}), { status: r.status })
    }
    return new Response(JSON.stringify(reply), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })
  vi.stubGlobal('fetch', fetchMock)
  return { fetchMock, calls }
}

export function renderWithApi(ui: ReactNode, route = '/') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[route]}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  )
}

export const META = {
  generated_at: '2026-11-01T00:05:00Z',
  session_id: 'S20261001T00Z-TEST',
  snapshot_id: 'S20261001T00Z-TEST:2026-10-31T23:00:00Z',
  decision_id: 'S20261001T00Z-TEST:2026-10-31T23:00:00Z',
  decision_stamp: '2026-10-31T23:00:00Z',
  data_as_of: '2026-11-01T00:00:00Z',
  freshness_seconds: 300,
  model_id: 'TCN_L24_REPAIRED_FINAL_PRE2026',
  model_version: '1.0.0',
  state: 'RUNNING',
  units: {},
}

export function metrics(over: Record<string, unknown> = {}) {
  return {
    days: 3,
    min_days_for_ratios: 30,
    cumulative_return: 0.0123,
    equity: 10123,
    pnl: 123,
    max_drawdown: -0.004,
    current_drawdown: 0,
    sharpe: null,
    sortino: null,
    volatility_annual: null,
    mean_daily: 0.0041,
    hit_rate: 0.667,
    best_day: 0.009,
    worst_day: -0.004,
    ...over,
  }
}
