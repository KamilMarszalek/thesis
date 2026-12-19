import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from '@/App'
import { META, metrics, mockApi, renderWithApi } from '@/test/api'

vi.mock('@/components/Chart', async (original) => ({
  ...(await original<typeof import('@/components/Chart')>()),
  Chart: ({ label }: { label: string }) => <div role="img" aria-label={label} />,
}))

afterEach(() => vi.unstubAllGlobals())

const status = {
  state: 'RUNNING',
  reason: 'cycle completed',
  updated_at: META.generated_at,
  heartbeat_at: META.generated_at,
  heartbeat_age_seconds: 10,
  next_cycle_at: '2026-11-01T01:01:30Z',
  last_cycle: null,
  cycles_completed: 72,
  cycles_failed: 0,
  catch_up_cycles: 1,
  halted: false,
  session: {
    session_id: META.session_id,
    mode: 'live',
    created_at: '2026-10-29T00:00:00Z',
    start_hour: '2026-10-29T00:00:00Z',
    chain_anchor: '2026-10-25T23:00:00Z',
    trend_start: '2026-10-29T00:00:00Z',
    initial_capital: 10000,
    strategy_id: 'X',
  },
  schema_version: 1,
  clock: 'system',
  scheduler_running: true,
  paper_trading_only: true,
  datasets: [],
}
const base = {
  '/api/v1/system/status': { meta: META, data: status },
  '/api/v1/system/cycles': { meta: META, data: { items: [], total: 0, limit: 96, offset: 0 } },
}

describe('Performance', () => {
  it('leaves ratios empty before 30 closed days instead of showing 0', async () => {
    mockApi({
      ...base,
      '/api/v1/performance': {
        meta: META,
        data: {
          product: metrics(),
          sleeve_a: metrics({ cumulative_return: 0.02 }),
          sleeve_b: metrics({ cumulative_return: null, pnl: 0 }),
          costs_usdt: -12.5,
          funding_usdt: -3.25,
          turnover: 1.5,
          hours: 72,
          funding_complete_hours: 70,
          reference: {},
        },
      },
      '/api/v1/performance/equity': { meta: META, data: { daily: [], hourly: [] } },
      '/api/v1/performance/drawdown': { meta: META, data: [] },
      '/api/v1/performance/costs': {
        meta: META,
        data: { daily: [], total_cost_usdt: -12.5, total_funding_usdt: -3.25 },
      },
    })
    renderWithApi(<App />, '/performance')
    expect(await screen.findByRole('heading', { level: 1, name: 'Performance' })).toBeInTheDocument()
    const table = await screen.findByRole('table', { name: 'Performance summary' })
    const sharpe = within(table).getByText('Sharpe').closest('tr')!
    expect(
      within(sharpe)
        .getAllByRole('cell')
        .slice(1)
        .map((c) => c.textContent),
    ).toEqual(['—', '—', '—'])
    const cumulative = within(table).getByText('Total return').closest('tr')!
    expect(
      within(cumulative)
        .getAllByRole('cell')
        .slice(1)
        .map((c) => c.textContent),
    ).toEqual(['+1.23%', '+2.00%', '—'])
    expect(screen.getByText(/trading costs -12\.50 USDT, funding -3\.25 USDT/)).toBeInTheDocument()
    expect(screen.getByText(/Historical strategy backtest reference is unavailable/)).toBeInTheDocument()
  })

  it('shows the historical strategy backtest reference when available', async () => {
    mockApi({
      ...base,
      '/api/v1/performance': {
        meta: META,
        data: {
          product: metrics(),
          sleeve_a: metrics(),
          sleeve_b: metrics(),
          costs_usdt: -5,
          funding_usdt: -1,
          turnover: 1.0,
          hours: 24,
          funding_complete_hours: 24,
          reference: {
            available: true,
            period: '2026-01-01 .. 2026-10-31',
            days: 304,
            cost_one_way_bps: 15,
            product_cumulative: 0.14265,
            sleeve_a_cumulative: 0.17119,
            sleeve_b_cumulative: 0.08483,
            product_sharpe: 2.12,
            product_max_drawdown: -0.0407,
          },
        },
      },
      '/api/v1/performance/equity': { meta: META, data: { daily: [], hourly: [] } },
      '/api/v1/performance/drawdown': { meta: META, data: [] },
      '/api/v1/performance/costs': { meta: META, data: { daily: [], total_cost_usdt: -5, total_funding_usdt: -1 } },
    })
    renderWithApi(<App />, '/performance')
    expect(
      await screen.findByText(/Historical strategy backtest \(2026-01-01 \.\. 2026-10-31, 304 days/),
    ).toBeInTheDocument()
    expect(screen.getByText(/Sharpe 2\.12, MDD -4\.07%/)).toBeInTheDocument()
  })
})

describe('Header', () => {
  it.each([
    ['DEGRADED', true],
    ['ERROR', true],
    ['PAUSED', true],
    ['PAUSED', false],
  ] as const)('shows the risk halt separately from %s (scheduler %s)', async (state, scheduler_running) => {
    mockApi({
      ...base,
      '/api/v1/system/status': { meta: META, data: { ...status, state, scheduler_running, halted: true } },
    })
    renderWithApi(<App />, '/missing')
    expect(await screen.findByText('Risk halt')).toBeInTheDocument()
    if (scheduler_running) expect(screen.getByTestId('app-state')).toHaveTextContent(new RegExp(state, 'i'))
  })

  it('shows a live session: state, last cycle and countdown', async () => {
    mockApi(base)
    renderWithApi(<App />, '/')
    expect(await screen.findByTestId('app-state')).toHaveTextContent('Running')
    expect(screen.getByTestId('next-cycle')).toHaveTextContent(/^Next/)
    expect(screen.getByRole('heading', { level: 1, name: 'Overview' })).toBeInTheDocument()
  })

  it('labels a session built on synthetic data as demo', async () => {
    mockApi({
      ...base,
      '/api/v1/system/status': {
        meta: META,
        data: { ...status, scheduler_running: false, session: { ...status.session, mode: 'demo' } },
      },
    })
    renderWithApi(<App />, '/missing')
    expect(await screen.findByTestId('demo')).toHaveTextContent('Demo data')
  })

  it('shows a stored replay as read-only, without a countdown', async () => {
    mockApi({
      ...base,
      '/api/v1/system/status': {
        meta: META,
        data: { ...status, scheduler_running: false, session: { ...status.session, mode: 'replay' } },
      },
    })
    renderWithApi(<App />, '/missing')
    expect(await screen.findByTestId('read-only')).toHaveTextContent('Replay')
    expect(screen.getByText('Recorded to')).toHaveTextContent('01 Nov 2026 00:00 UTC')
    expect(screen.queryByTestId('next-cycle')).toBeNull()
    expect(screen.queryByTestId('app-state')).toBeNull()
    expect(screen.getByText('There is no page at this address.')).toBeInTheDocument()
  })

  it('warns when the backend is down', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch')
      }),
    )
    renderWithApi(<App />, '/missing')
    expect(await screen.findByText('Backend unreachable')).toBeInTheDocument()
    expect(screen.getByTestId('app-state')).toHaveTextContent('Error')
  })
})

describe('Configuration', () => {
  const config = {
    editable: true,
    initial_capital: 10000,
    default: { tcn: 0.669608, trend: 0.330392, effective_day: null },
    current: { tcn: 0.669608, trend: 0.330392, effective_day: '2026-10-29T00:00:00Z' },
    pending: null,
    next_effective_day: '2026-11-02T00:00:00Z',
    history: [
      {
        effective_day: '2026-10-29T00:00:00Z',
        tcn: 0.669608,
        trend: 0.330392,
        set_at: '2026-10-29T00:00:00Z',
        source: 'package',
      },
    ],
  }

  it('sends the TCN share from the next day; accepts a decimal comma; refuses values outside 0-100%', async () => {
    const { fetchMock } = mockApi({ ...base, '/api/v1/config/allocation': { meta: META, data: config } })
    renderWithApi(<App />, '/configuration')
    expect(await screen.findByTestId('current-tcn')).toHaveTextContent('66.96%')
    expect(screen.getByText('6,696.08 USDT')).toBeInTheDocument()
    const save = screen.getByRole('button', { name: 'Save' })
    expect(save).toBeDisabled() // nothing changed yet
    const field = screen.getByRole('textbox', { name: 'TCN sleeve share' })
    fireEvent.change(field, { target: { value: '150' } })
    expect(save).toBeDisabled()
    expect(screen.getByText('Enter a share between 0 and 100%.')).toBeInTheDocument()
    fireEvent.change(field, { target: { value: '50,5' } })
    expect(screen.getByText('Trend 49.50%')).toBeInTheDocument()
    expect(screen.getByText(/Applies from 02 Nov 2026, 00:00 UTC/)).toBeInTheDocument()
    expect(save).toBeEnabled()
    fireEvent.submit(save.closest('form')!)
    await waitFor(() => expect(fetchMock.mock.calls.some(([, init]) => init?.method === 'PUT')).toBe(true))
    const [, init] = fetchMock.mock.calls.find(([, i]) => i?.method === 'PUT')!
    expect(JSON.parse(String(init?.body))).toEqual({ tcn_share: 0.505 })
    fireEvent.click(screen.getByRole('button', { name: 'TCN only' }))
    expect(screen.getByText('Trend 0.00%')).toBeInTheDocument()
  })

  it('shows a read-only session without a form', async () => {
    mockApi({ ...base, '/api/v1/config/allocation': { meta: META, data: { ...config, editable: false } } })
    renderWithApi(<App />, '/configuration')
    expect(
      await screen.findByText("This database is read-only, so the split can't be changed here."),
    ).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Save' })).toBeNull()
  })
})
