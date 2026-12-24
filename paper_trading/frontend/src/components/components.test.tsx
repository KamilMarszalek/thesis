import { createColumnHelper } from '@tanstack/react-table'
import { useQuery } from '@tanstack/react-query'
import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useRef } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, apiGet } from '@/api/client'
import { DataTable } from '@/components/DataTable'
import type { Features } from '@/components/data-table-features'
import { QueryState } from '@/components/QueryState'
import { StateBadge } from '@/components/StateBadge'
import { mockApi, renderWithApi } from '@/test/api'

afterEach(() => vi.unstubAllGlobals())

describe('apiGet', () => {
  it('builds the query string and returns JSON', async () => {
    const { calls } = mockApi({ '/api/v1/trades': { data: { items: [] } } })
    const body = await apiGet('/api/v1/trades', { limit: 5, offset: 0, symbol: undefined })
    expect(body).toEqual({ data: { items: [] } })
    expect(calls[0]).toBe('/api/v1/trades?limit=5&offset=0')
  })

  it('turns HTTP errors and network failures into ApiError with an actionable message', async () => {
    mockApi({ '/api/v1/portfolio': { status: 500 } })
    await expect(apiGet('/api/v1/portfolio')).rejects.toMatchObject({
      status: 500,
      message: expect.stringContaining('answered 500'),
    })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch')
      }),
    )
    const error = await apiGet('/api/v1/portfolio').catch((e) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error.message).toContain('not reachable')
  })
})

function Flaky() {
  const calls = useRef(0) // survives re-renders, unlike a local variable
  const q = useQuery({
    queryKey: ['flaky'],
    queryFn: async () => {
      calls.current += 1
      if (calls.current > 1) throw new Error('The backend answered 502.')
      return 'first'
    },
    refetchInterval: 20,
    retry: false,
  })
  return (
    <QueryState query={q} what="the probe">
      {(d) => <span>data: {d}</span>}
    </QueryState>
  )
}

function Probe({ fail }: { fail: boolean }) {
  const q = useQuery({
    queryKey: ['probe', fail],
    queryFn: async () => {
      if (fail) throw new Error('The backend answered 503.')
      return 'ok'
    },
  })
  return (
    <QueryState query={q} what="the probe">
      {(d) => <span>data: {d}</span>}
    </QueryState>
  )
}

describe('QueryState', () => {
  it('shows loading, then the data', async () => {
    renderWithApi(<Probe fail={false} />)
    expect(screen.getByText(/Loading the probe/)).toBeInTheDocument()
    expect(await screen.findByText('data: ok')).toBeInTheDocument()
  })

  it('shows an actionable error when nothing was loaded', async () => {
    renderWithApi(<Probe fail />)
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent("Couldn't load the probe.")
    expect(alert).toHaveTextContent('Retrying automatically')
  })

  it('keeps showing the last data, marked as stale, when a refresh fails', async () => {
    renderWithApi(<Flaky />)
    expect(await screen.findByText('data: first')).toBeInTheDocument()
    const notice = await screen.findByRole('status')
    expect(notice).toHaveTextContent('Refresh failed')
    expect(notice).toHaveTextContent('showing the last data received')
    expect(screen.getByText('data: first')).toBeInTheDocument()
  })
})

describe('StateBadge', () => {
  it.each([
    ['RUNNING', 'Running'],
    ['WARMING_UP', 'Warming up'],
    ['DEGRADED', 'Degraded'],
    ['PAUSED', 'Paused'],
    ['ERROR', 'Error'],
    [undefined, 'Starting'],
  ] as const)('%s -> %s', (state, label) => {
    renderWithApi(<StateBadge state={state} />)
    expect(screen.getByTestId('app-state')).toHaveTextContent(label)
  })
})

type Row = { symbol: string; weight: number | null }
const col = createColumnHelper<Features, Row>()
const columns = [
  col.accessor('symbol', { header: 'Asset' }),
  col.accessor((r) => r.weight ?? undefined, { id: 'weight', header: 'Weight', sortUndefined: 'last' }),
]
const rows: Row[] = Array.from({ length: 30 }, (_, i) => ({
  symbol: `S${String(i).padStart(2, '0')}USDT`,
  weight: i % 4 === 0 ? null : (i - 15) / 100,
}))

describe('DataTable', () => {
  it('sorts, filters, paginates and reports row clicks', async () => {
    const user = userEvent.setup()
    const clicked = vi.fn()
    renderWithApi(
      <DataTable
        label="Test"
        data={rows}
        columns={columns}
        pageSize={10}
        filterPlaceholder="Filter…"
        onRowClick={(r) => clicked(r.symbol)}
      />,
    )
    const table = screen.getByRole('table', { name: 'Test' })
    expect(within(table).getAllByRole('row')).toHaveLength(11)
    expect(screen.getByText('Rows 1–10 of 30')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Next' }))
    expect(screen.getByText('Rows 11–20 of 30')).toBeInTheDocument()
    await user.type(screen.getByLabelText('Filter…'), 'S2')
    expect(within(table).getAllByRole('row')).toHaveLength(11) // S02, S20..S29 -> 11 rows, page reset to 1
    await user.clear(screen.getByLabelText('Filter…'))
    await user.type(screen.getByLabelText('Filter…'), 'S07')
    const body = within(table).getAllByRole('row').slice(1)
    expect(body).toHaveLength(1)
    await user.click(body[0]!)
    expect(clicked).toHaveBeenCalledWith('S07USDT')
    body[0]!.focus()
    await user.keyboard('{Enter}')
    expect(clicked).toHaveBeenCalledTimes(2)
  })

  it('sorts by a column header', async () => {
    const user = userEvent.setup()
    renderWithApi(<DataTable label="Test" data={rows.slice(0, 5)} columns={columns} />)
    await user.click(screen.getByRole('button', { name: 'Weight' }))
    const header = screen.getByRole('columnheader', { name: /Weight/ })
    await waitFor(() => expect(header).toHaveAttribute('aria-sort'))
    const values = within(screen.getByRole('table'))
      .getAllByRole('row')
      .slice(1)
      .map((r) => within(r).getAllByRole('cell')[0]!.textContent)
    expect(values).toHaveLength(5)
    expect(values.slice(-2).sort()).toEqual(['S00USDT', 'S04USDT']) // no weight: always last
    await user.click(screen.getByRole('button', { name: /Weight/ }))
    const again = within(screen.getByRole('table'))
      .getAllByRole('row')
      .slice(1)
      .map((r) => within(r).getAllByRole('cell')[0]!.textContent)
    expect(again.slice(-2).sort()).toEqual(['S00USDT', 'S04USDT'])
    expect(again.slice(0, 3)).toEqual([...values.slice(0, 3)].reverse())
  })

  it('shows the empty message', () => {
    renderWithApi(<DataTable label="Empty" data={[]} columns={columns} empty="No open positions." />)
    expect(screen.getByText('No open positions.')).toBeInTheDocument()
  })
})
