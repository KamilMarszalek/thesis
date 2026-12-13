import { createColumnHelper } from '@tanstack/react-table'
import { useMemo, useState } from 'react'
import { useApi, type Schemas } from '@/api/client'
import { Chart } from '@/components/Chart'
import { axis, useChartColors } from '@/components/chart-theme'
import { DataTable } from '@/components/DataTable'
import type { Features } from '@/components/data-table-features'
import { QueryState } from '@/components/QueryState'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardNote, CardTitle } from '@/components/ui/card'
import { axisPct, num, pct, utc } from '@/lib/format'

type Row = Schemas['RankingRow']
const col = createColumnHelper<Features, Row>()

const REASONS: Record<string, string> = {
  VALID: 'ready',
  INCOMPLETE_WINDOW: 'incomplete 24 h feature window',
  NO_SPOT_HISTORY: 'no spot bar history',
}

export function Ranking() {
  const ranking = useApi('/api/v1/ranking/latest')
  const universe = useApi('/api/v1/universe')
  const [symbol, setSymbol] = useState<string | null>(null)
  const columns = useMemo(
    () => [
      col.accessor('position', { header: '#', meta: { align: 'right' } }),
      col.accessor('symbol', { header: 'Asset' }),
      col.accessor('score', { header: 'Model score', cell: (i) => num(i.getValue(), 4), meta: { align: 'right' } }),
      col.accessor('rank_pct', {
        header: 'Rank this hour',
        cell: (i) => pct(i.getValue(), 1, false),
        meta: { align: 'right' },
      }),
      col.accessor('persistent_rank', {
        header: 'Rank, 72 h',
        cell: (i) => pct(i.getValue(), 1, false),
        meta: { align: 'right' },
      }),
      col.accessor('return_168h_rank', {
        header: '7-day return rank',
        cell: (i) => pct(i.getValue(), 1, false),
        meta: { align: 'right' },
      }),
      col.accessor('eligible', {
        header: 'Tradable',
        cell: (i) => (i.getValue() == null ? '—' : i.getValue() ? 'yes' : 'no price'),
      }),
      // null (no decision weight) -> undefined, so `sortUndefined: 'last'` keeps those rows at the bottom
      col.accessor((r) => r.weight ?? undefined, {
        id: 'weight',
        header: 'Weight',
        cell: (i) => {
          const v = i.getValue()
          if (v == null || v === 0) return <span className="text-muted-foreground">—</span>
          return <Badge tone={v > 0 ? 'long' : 'short'}>{pct(v, 2)}</Badge>
        },
        meta: { align: 'right' },
        sortUndefined: 'last',
      }),
    ],
    [],
  )
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(0,1fr)]">
      <Card>
        <QueryState query={ranking} what="the ranking">
          {({ data: r }) => (
            <>
              <CardHeader>
                <CardTitle>Assets by model score</CardTitle>
                <CardNote className="num">
                  {utc(r.decided_at ?? r.stamp)}
                  {r.reason && r.reason !== 'OK' ? ` · no portfolio (${r.reason})` : ''}
                </CardNote>
              </CardHeader>
              <CardContent>
                <DataTable
                  label="Asset ranking"
                  data={r.rows}
                  columns={columns}
                  initialSort={[{ id: 'position', desc: false }]}
                  filterPlaceholder="Filter assets…"
                  pageSize={50}
                  onRowClick={(row) => setSymbol(row.symbol)}
                  rowClassName={(row) => (row.symbol === symbol ? 'bg-panel-raised' : undefined)}
                  empty="No assets were scored this hour."
                />
              </CardContent>
            </>
          )}
        </QueryState>
      </Card>
      <div className="grid min-w-0 content-start gap-4">
        <Card>
          <CardHeader>
            <CardTitle>Universe</CardTitle>
          </CardHeader>
          <CardContent>
            <QueryState query={universe} what="the universe">
              {({ data: u }) => (
                <>
                  <p className="mb-2 text-sm num">
                    {u.ready} of {u.members} assets ready to score
                  </p>
                  <ul className="space-y-1 text-sm">
                    {Object.entries(u.reasons).map(([k, v]) => (
                      <li key={k} className="flex justify-between gap-2">
                        <span className="text-muted-foreground">{REASONS[k] ?? k}</span>
                        <span className="num">{String(v)}</span>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </QueryState>
          </CardContent>
        </Card>
        <History symbol={symbol} />
      </div>
    </div>
  )
}

function History({ symbol }: { symbol: string | null }) {
  const c = useChartColors()
  const q = useApi('/api/v1/ranking/history', { symbol: symbol ?? undefined, limit: 24 * 14 }, { enabled: !!symbol })
  return (
    <Card>
      <CardHeader>
        <CardTitle>{symbol ? `${symbol.replace('USDT', '')} rank, 14 days` : 'Rank history'}</CardTitle>
      </CardHeader>
      <CardContent>
        {!symbol ? (
          <p className="text-sm text-muted-foreground">Select an asset in the table.</p>
        ) : (
          <QueryState query={q} what="the rank history">
            {({ data }) => (
              <Chart
                height={220}
                label={`Rank history of ${symbol}`}
                option={{
                  grid: { left: 16, right: 8, top: 32, bottom: 4, containLabel: true },
                  xAxis: { type: 'time', ...axis(c), splitLine: { show: false } },
                  yAxis: {
                    type: 'value',
                    min: 0,
                    max: 1,
                    ...axis(c),
                    axisLabel: { color: c.muted, formatter: axisPct },
                  },
                  tooltip: { trigger: 'axis', valueFormatter: (v) => pct(v as number, 1, false) },
                  series: [
                    {
                      name: 'Rank this hour',
                      type: 'line',
                      showSymbol: false,
                      lineStyle: { width: 1, color: c.muted },
                      itemStyle: { color: c.muted },
                      data: [...data.items].reverse().map((p) => [p.stamp, p.rank_pct]),
                    },
                    {
                      name: 'Rank, 72 h',
                      type: 'line',
                      showSymbol: false,
                      lineStyle: { width: 2, color: c.long },
                      itemStyle: { color: c.long },
                      data: [...data.items].reverse().map((p) => [p.stamp, p.persistent_rank]),
                    },
                  ],
                }}
              />
            )}
          </QueryState>
        )}
      </CardContent>
    </Card>
  )
}
