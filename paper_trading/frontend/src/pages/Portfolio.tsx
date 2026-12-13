import { createColumnHelper } from '@tanstack/react-table'
import { useApi, type Schemas } from '@/api/client'
import { Chart } from '@/components/Chart'
import { axis, useChartColors } from '@/components/chart-theme'
import { DataTable } from '@/components/DataTable'
import type { Features } from '@/components/data-table-features'
import { Metric } from '@/components/Metric'
import { QueryState } from '@/components/QueryState'
import { Card, CardContent, CardHeader, CardNote, CardTitle } from '@/components/ui/card'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { axisPct, pct, price, signClass, usdt, utc } from '@/lib/format'

type Pos = Schemas['PositionRow']
type Tgt = Schemas['TargetRow']
const pc = createColumnHelper<Features, Pos>()
const tc = createColumnHelper<Features, Tgt>()

const posColumns = [
  pc.accessor('symbol', { header: 'Asset' }),
  pc.accessor('weight', {
    header: 'Weight',
    cell: (i) => <span className={signClass(i.getValue(), 2)}>{pct(i.getValue(), 2)}</span>,
    meta: { align: 'right' },
  }),
  pc.accessor('notional_usdt', { header: 'Value', cell: (i) => usdt(i.getValue()), meta: { align: 'right' } }),
  pc.accessor('quantity', { header: 'Quantity', cell: (i) => price(i.getValue()), meta: { align: 'right' } }),
  pc.accessor('mark', { header: 'Mark price', cell: (i) => price(i.getValue()), meta: { align: 'right' } }),
  pc.accessor('target_weight', { header: 'Target', cell: (i) => pct(i.getValue(), 2), meta: { align: 'right' } }),
  pc.accessor('unrealized_pnl_usdt', {
    header: 'Last hour P&L',
    cell: (i) => <span className={signClass(i.getValue())}>{usdt(i.getValue())}</span>,
    meta: { align: 'right' },
  }),
  pc.accessor('tradable', {
    header: 'Priced',
    cell: (i) => (i.getValue() == null ? '—' : i.getValue() ? 'yes' : 'no'),
  }),
]
const trendColumns = [
  pc.accessor('symbol', { header: 'Asset' }),
  pc.accessor('weight', { header: 'Weight', cell: (i) => pct(i.getValue(), 2), meta: { align: 'right' } }),
  pc.accessor('notional_usdt', { header: 'Value', cell: (i) => usdt(i.getValue()), meta: { align: 'right' } }),
]
const targetColumns = [
  tc.accessor('symbol', { header: 'Asset' }),
  tc.accessor('current_weight', { header: 'Current', cell: (i) => pct(i.getValue(), 2), meta: { align: 'right' } }),
  tc.accessor('target_weight', { header: 'Target', cell: (i) => pct(i.getValue(), 2), meta: { align: 'right' } }),
  tc.accessor('delta', {
    header: 'Change',
    cell: (i) => <span className={signClass(i.getValue(), 2)}>{pct(i.getValue(), 2)}</span>,
    meta: { align: 'right' },
  }),
  tc.accessor('target_usdt', { header: 'Target value', cell: (i) => usdt(i.getValue()), meta: { align: 'right' } }),
]

export function Portfolio() {
  const summary = useApi('/api/v1/portfolio')
  const positions = useApi('/api/v1/portfolio/positions')
  const target = useApi('/api/v1/portfolio/target')
  const exposure = useApi('/api/v1/portfolio/exposure', { hours: 24 * 14 })
  const c = useChartColors()
  return (
    <>
      <QueryState query={summary} what="the portfolio">
        {({ data: p }) => (
          <Card className="mb-4">
            <CardContent className="grid grid-cols-2 gap-4 pt-4 sm:grid-cols-3 lg:grid-cols-6">
              <Metric label="Equity" value={usdt(p.equity_usdt)} />
              <Metric
                label="TCN sleeve capital"
                value={usdt(p.sleeve_a_capital, 0)}
                sub="perpetual futures, long/short"
              />
              <Metric label="Trend sleeve capital" value={usdt(p.sleeve_b_capital, 0)} sub="spot, long/flat" />
              <Metric label="TCN gross exposure" value={pct(p.sleeve_a_gross, 1, false)} />
              <Metric label="TCN net exposure" value={pct(p.sleeve_a_net, 1)} />
              <Metric label="TCN cash" value={pct(p.sleeve_a_cash, 1, false)} sub={utc(p.as_of)} />
            </CardContent>
          </Card>
        )}
      </QueryState>
      <div className="grid grid-cols-1 gap-4 min-[1760px]:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card>
          <CardHeader>
            <CardTitle>Positions</CardTitle>
          </CardHeader>
          <CardContent>
            <QueryState query={positions} what="positions">
              {({ data }) => (
                <Tabs defaultValue="A">
                  <TabsList>
                    <TabsTrigger value="A">TCN sleeve ({data.filter((x) => x.sleeve === 'A').length})</TabsTrigger>
                    <TabsTrigger value="B">Trend sleeve ({data.filter((x) => x.sleeve === 'B').length})</TabsTrigger>
                  </TabsList>
                  <TabsContent value="A" className="pt-3">
                    <DataTable
                      label="TCN sleeve positions"
                      data={data.filter((x) => x.sleeve === 'A')}
                      columns={posColumns}
                      initialSort={[{ id: 'weight', desc: true }]}
                      filterPlaceholder="Filter…"
                      empty="No open positions yet."
                    />
                  </TabsContent>
                  <TabsContent value="B" className="pt-3">
                    <DataTable
                      label="Trend sleeve positions"
                      data={data.filter((x) => x.sleeve === 'B')}
                      columns={trendColumns}
                      initialSort={[{ id: 'weight', desc: true }]}
                      empty="No positions yet; the trend sleeve trades after the first full UTC day."
                    />
                  </TabsContent>
                </Tabs>
              )}
            </QueryState>
          </CardContent>
        </Card>
        <Card>
          <QueryState query={target} what="the target">
            {({ data }) => (
              <>
                <CardHeader>
                  <CardTitle>Next-hour target</CardTitle>
                  <CardNote className="num">fills at {utc(data.row_stamp)} close</CardNote>
                </CardHeader>
                <CardContent>
                  <DataTable
                    label="Target portfolio"
                    data={data.rows}
                    columns={targetColumns}
                    pageSize={15}
                    initialSort={[{ id: 'delta', desc: true }]}
                    empty="No target yet."
                  />
                </CardContent>
              </>
            )}
          </QueryState>
        </Card>
      </div>
      <Card className="mt-4">
        <CardHeader>
          <CardTitle>TCN sleeve exposure, 14 days</CardTitle>
        </CardHeader>
        <CardContent>
          <QueryState query={exposure} what="exposure">
            {({ data }) => (
              <Chart
                label="TCN sleeve exposure over time"
                option={{
                  xAxis: { type: 'time', ...axis(c), splitLine: { show: false } },
                  yAxis: { type: 'value', ...axis(c), axisLabel: { color: c.muted, formatter: axisPct } },
                  tooltip: { trigger: 'axis', valueFormatter: (v) => pct(v as number, 1) },
                  series: [
                    {
                      name: 'Long',
                      type: 'line',
                      showSymbol: false,
                      areaStyle: { opacity: 0.15 },
                      lineStyle: { color: c.long, width: 1 },
                      itemStyle: { color: c.long },
                      data: data.series.map((s) => [s.stamp, s.long]),
                    },
                    {
                      name: 'Short',
                      type: 'line',
                      showSymbol: false,
                      areaStyle: { opacity: 0.15 },
                      lineStyle: { color: c.short, width: 1 },
                      itemStyle: { color: c.short },
                      data: data.series.map((s) => [s.stamp, s.short]),
                    },
                    {
                      name: 'Net',
                      type: 'line',
                      showSymbol: false,
                      lineStyle: { color: c.fg, width: 1.5 },
                      itemStyle: { color: c.fg },
                      data: data.series.map((s) => [s.stamp, s.net]),
                    },
                  ],
                }}
              />
            )}
          </QueryState>
        </CardContent>
      </Card>
    </>
  )
}
