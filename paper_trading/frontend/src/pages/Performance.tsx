import { useApi, type Schemas } from '@/api/client'
import { Chart } from '@/components/Chart'
import { axis, useChartColors } from '@/components/chart-theme'
import { QueryState } from '@/components/QueryState'
import { Card, CardContent, CardHeader, CardNote, CardTitle } from '@/components/ui/card'
import { axisPct, int, num, pct, signClass, usdt } from '@/lib/format'

type M = Schemas['Metrics']
const ROWS: { key: keyof M; label: string; fmt: (v: number | null | undefined) => string }[] = [
  { key: 'cumulative_return', label: 'Total return', fmt: (v) => pct(v) },
  { key: 'pnl', label: 'P&L', fmt: (v) => usdt(v) },
  { key: 'max_drawdown', label: 'Max drawdown', fmt: (v) => pct(v) },
  { key: 'sharpe', label: 'Sharpe', fmt: (v) => num(v) },
  { key: 'sortino', label: 'Sortino', fmt: (v) => num(v) },
  { key: 'volatility_annual', label: 'Volatility (annual)', fmt: (v) => pct(v, 1, false) },
  { key: 'hit_rate', label: 'Positive days', fmt: (v) => pct(v, 1, false) },
  { key: 'best_day', label: 'Best day', fmt: (v) => pct(v) },
  { key: 'worst_day', label: 'Worst day', fmt: (v) => pct(v) },
  { key: 'days', label: 'Days', fmt: (v) => int(v) },
]

export function Performance() {
  const perf = useApi('/api/v1/performance')
  const equity = useApi('/api/v1/performance/equity')
  const dd = useApi('/api/v1/performance/drawdown')
  const costs = useApi('/api/v1/performance/costs')
  const c = useChartColors()
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>Paper trading session</CardTitle>
          <CardNote>closed UTC days; fixed reference capital; ratios after 30 days</CardNote>
        </CardHeader>
        <CardContent>
          <QueryState query={perf} what="performance">
            {({ data: p }) => (
              <>
                <table className="w-full text-sm num" aria-label="Performance summary">
                  <thead className="text-xs text-muted-foreground">
                    <tr className="border-b border-border">
                      <th className="h-8 text-left font-medium">Measure</th>
                      <th className="h-8 text-right font-medium">Total</th>
                      <th className="h-8 text-right font-medium">TCN sleeve</th>
                      <th className="h-8 text-right font-medium">Trend sleeve</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ROWS.map((r) => (
                      <tr key={r.key} className="border-b border-border/60 last:border-0">
                        <td className="h-8 text-muted-foreground">{r.label}</td>
                        {[p.product, p.sleeve_a, p.sleeve_b].map((m, i) => (
                          <td
                            key={i}
                            className={`h-8 text-right ${r.key === 'cumulative_return' || r.key === 'pnl' ? signClass(m[r.key] as number, r.key === 'pnl' ? undefined : 2) : ''}`}
                          >
                            {r.fmt(m[r.key] as number | null)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-3 text-xs text-muted-foreground">
                  TCN sleeve: trading costs {usdt(p.costs_usdt)}, funding {usdt(p.funding_usdt)}, turnover{' '}
                  {pct(p.turnover, 0, false)}.
                </p>
                {typeof p.reference.product_cumulative === 'number' ? (
                  <p className="mt-2 text-xs text-muted-foreground">
                    Historical strategy backtest ({String(p.reference.period)}, {String(p.reference.days)} days, single
                    checkpoint, {String(p.reference.cost_one_way_bps ?? 15)} bps one-way, fixed reference capital):
                    total {pct(p.reference.product_cumulative as number)}
                    {typeof p.reference.product_sharpe === 'number' &&
                    typeof p.reference.product_max_drawdown === 'number'
                      ? ` (Sharpe ${num(p.reference.product_sharpe as number)}, MDD ${pct(p.reference.product_max_drawdown as number)})`
                      : ''}
                    , TCN {pct(p.reference.sleeve_a_cumulative as number)}, trend{' '}
                    {pct(p.reference.sleeve_b_cumulative as number)}.
                  </p>
                ) : (
                  <p className="mt-2 text-xs text-muted-foreground">
                    Historical strategy backtest reference is unavailable for this model package.
                  </p>
                )}
              </>
            )}
          </QueryState>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>Cumulative return by sleeve</CardTitle>
        </CardHeader>
        <CardContent>
          <QueryState query={equity} what="the equity curve">
            {({ data }) => {
              let a = 0,
                b = 0
              const sa = data.daily.map((d) => [d.day, (a += d.sleeve_a)])
              const sb = data.daily.map((d) => [d.day, (b += d.sleeve_b ?? 0)])
              return data.daily.length === 0 ? (
                <p className="py-10 text-center text-sm text-muted-foreground">No closed UTC days yet.</p>
              ) : (
                <Chart
                  label="Cumulative return of the total portfolio and sleeves"
                  option={{
                    xAxis: { type: 'time', ...axis(c), splitLine: { show: false } },
                    yAxis: { type: 'value', ...axis(c), axisLabel: { color: c.muted, formatter: axisPct } },
                    tooltip: { trigger: 'axis', valueFormatter: (v) => pct(v as number) },
                    series: [
                      {
                        name: 'Total',
                        type: 'line',
                        showSymbol: false,
                        lineStyle: { color: c.fg, width: 2 },
                        itemStyle: { color: c.fg },
                        data: data.daily.map((d) => [d.day, d.cumulative]),
                      },
                      {
                        name: 'TCN sleeve',
                        type: 'line',
                        showSymbol: false,
                        lineStyle: { color: c.long, width: 1.2 },
                        itemStyle: { color: c.long },
                        data: sa,
                      },
                      {
                        name: 'Trend sleeve',
                        type: 'line',
                        showSymbol: false,
                        lineStyle: { color: c.provisional, width: 1.2 },
                        itemStyle: { color: c.provisional },
                        data: sb,
                      },
                    ],
                  }}
                />
              )
            }}
          </QueryState>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>Drawdown</CardTitle>
          <CardNote>trading pauses at −21.46%</CardNote>
        </CardHeader>
        <CardContent>
          <QueryState query={dd} what="the drawdown">
            {({ data }) => (
              <Chart
                label="Drawdown of the total portfolio"
                height={220}
                option={{
                  xAxis: { type: 'time', ...axis(c), splitLine: { show: false } },
                  yAxis: { type: 'value', max: 0, ...axis(c), axisLabel: { color: c.muted, formatter: axisPct } },
                  tooltip: { trigger: 'axis', valueFormatter: (v) => pct(v as number) },
                  series: [
                    {
                      name: 'Drawdown',
                      type: 'line',
                      showSymbol: false,
                      areaStyle: { opacity: 0.25, color: c.short },
                      lineStyle: { color: c.short, width: 1.2 },
                      itemStyle: { color: c.short },
                      data: data.map((d) => [d.day, d.drawdown]),
                    },
                  ],
                }}
              />
            )}
          </QueryState>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>TCN sleeve daily P&L</CardTitle>
          <CardNote>USDT</CardNote>
        </CardHeader>
        <CardContent>
          <QueryState query={costs} what="costs">
            {({ data }) => (
              <Chart
                label="Daily P&L components of the TCN sleeve"
                height={220}
                option={{
                  xAxis: {
                    type: 'category',
                    data: data.daily.map((d) => d.day.slice(5, 10)),
                    ...axis(c),
                    splitLine: { show: false },
                  },
                  yAxis: { type: 'value', ...axis(c) },
                  tooltip: { trigger: 'axis', valueFormatter: (v) => usdt(v as number) },
                  series: [
                    {
                      name: 'Price',
                      type: 'bar',
                      stack: 'pnl',
                      itemStyle: { color: c.long },
                      data: data.daily.map((d) => d.price_usdt),
                    },
                    {
                      name: 'Funding',
                      type: 'bar',
                      stack: 'pnl',
                      itemStyle: { color: c.provisional },
                      data: data.daily.map((d) => d.funding_usdt),
                    },
                    {
                      name: 'Costs',
                      type: 'bar',
                      stack: 'pnl',
                      itemStyle: { color: c.short },
                      data: data.daily.map((d) => d.cost_usdt),
                    },
                  ],
                }}
              />
            )}
          </QueryState>
        </CardContent>
      </Card>
    </div>
  )
}
