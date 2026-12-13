import { Link } from 'react-router-dom'
import { useApi } from '@/api/client'
import { Chart } from '@/components/Chart'
import { axis, useChartColors } from '@/components/chart-theme'
import { Metric } from '@/components/Metric'
import { QueryState } from '@/components/QueryState'
import { DataBadge } from '@/components/StateBadge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { axisPct, num, pct, signClass, utc } from '@/lib/format'

export function Dashboard() {
  const portfolio = useApi('/api/v1/portfolio')
  const perf = useApi('/api/v1/performance')
  const equity = useApi('/api/v1/performance/equity')
  const ranking = useApi('/api/v1/ranking/latest')
  const quality = useApi('/api/v1/system/data-quality')
  const c = useChartColors()

  return (
    <div className="grid grid-cols-1 gap-4">
      <Card>
        <CardContent className="grid grid-cols-2 gap-x-6 gap-y-4 pt-4 sm:grid-cols-3 lg:grid-cols-5">
          <QueryState query={portfolio} what="the portfolio">
            {({ data: p }) => (
              <>
                <Metric
                  label="Equity, USDT"
                  value={num(p.equity_usdt)}
                  sub={`started with ${num(p.initial_capital, 0)}`}
                />
                <Metric
                  label="Total return"
                  value={pct(p.cumulative_return)}
                  valueClass={signClass(p.cumulative_return, 2)}
                  sub={p.provisional ? 'includes today (open)' : `${p.final_days} closed days`}
                />
                <Metric
                  label="Today, TCN sleeve"
                  value={pct(p.today_sleeve_a_return, 3)}
                  valueClass={signClass(p.today_sleeve_a_return, 3)}
                  sub={
                    <>
                      last hour <span className={signClass(p.last_hour_return, 3)}>{pct(p.last_hour_return, 3)}</span>
                    </>
                  }
                />
              </>
            )}
          </QueryState>
          <QueryState query={perf} what="performance">
            {({ data: m }) => (
              <>
                <Metric
                  label="Drawdown"
                  value={pct(m.product.current_drawdown)}
                  sub={`max ${pct(m.product.max_drawdown)}`}
                />
                <Metric
                  label="Sharpe"
                  value={num(m.product.sharpe)}
                  why={m.product.sharpe == null ? `shown after ${m.product.min_days_for_ratios} days` : null}
                />
              </>
            )}
          </QueryState>
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <Card>
          <CardHeader>
            <CardTitle>Cumulative return</CardTitle>
          </CardHeader>
          <CardContent>
            <QueryState query={equity} what="the equity curve">
              {({ data }) =>
                data.hourly_sleeve_a.length === 0 ? (
                  <p className="py-16 text-center text-sm text-muted-foreground">
                    The curve starts after the first hourly cycle.
                  </p>
                ) : (
                  <Chart
                    height={320}
                    label="Cumulative return of the TCN sleeve (hourly) and the total portfolio (daily)"
                    option={{
                      xAxis: { type: 'time', ...axis(c), splitLine: { show: false } },
                      yAxis: { type: 'value', ...axis(c), axisLabel: { color: c.muted, formatter: axisPct } },
                      tooltip: { trigger: 'axis', valueFormatter: (v) => pct(v as number) },
                      series: [
                        {
                          name: 'TCN sleeve (hourly)',
                          type: 'line',
                          showSymbol: false,
                          lineStyle: { width: 1.2, color: c.long },
                          itemStyle: { color: c.long },
                          data: data.hourly_sleeve_a.map((h) => [h.stamp, h.cumulative]),
                        },
                        {
                          name: 'Total (daily close)',
                          type: 'line',
                          step: 'end',
                          showSymbol: data.daily.length < 40,
                          lineStyle: { width: 2, color: c.fg },
                          itemStyle: { color: c.fg },
                          data: data.daily.map((d) => [d.day, d.cumulative]),
                        },
                      ],
                    }}
                  />
                )
              }
            </QueryState>
          </CardContent>
        </Card>

        <div className="grid min-w-0 content-start gap-4">
          <Card>
            <CardHeader>
              <CardTitle>Latest decision</CardTitle>
              <Link to="/ranking" className="text-xs text-long hover:underline">
                Full ranking
              </Link>
            </CardHeader>
            <CardContent>
              <QueryState query={ranking} what="the ranking">
                {({ data: r }) => {
                  const longs = r.rows.filter((x) => (x.weight ?? 0) > 0).slice(0, 5)
                  const shorts = r.rows
                    .filter((x) => (x.weight ?? 0) < 0)
                    .sort((a, b) => (a.weight ?? 0) - (b.weight ?? 0))
                    .slice(0, 5)
                  return (
                    <>
                      <p className="mb-3 text-xs text-muted-foreground num">
                        {utc(r.decided_at ?? r.stamp)} · {r.rows.length} assets ranked
                      </p>
                      <div className="grid grid-cols-2 gap-4">
                        {(
                          [
                            ['Long', longs, 'text-long'],
                            ['Short', shorts, 'text-short'],
                          ] as const
                        ).map(([title, rows, cls]) => (
                          <div key={title}>
                            <h3 className="mb-1 text-xs text-muted-foreground">{title}</h3>
                            {rows.length === 0 ? (
                              <p className="text-sm text-muted-foreground">none</p>
                            ) : (
                              <ul className="space-y-0.5 text-sm num">
                                {rows.map((x) => (
                                  <li key={x.symbol} className="flex justify-between">
                                    <span>{x.symbol.replace('USDT', '')}</span>
                                    <span className={cls}>{pct(x.weight, 2)}</span>
                                  </li>
                                ))}
                              </ul>
                            )}
                          </div>
                        ))}
                      </div>
                    </>
                  )
                }}
              </QueryState>
            </CardContent>
          </Card>

          <QueryState query={portfolio} what="exposure">
            {({ data: p }) => (
              <Card>
                <CardHeader>
                  <CardTitle>Exposure</CardTitle>
                  <Link to="/portfolio" className="text-xs text-long hover:underline">
                    Positions
                  </Link>
                </CardHeader>
                <CardContent className="grid grid-cols-2 gap-3">
                  <Metric
                    label="TCN sleeve, gross / net"
                    value={`${pct(p.sleeve_a_gross, 1, false)} / ${pct(p.sleeve_a_net, 1)}`}
                  />
                  <Metric
                    label="TCN positions"
                    value={
                      <>
                        <span className="text-long">{p.longs ?? '—'}</span> /{' '}
                        <span className="text-short">{p.shorts ?? '—'}</span>
                      </>
                    }
                    sub="long / short"
                  />
                  <Metric label="Trend sleeve, gross" value={pct(p.sleeve_b_gross, 1, false)} />
                  <Metric label="Trend positions" value={String(p.sleeve_b_positions)} />
                </CardContent>
              </Card>
            )}
          </QueryState>

          <QueryState query={quality} what="data quality">
            {({ data }) =>
              data.length === 0 ? null : (
                <Card>
                  <CardHeader>
                    <CardTitle>Market data</CardTitle>
                    <Link to="/system" className="text-xs text-long hover:underline">
                      Details
                    </Link>
                  </CardHeader>
                  <CardContent>
                    <ul className="space-y-1 text-sm">
                      {data.map((d) => (
                        <li key={d.dataset} className="flex items-center justify-between gap-2">
                          <span>{d.dataset}</span>
                          <DataBadge status={d.status} />
                        </li>
                      ))}
                    </ul>
                  </CardContent>
                </Card>
              )
            }
          </QueryState>
        </div>
      </div>
    </div>
  )
}
