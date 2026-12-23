import { createColumnHelper } from '@tanstack/react-table'
import { useApi, type Schemas } from '@/api/client'
import { CycleStrip } from '@/components/CycleStrip'
import { DataTable } from '@/components/DataTable'
import type { Features } from '@/components/data-table-features'
import { Metric } from '@/components/Metric'
import { QueryState } from '@/components/QueryState'
import { DataBadge, StateBadge } from '@/components/StateBadge'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { day, duration, int, utc } from '@/lib/format'

type Ev = Schemas['EventOut']

const KIND: Record<Schemas['EventKind'], string> = {
  STATE: 'state change',
  SESSION_CREATED: 'session created',
  SESSION_RESTORED: 'session resumed',
  WARMUP_DONE: 'warm-up done',
  RISK_HALT: 'risk halt',
  CYCLE_FAILED: 'cycle failed',
  ALLOCATION: 'allocation change',
}
const GROUP: Record<string, string> = { 'cross-sectional rank': 'rank', 'regime (lag 48 h)': 'regime, 48 h lag' }

function Config({ config }: { config: Record<string, unknown> }) {
  return (
    <span className="flex flex-wrap gap-x-3 gap-y-0.5 text-xs text-muted-foreground">
      {Object.entries(config).map(([k, v]) => (
        <span key={k} className="whitespace-nowrap">
          {k} <span className="num text-foreground">{Array.isArray(v) ? `[${v.join(', ')}]` : String(v)}</span>
        </span>
      ))}
    </span>
  )
}
const ec = createColumnHelper<Features, Ev>()
const eventColumns = [
  ec.accessor('at', { header: 'Time', cell: (i) => utc(i.getValue()) }),
  ec.accessor('level', {
    header: 'Level',
    cell: (i) => (
      <Badge tone={i.getValue() === 'ERROR' ? 'danger' : i.getValue() === 'WARNING' ? 'warn' : 'neutral'}>
        {i.getValue().toLowerCase()}
      </Badge>
    ),
  }),
  ec.accessor('kind', {
    header: 'Event',
    cell: (i) => <span title={i.getValue()}>{KIND[i.getValue()] ?? i.getValue()}</span>,
  }),
  ec.accessor('message', { header: 'Details', cell: (i) => <span className="whitespace-normal">{i.getValue()}</span> }),
]

export function Monitoring() {
  const model = useApi('/api/v1/model', undefined, { poll: false })
  const status = useApi('/api/v1/system/status')
  const quality = useApi('/api/v1/system/data-quality')
  const events = useApi('/api/v1/system/events', { limit: 200 })
  return (
    <div className="grid grid-cols-1 gap-4">
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="grid min-w-0 content-start gap-4">
          <Card>
            <CardHeader>
              <CardTitle>Status</CardTitle>
            </CardHeader>
            <CardContent>
              <QueryState query={status} what="the status">
                {({ data: s }) => (
                  <div className="grid grid-cols-2 gap-4 sm:grid-cols-3">
                    <Metric
                      label="State"
                      value={<StateBadge state={s.state} />}
                      sub={s.reason ?? undefined}
                      className="col-span-2 sm:col-span-3"
                    />
                    <Metric label="Cycles completed" value={int(s.cycles_completed)} />
                    <Metric label="Late, no trades" value={int(s.catch_up_cycles)} />
                    <Metric
                      label="Failed"
                      value={int(s.cycles_failed)}
                      valueClass={s.cycles_failed ? 'text-danger' : undefined}
                    />
                    <Metric
                      label="Last cycle"
                      value={<span className="text-sm">{utc(s.last_cycle?.finished_at ?? s.last_cycle?.stamp)}</span>}
                      sub={
                        s.last_cycle
                          ? `${utc(s.last_cycle.stamp, false)} candle${s.last_cycle.duration_seconds != null ? `, took ${duration(s.last_cycle.duration_seconds)}` : ''}`
                          : undefined
                      }
                    />
                    <Metric
                      label="Session"
                      value={<span className="text-sm">{s.session ? day(s.session.start_hour) : '—'}</span>}
                      sub={s.session?.mode}
                    />
                    <Metric
                      label="Heartbeat"
                      value={<span className="text-sm">{duration(s.heartbeat_age_seconds)} ago</span>}
                    />
                  </div>
                )}
              </QueryState>
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>Recent cycles</CardTitle>
            </CardHeader>
            <CardContent>
              <CycleStrip />
            </CardContent>
          </Card>
          <QueryState query={quality} what="data quality">
            {({ data }) =>
              data.length === 0 ? null : (
                <Card>
                  <CardHeader>
                    <CardTitle>Market data</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <table className="w-full text-sm num" aria-label="Market data quality">
                      <thead className="text-xs text-muted-foreground">
                        <tr className="border-b border-border">
                          <th className="h-8 text-left font-medium">Dataset</th>
                          <th className="text-left font-medium">Status</th>
                          <th className="text-right font-medium">Complete</th>
                          <th className="text-right font-medium">Latest</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.map((d) => (
                          <tr
                            key={d.dataset}
                            className="border-b border-border/60 last:border-0"
                            title={[...d.errors, ...d.missing_symbols].join(', ')}
                          >
                            <td className="h-8">{d.dataset}</td>
                            <td>
                              <DataBadge status={d.status} />
                            </td>
                            <td className="text-right">
                              {d.complete ?? '—'}/{d.symbols ?? '—'}
                            </td>
                            <td className="text-right">{utc(d.last_timestamp)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </CardContent>
                </Card>
              )
            }
          </QueryState>
        </div>
        <Card>
          <CardHeader>
            <CardTitle>Model</CardTitle>
          </CardHeader>
          <CardContent>
            <QueryState query={model} what="the model">
              {({ data: m }) => (
                <>
                  <dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm [&_dd]:min-w-0 [&_dd]:[overflow-wrap:anywhere]">
                    <dt className="text-muted-foreground">Model</dt>
                    <dd data-testid="model-id">
                      {m.model_id} <span className="text-muted-foreground">v{m.model_version}</span>
                    </dd>
                    {m.synthetic && (
                      <>
                        <dt className="text-muted-foreground">Test model</dt>
                        <dd>
                          <Badge tone="warn">untrained, for tests only</Badge>
                        </dd>
                      </>
                    )}
                    <dt className="text-muted-foreground">Architecture</dt>
                    <dd className="min-w-0">
                      {m.architecture}
                      <Config config={m.architecture_config} />
                    </dd>
                    <dt className="text-muted-foreground">Input</dt>
                    <dd>
                      {m.sequence_length} hours × {m.num_features} features
                    </dd>
                    <dt className="text-muted-foreground">Trained on</dt>
                    <dd>
                      {m.training.trained === false
                        ? 'not trained'
                        : `${day(String(m.training.window_start_utc ?? ''))} – ${day(String(m.training.window_end_exclusive_utc ?? ''))}`}
                    </dd>
                    <dt className="text-muted-foreground">Inference</dt>
                    <dd>{String(m.inference.device)}</dd>
                    <dt className="text-muted-foreground">Checkpoint</dt>
                    <dd className="text-xs text-muted-foreground" title={m.checkpoint_sha256}>
                      sha256 {m.checkpoint_sha256.slice(0, 16)}…
                    </dd>
                  </dl>
                  <h3 className="mt-5 mb-1 text-xs text-muted-foreground">Features, in input order</h3>
                  <ol className="grid grid-cols-1 gap-x-6 text-sm 2xl:grid-cols-2">
                    {m.features.map((f) => (
                      <li
                        key={f.name}
                        className="flex items-baseline justify-between gap-3 border-b border-border/50 py-1"
                      >
                        <span className="min-w-0 truncate" title={f.name}>
                          <span className="num inline-block w-6 text-right text-muted-foreground">{f.index + 1}.</span>{' '}
                          {f.name}
                        </span>
                        <span className="shrink-0 text-xs text-muted-foreground">{GROUP[f.group] ?? f.group}</span>
                      </li>
                    ))}
                  </ol>
                </>
              )}
            </QueryState>
          </CardContent>
        </Card>
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Event log</CardTitle>
        </CardHeader>
        <CardContent>
          <QueryState query={events} what="the event log">
            {({ data }) => (
              <DataTable
                label="Event log"
                data={data.items}
                columns={eventColumns}
                filterPlaceholder="Search the log…"
                pageSize={20}
              />
            )}
          </QueryState>
        </CardContent>
      </Card>
    </div>
  )
}
