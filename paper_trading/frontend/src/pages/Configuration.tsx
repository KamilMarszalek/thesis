import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { apiPut, useApi, type Schemas } from '@/api/client'
import { QueryState } from '@/components/QueryState'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { day, num, pct, utc } from '@/lib/format'

type Config = Schemas['AllocationConfig']
type Split = Schemas['AllocationSplit']

const PATH = '/api/v1/config/allocation'
const same = (a: number, b: number) => Math.abs(a - b) < 5e-7
const percentText = (v: number) => String(Number(v.toFixed(4))) // 66.9608, 100, 25

function SplitBar({ split, capital }: { split: Split; capital: number }) {
  return (
    <div>
      <div
        className="flex h-3 overflow-hidden rounded-sm bg-muted"
        role="img"
        aria-label={`TCN sleeve ${pct(split.tcn, 2, false)}, Trend sleeve ${pct(split.trend, 2, false)}`}
      >
        <div className="bg-long" style={{ width: `${split.tcn * 100}%` }} />
        <div className="bg-provisional" style={{ width: `${split.trend * 100}%` }} />
      </div>
      <div className="mt-3 grid grid-cols-2 gap-4">
        <div>
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <span className="size-2 rounded-full bg-long" />
            TCN sleeve
          </div>
          <div className="num text-lg font-semibold" data-testid="current-tcn">
            {pct(split.tcn, 2, false)}
          </div>
          <div className="num text-xs text-muted-foreground">{num(capital * split.tcn)} USDT</div>
        </div>
        <div className="text-right">
          <div className="flex items-center justify-end gap-1.5 text-xs text-muted-foreground">
            <span className="size-2 rounded-full bg-provisional" />
            Trend sleeve
          </div>
          <div className="num text-lg font-semibold" data-testid="current-trend">
            {pct(split.trend, 2, false)}
          </div>
          <div className="num text-xs text-muted-foreground">{num(capital * split.trend)} USDT</div>
        </div>
      </div>
    </div>
  )
}

function Editor({ config }: { config: Config }) {
  const client = useQueryClient()
  const upcoming = config.pending ?? config.current
  const [draft, setDraft] = useState<string | null>(null) // TCN share in percent as typed; null = not edited
  const text = draft ?? percentText(upcoming.tcn * 100)
  const value = text.trim() === '' ? Number.NaN : Number(text.trim().replace(',', '.'))
  const save = useMutation({
    mutationFn: (share: number) => apiPut(PATH, { tcn_share: share }),
    onSuccess: () => {
      setDraft(null)
      void client.invalidateQueries()
    },
  })
  const share = value / 100
  const valid = Number.isFinite(value) && value >= 0 && value <= 100
  const changed = valid && !same(share, upcoming.tcn)
  const from = day(config.next_effective_day)
  const set = (v: string) => {
    save.reset()
    setDraft(v)
  }
  return (
    <form
      className="grid gap-4"
      onSubmit={(e) => {
        e.preventDefault()
        if (changed) save.mutate(share)
      }}
    >
      <div className="grid gap-2">
        <div className="flex items-baseline justify-between text-sm">
          <label htmlFor="tcn-share" className="font-medium">
            TCN sleeve share
          </label>
          <span className="num text-muted-foreground">Trend {valid ? pct(1 - share, 2, false) : '—'}</span>
        </div>
        <div className="flex items-center gap-3">
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={Number.isFinite(value) ? Math.min(100, Math.max(0, value)) : 0}
            aria-label="TCN sleeve share (slider)"
            onChange={(e) => set(e.target.value)}
            className="h-2 flex-1 cursor-pointer accent-[var(--long)]"
          />
          <div className="flex items-center gap-1">
            <input
              id="tcn-share"
              type="text"
              inputMode="decimal"
              value={text}
              aria-invalid={!valid}
              onChange={(e) => set(e.target.value)}
              className="num h-8 w-20 rounded-sm border border-border bg-background px-2 text-right text-sm aria-[invalid=true]:border-danger"
            />
            <span className="text-sm text-muted-foreground">%</span>
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button type="button" variant="outline" size="sm" onClick={() => set(percentText(config.default.tcn * 100))}>
            Default ({pct(config.default.tcn, 2, false)} / {pct(config.default.trend, 2, false)})
          </Button>
          <Button type="button" variant="outline" size="sm" onClick={() => set('100')}>
            TCN only
          </Button>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <Button
          type="submit"
          disabled={!changed || save.isPending}
          className="bg-long text-background hover:bg-long/85"
        >
          {save.isPending ? 'Saving…' : 'Save'}
        </Button>
        <span className="text-xs text-muted-foreground">
          {save.isError ? (
            <span className="text-danger">{save.error.message}</span>
          ) : save.isSuccess ? (
            `Saved. Applies from ${from}.`
          ) : !valid ? (
            'Enter a share between 0 and 100%.'
          ) : (
            `Applies from ${from}, 00:00 UTC. Today keeps the current split.`
          )}
        </span>
      </div>
      {config.pending && (
        <div
          className="flex flex-wrap items-center gap-3 rounded-sm bg-panel-raised px-3 py-2 text-sm"
          data-testid="pending"
        >
          <span>
            From {day(config.pending.effective_day)}: TCN {pct(config.pending.tcn, 2, false)}, Trend{' '}
            {pct(config.pending.trend, 2, false)}
          </span>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={save.isPending}
            onClick={() => save.mutate(config.current.tcn)}
          >
            Cancel change
          </Button>
        </div>
      )}
    </form>
  )
}

export function Configuration() {
  const config = useApi(PATH)
  return (
    <div className="grid max-w-3xl gap-4">
      <QueryState query={config} what="the configuration">
        {({ data: c }) => {
          const isDefault = same(c.current.tcn, c.default.tcn)
          return (
            <>
              <Card>
                <CardHeader className="items-center">
                  <CardTitle>Capital allocation</CardTitle>
                  <Badge tone={isDefault ? 'neutral' : 'warn'} title="The backtested product uses the default split">
                    {isDefault ? 'default split' : 'custom split'}
                  </Badge>
                </CardHeader>
                <CardContent className="grid gap-6">
                  <SplitBar split={c.current} capital={c.initial_capital} />
                  {c.editable ? (
                    <Editor config={c} />
                  ) : (
                    <p className="text-sm text-muted-foreground">
                      This database is read-only, so the split can't be changed here.
                    </p>
                  )}
                </CardContent>
              </Card>
              <Card>
                <CardHeader>
                  <CardTitle>Changes</CardTitle>
                </CardHeader>
                <CardContent>
                  <table className="num w-full text-sm" aria-label="Allocation changes">
                    <thead className="text-xs text-muted-foreground">
                      <tr className="border-b border-border">
                        <th className="h-8 text-left font-medium">From</th>
                        <th className="text-right font-medium">TCN</th>
                        <th className="text-right font-medium">Trend</th>
                        <th className="text-right font-medium">Set</th>
                      </tr>
                    </thead>
                    <tbody>
                      {c.history.map((h) => (
                        <tr key={h.effective_day} className="border-b border-border/60 last:border-0">
                          <td className="h-8">{day(h.effective_day)}</td>
                          <td className="text-right">{pct(h.tcn, 2, false)}</td>
                          <td className="text-right">{pct(h.trend, 2, false)}</td>
                          <td className="text-right text-muted-foreground">
                            {h.source === 'package' ? 'default' : utc(h.set_at)}
                          </td>
                        </tr>
                      ))}
                      {c.history.length === 0 && (
                        <tr>
                          <td colSpan={4} className="h-8 text-muted-foreground">
                            Default split, never changed.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </CardContent>
              </Card>
            </>
          )
        }}
      </QueryState>
    </div>
  )
}
