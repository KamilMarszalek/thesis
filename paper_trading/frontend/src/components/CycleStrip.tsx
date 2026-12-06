import { useEffect, useState } from 'react'
import { useApi, type Schemas } from '@/api/client'
import { utc } from '@/lib/format'
import { cn } from '@/lib/utils'

type Cycle = Schemas['CycleInfo']
const HOURS = 48

const LEGEND = [
  { cls: 'bg-long', label: 'traded' },
  { cls: 'bg-long/45', label: 'no portfolio change' },
  { cls: 'bg-provisional', label: 'late, no trades' },
  { cls: 'bg-danger', label: 'failed' },
  { cls: 'bg-muted', label: 'no cycle' },
]

function cell(c: Cycle | undefined) {
  if (!c) return { cls: 'bg-muted', text: 'no cycle' }
  if (c.status === 'FAILED') return { cls: 'bg-danger', text: 'failed' }
  if (c.kind === 'CATCH_UP') return { cls: 'bg-provisional', text: 'late, no trades' }
  if (c.reason && c.reason !== 'OK') return { cls: 'bg-long/45', text: c.reason }
  return { cls: 'bg-long', text: 'traded' }
}

/** The last 48 hourly decision cycles, oldest left, one cell per hour, with a legend. */
export function CycleStrip() {
  const q = useApi('/api/v1/system/cycles', { limit: HOURS * 2 })
  const items = q.data?.data.items ?? []
  const byStamp = new Map<string, Cycle>()
  for (const c of items) {
    const prev = byStamp.get(c.stamp)
    if (!prev || (prev.status === 'FAILED' && c.status === 'COMPLETED')) byStamp.set(c.stamp, c)
  }
  if (items.length === 0) return <p className="text-sm text-muted-foreground">No hourly cycles yet.</p>
  const end = Math.max(...items.map((c) => Date.parse(c.stamp)))
  const cells = Array.from({ length: HOURS }, (_, i) => {
    const iso = new Date(end - (HOURS - 1 - i) * 3_600_000).toISOString().replace('.000Z', 'Z')
    return { iso, ...cell(byStamp.get(iso)) }
  })
  return (
    <div>
      <ol className="flex items-end gap-px sm:gap-[2px]" aria-label={`Last ${HOURS} hourly cycles`}>
        {cells.map(({ iso, cls, text }) => (
          <li key={iso} className={cn('h-6 min-w-[2px] flex-1 rounded-[1px]', cls)} title={`${utc(iso)}: ${text}`} />
        ))}
      </ol>
      <div className="mt-1 flex justify-between text-xs text-muted-foreground num">
        <span>{utc(cells[0].iso)}</span>
        <span>{utc(cells[cells.length - 1].iso)}</span>
      </div>
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        {LEGEND.map((l) => (
          <li key={l.label} className="flex items-center gap-1.5"><span className={cn('size-2.5 rounded-[1px]', l.cls)} aria-hidden />{l.label}</li>
        ))}
      </ul>
    </div>
  )
}

export function useNow(intervalMs = 1000) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), intervalMs)
    return () => window.clearInterval(id)
  }, [intervalMs])
  return now
}
