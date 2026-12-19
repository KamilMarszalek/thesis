import {
  Activity,
  BarChart3,
  Briefcase,
  Cpu,
  LayoutDashboard,
  ListOrdered,
  ReceiptText,
  SlidersHorizontal,
} from 'lucide-react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useApi, type Schemas } from '@/api/client'
import { StateBadge } from '@/components/StateBadge'
import { Badge } from '@/components/ui/badge'
import { duration, utc } from '@/lib/format'
import { useNow } from '@/lib/use-now'
import { cn } from '@/lib/utils'

const NAV = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/ranking', label: 'Ranking', icon: ListOrdered },
  { to: '/portfolio', label: 'Portfolio', icon: Briefcase },
  { to: '/trades', label: 'Trades', icon: ReceiptText },
  { to: '/performance', label: 'Performance', icon: BarChart3 },
  { to: '/system', label: 'Model & system', icon: Cpu },
  { to: '/configuration', label: 'Configuration', icon: SlidersHorizontal },
]

const STALE_AFTER_SECONDS = 2 * 3600

export function Layout() {
  const { pathname } = useLocation()
  const title = NAV.find((n) => (n.end ? pathname === n.to : pathname.startsWith(n.to)))?.label ?? 'Page not found'
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-48 shrink-0 flex-col border-r border-border bg-panel md:flex">
        <div className="flex h-14 items-center gap-2 px-4 font-semibold">
          <Activity className="size-4 text-long" aria-hidden /> Paper trading
        </div>
        <nav aria-label="Views" className="flex flex-col gap-0.5 px-2">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                cn(
                  'flex items-center gap-2.5 rounded-sm px-2 py-1.5 text-sm text-muted-foreground hover:bg-panel-raised hover:text-foreground',
                  isActive && 'bg-panel-raised font-medium text-foreground',
                )
              }
            >
              <Icon className="size-4" aria-hidden /> {label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-10 border-b border-border bg-background/95 backdrop-blur">
          <div className="flex min-h-14 flex-wrap items-center justify-between gap-x-6 gap-y-1.5 px-4 py-2 md:px-6">
            <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
            <Status />
          </div>
          <nav
            aria-label="Views (mobile)"
            className="flex gap-1 overflow-x-auto border-t border-border/60 px-2 py-1 md:hidden"
          >
            {NAV.map(({ to, label, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  cn(
                    'rounded-sm px-2 py-1 text-xs whitespace-nowrap text-muted-foreground',
                    isActive && 'bg-panel-raised text-foreground',
                  )
                }
              >
                {label}
              </NavLink>
            ))}
          </nav>
        </header>
        <main className="flex-1 px-4 py-5 md:px-6">
          <Outlet />
        </main>
      </div>
    </div>
  )
}

/** One line answering "is it working, and when does it act next?". */
function Status() {
  const status = useApi('/api/v1/system/status')
  const now = useNow()
  const s = status.data?.data
  const meta = status.data?.meta
  if (status.isError && !s) {
    return (
      <div className="flex items-center gap-2 text-sm">
        <StateBadge state="ERROR" />
        <span className="text-danger">Backend unreachable</span>
      </div>
    )
  }
  if (!s) return null
  const riskHalt = s.halted && (
    <Badge tone="danger" title="Drawdown limit breached. New cross-sectional tranches are blocked.">
      Risk halt
    </Badge>
  )
  if (!s.scheduler_running) {
    const mode = s.session?.mode
    return (
      <div className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
        {mode === 'demo' ? (
          <Badge tone="warn" data-testid="demo" title="Built from a synthetic test market">
            Demo data
          </Badge>
        ) : (
          <Badge tone="neutral" data-testid="read-only" title="This server shows a stored session and runs no cycles">
            {mode === 'replay' ? 'Replay' : 'Read-only'}
          </Badge>
        )}
        {riskHalt}
        <span>
          Recorded to <span className="num text-foreground">{utc(meta?.data_as_of)}</span>
        </span>
      </div>
    )
  }
  const active = s.state === 'RUNNING' || s.state === 'DEGRADED' || s.state === 'PAUSED'
  const countdown = s.next_cycle_at ? (Date.parse(s.next_cycle_at) - now) / 1000 : null
  const stale = active && meta?.freshness_seconds != null && meta.freshness_seconds > STALE_AFTER_SECONDS
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted-foreground">
      <StateBadge state={s.state} reason={s.reason} />
      {riskHalt}
      {active ? (
        <>
          <span>
            Last cycle <span className="num text-foreground">{sameDay(s.last_cycle, now)}</span>
          </span>
          <span data-testid="next-cycle">
            Next{' '}
            {countdown === null ? (
              '—'
            ) : countdown > 0 ? (
              <>
                in <span className="num text-foreground">{duration(countdown)}</span>
              </>
            ) : (
              'running now'
            )}
          </span>
          {stale && <span className="text-provisional">Market data {duration(meta?.freshness_seconds)} old</span>}
        </>
      ) : (
        s.reason && (
          <span className="max-w-md truncate" title={s.reason}>
            {s.reason}
          </span>
        )
      )}
    </div>
  )
}

function sameDay(cycle: Schemas['CycleInfo'] | null | undefined, now: number) {
  const at = cycle?.finished_at ?? cycle?.stamp
  if (!at) return '—'
  return new Date(at).toISOString().slice(0, 10) === new Date(now).toISOString().slice(0, 10) ? utc(at, false) : utc(at)
}
