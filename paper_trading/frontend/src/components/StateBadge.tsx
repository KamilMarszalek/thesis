import { Badge } from '@/components/ui/badge'

const STATE_LABEL: Record<string, string> = {
  INITIALIZING: 'Starting',
  WARMING_UP: 'Warming up',
  READY: 'Ready',
  RUNNING: 'Running',
  DEGRADED: 'Degraded',
  PAUSED: 'Paused',
  ERROR: 'Error',
}

const TONE: Record<string, 'ok' | 'warn' | 'danger' | 'neutral' | 'long'> = {
  RUNNING: 'ok',
  READY: 'long',
  WARMING_UP: 'long',
  DEGRADED: 'warn',
  PAUSED: 'warn',
  ERROR: 'danger',
}

export function StateBadge({ state, reason }: { state: string | null | undefined; reason?: string | null }) {
  const s = state ?? 'INITIALIZING'
  return (
    <Badge tone={TONE[s] ?? 'neutral'} data-testid="app-state" title={reason ?? s}>
      <span className="inline-block size-1.5 rounded-full bg-current" aria-hidden />
      {STATE_LABEL[s] ?? s}
    </Badge>
  )
}

const DATA_TONE: Record<string, 'ok' | 'warn' | 'danger' | 'neutral'> = {
  OK: 'ok',
  DEGRADED: 'warn',
  STALE: 'warn',
  ERROR: 'danger',
}
const DATA_LABEL: Record<string, string> = { OK: 'up to date', DEGRADED: 'incomplete', STALE: 'stale', ERROR: 'error' }

export function DataBadge({ status }: { status: string }) {
  return <Badge tone={DATA_TONE[status] ?? 'neutral'}>{DATA_LABEL[status] ?? status}</Badge>
}
