import type { Schemas } from '@/api/client'
import { Badge } from '@/components/ui/badge'

type AppState = Schemas['AppState']
type DataStatus = Schemas['DataStatus']

const STATE_LABEL: Record<AppState, string> = {
  INITIALIZING: 'Starting',
  WARMING_UP: 'Warming up',
  READY: 'Ready',
  RUNNING: 'Running',
  DEGRADED: 'Degraded',
  PAUSED: 'Paused',
  ERROR: 'Error',
}

const TONE: Record<AppState, 'ok' | 'warn' | 'danger' | 'neutral' | 'long'> = {
  INITIALIZING: 'neutral',
  RUNNING: 'ok',
  READY: 'long',
  WARMING_UP: 'long',
  DEGRADED: 'warn',
  PAUSED: 'warn',
  ERROR: 'danger',
}

export function StateBadge({ state, reason }: { state: AppState | null | undefined; reason?: string | null }) {
  const s = state ?? 'INITIALIZING'
  return (
    <Badge tone={TONE[s] ?? 'neutral'} data-testid="app-state" title={reason ?? s}>
      <span className="inline-block size-1.5 rounded-full bg-current" aria-hidden />
      {STATE_LABEL[s] ?? s}
    </Badge>
  )
}

const DATA_TONE: Record<DataStatus, 'ok' | 'warn' | 'danger' | 'neutral'> = {
  OK: 'ok',
  DEGRADED: 'warn',
  STALE: 'warn',
  ERROR: 'danger',
}
const DATA_LABEL: Record<DataStatus, string> = {
  OK: 'up to date',
  DEGRADED: 'incomplete',
  STALE: 'stale',
  ERROR: 'error',
}

export function DataBadge({ status }: { status: DataStatus }) {
  return <Badge tone={DATA_TONE[status] ?? 'neutral'}>{DATA_LABEL[status] ?? status}</Badge>
}
