import { useMemo } from 'react'

function cssVar(name: string, fallback: string) {
  if (typeof window === 'undefined') return fallback
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim()
  return v || fallback
}

export function useChartColors() {
  return useMemo(
    () => ({
      fg: cssVar('--foreground', '#dce3ea'),
      muted: cssVar('--muted-foreground', '#8b98a5'),
      border: cssVar('--border', '#2c3a48'),
      panel: cssVar('--panel', '#1c2733'),
      long: cssVar('--long', '#4fb3bf'),
      short: cssVar('--short', '#e06c75'),
      provisional: cssVar('--provisional', '#e3b55b'),
      ok: cssVar('--ok', '#6cc28f'),
    }),
    [],
  )
}

export type ChartColors = ReturnType<typeof useChartColors>

/** Axis styling shared by every chart. */
export function axis(c: ChartColors) {
  return {
    axisLine: { lineStyle: { color: c.border } },
    axisLabel: { color: c.muted, fontSize: 11, hideOverlap: true },
    splitLine: { lineStyle: { color: c.border, type: 'dashed' as const, opacity: 0.6 } },
  }
}
