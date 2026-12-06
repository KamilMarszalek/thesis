import ReactECharts from 'echarts-for-react'
import type { EChartsOption } from 'echarts'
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

/** ECharts with the application's axis/tooltip styling applied. */
export function Chart({ option, height = 260, label }: { option: EChartsOption; height?: number; label: string }) {
  const c = useChartColors()
  const merged: EChartsOption = {
    backgroundColor: 'transparent',
    animation: false, // monitoring view: values must be readable at once, also in screenshots
    textStyle: { color: c.muted, fontFamily: 'Public Sans Variable, system-ui, sans-serif' },
    // containLabel measures labels before the web font is in use: keep a margin so a leading minus is never clipped
    grid: { left: 16, right: 28, top: 32, bottom: 4, containLabel: true },
    tooltip: {
      trigger: 'axis',
      backgroundColor: c.panel,
      borderColor: c.border,
      textStyle: { color: c.fg, fontSize: 12 },
    },
    legend: { textStyle: { color: c.muted }, top: 0, right: 0, itemWidth: 14, itemHeight: 8 },
    ...option,
  }
  return (
    <div role="img" aria-label={label}>
      <ReactECharts option={merged} style={{ height }} notMerge lazyUpdate opts={{ renderer: 'svg' }} />
    </div>
  )
}

export function axis(c: ReturnType<typeof useChartColors>) {
  return {
    axisLine: { lineStyle: { color: c.border } },
    axisLabel: { color: c.muted, fontSize: 11, hideOverlap: true },
    splitLine: { lineStyle: { color: c.border, type: 'dashed' as const, opacity: 0.6 } },
  }
}
