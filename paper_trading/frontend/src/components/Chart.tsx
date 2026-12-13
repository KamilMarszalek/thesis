import ReactECharts from 'echarts-for-react'
import type { EChartsOption } from 'echarts'
import { useChartColors } from '@/components/chart-theme'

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
