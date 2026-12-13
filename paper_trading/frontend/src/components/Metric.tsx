import type { ReactNode } from 'react'
import { cn } from '@/lib/utils'

/** A labelled value. `why` explains a missing value (rendered instead of a number). */
export function Metric({
  label,
  value,
  sub,
  className,
  valueClass,
  why,
}: {
  label: string
  value: ReactNode
  sub?: ReactNode
  className?: string
  valueClass?: string
  why?: string | null
}) {
  return (
    <div className={cn('min-w-0', className)}>
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className={cn('num mt-0.5 text-lg font-semibold tracking-tight', valueClass)}>{value}</div>
      {why ? (
        <div className="text-xs text-muted-foreground">{why}</div>
      ) : sub ? (
        <div className="text-xs text-muted-foreground">{sub}</div>
      ) : null}
    </div>
  )
}
