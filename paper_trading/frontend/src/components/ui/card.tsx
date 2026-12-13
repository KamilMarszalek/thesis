import * as React from 'react'
import { cn } from '@/lib/utils'

/** Panel. `provisional` marks data that is not final yet (dashed amber outline). */
export function Card({
  className,
  provisional,
  ...props
}: React.HTMLAttributes<HTMLElement> & { provisional?: boolean }) {
  return (
    <section
      className={cn(
        'rounded-md border bg-panel',
        provisional ? 'border-dashed border-provisional/70' : 'border-border',
        className,
      )}
      {...props}
    />
  )
}

export function CardHeader({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('flex items-baseline justify-between gap-3 px-4 pt-3 pb-2', className)} {...props} />
}

export function CardTitle({ className, ...props }: React.HTMLAttributes<HTMLHeadingElement>) {
  return <h2 className={cn('text-[15px] font-semibold tracking-tight', className)} {...props} />
}

export function CardNote({ className, ...props }: React.HTMLAttributes<HTMLParagraphElement>) {
  return <p className={cn('text-xs text-muted-foreground', className)} {...props} />
}

export function CardContent({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('px-4 pb-4', className)} {...props} />
}
