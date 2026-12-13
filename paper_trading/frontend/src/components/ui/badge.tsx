import { cva, type VariantProps } from 'class-variance-authority'
import * as React from 'react'
import { cn } from '@/lib/utils'

const badgeVariants = cva('inline-flex items-center gap-1 rounded-sm px-1.5 py-0.5 text-xs font-medium leading-none', {
  variants: {
    tone: {
      neutral: 'bg-muted text-muted-foreground',
      ok: 'bg-ok/15 text-ok',
      long: 'bg-long/15 text-long',
      short: 'bg-short/15 text-short',
      warn: 'bg-provisional/15 text-provisional',
      danger: 'bg-danger/15 text-danger',
    },
  },
  defaultVariants: { tone: 'neutral' },
})

export function Badge({
  className,
  tone,
  ...props
}: React.HTMLAttributes<HTMLSpanElement> & VariantProps<typeof badgeVariants>) {
  return <span className={cn(badgeVariants({ tone }), className)} {...props} />
}
