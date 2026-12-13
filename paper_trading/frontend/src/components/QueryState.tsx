import type { UseQueryResult } from '@tanstack/react-query'
import { AlertTriangle } from 'lucide-react'
import type { ReactNode } from 'react'

/** Loading / error wrapper. Keeps showing the last good data while a refetch fails. */
export function QueryState<T>({
  query,
  children,
  what,
}: {
  query: UseQueryResult<T>
  children: (data: T) => ReactNode
  what: string
}) {
  if (query.data !== undefined) {
    return (
      <>
        {query.isError && (
          <p role="status" className="mb-2 flex items-center gap-1.5 text-xs text-provisional">
            <AlertTriangle className="size-3.5" /> Refresh failed; showing the last data received.
          </p>
        )}
        {children(query.data)}
      </>
    )
  }
  if (query.isError) {
    return (
      <div role="alert" className="flex items-start gap-2 rounded-sm border border-danger/40 bg-danger/10 p-3 text-sm">
        <AlertTriangle className="mt-0.5 size-4 text-danger" />
        <div>
          <p className="font-medium">Couldn't load {what}.</p>
          <p className="text-muted-foreground">{(query.error as Error).message} Retrying automatically.</p>
        </div>
      </div>
    )
  }
  return (
    <p className="py-6 text-sm text-muted-foreground" aria-busy="true">
      Loading {what}…
    </p>
  )
}
