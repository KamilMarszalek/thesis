import { FlexRender, useTable, type PaginationState, type RowData, type SortingState } from '@tanstack/react-table'
import { ArrowDown, ArrowUp } from 'lucide-react'
import { useState } from 'react'
import { tableFeaturesSet, type Columns } from '@/components/data-table-features'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

interface Props<T extends RowData> {
  data: T[]
  columns: Columns<T>
  initialSort?: SortingState
  filterPlaceholder?: string
  pageSize?: number
  empty?: string
  rowClassName?: (row: T) => string | undefined
  onRowClick?: (row: T) => void
  label: string
}

export function DataTable<T extends RowData>({
  data,
  columns,
  initialSort = [],
  filterPlaceholder,
  pageSize = 25,
  empty,
  rowClassName,
  onRowClick,
  label,
}: Props<T>) {
  const [sorting, setSorting] = useState<SortingState>(initialSort)
  const [globalFilter, setGlobalFilter] = useState('')
  const [pagination, setPagination] = useState<PaginationState>({ pageIndex: 0, pageSize })
  const table = useTable({
    features: tableFeaturesSet,
    columns,
    data,
    state: { sorting, globalFilter, pagination },
    onSortingChange: setSorting,
    onGlobalFilterChange: setGlobalFilter,
    onPaginationChange: setPagination,
    globalFilterFn: 'includesString',
  })
  const rows = table.getRowModel().rows
  const filtered = table.getFilteredRowModel().rows.length
  return (
    <div className="space-y-2">
      {filterPlaceholder && (
        <input
          aria-label={filterPlaceholder}
          value={globalFilter}
          onChange={(e) => {
            setGlobalFilter(e.target.value)
            setPagination((p) => ({ ...p, pageIndex: 0 }))
          }}
          placeholder={filterPlaceholder}
          className="h-8 w-full max-w-xs rounded-sm border border-border bg-background px-2 text-sm placeholder:text-muted-foreground"
        />
      )}
      <div className="w-full overflow-x-auto">
        <table className="w-full border-collapse text-sm num" aria-label={label}>
          <thead className="text-xs text-muted-foreground">
            {table.getHeaderGroups().map((group) => (
              <tr key={group.id} className="border-b border-border">
                {group.headers.map((header) => {
                  const sorted = header.column.getIsSorted()
                  const align = (header.column.columnDef.meta as { align?: string } | undefined)?.align
                  return (
                    <th
                      key={header.id}
                      className={cn(
                        'h-8 px-2 font-medium whitespace-nowrap',
                        align === 'right' ? 'text-right' : 'text-left',
                      )}
                      aria-sort={sorted === 'asc' ? 'ascending' : sorted === 'desc' ? 'descending' : undefined}
                    >
                      {header.isPlaceholder ? null : header.column.getCanSort() ? (
                        <button
                          type="button"
                          onClick={header.column.getToggleSortingHandler()}
                          className={cn(
                            'inline-flex items-center gap-1 hover:text-foreground',
                            align === 'right' && 'flex-row-reverse',
                          )}
                        >
                          <FlexRender header={header} />
                          {sorted === 'asc' ? (
                            <ArrowUp className="size-3" />
                          ) : sorted === 'desc' ? (
                            <ArrowDown className="size-3" />
                          ) : null}
                        </button>
                      ) : (
                        <FlexRender header={header} />
                      )}
                    </th>
                  )
                })}
              </tr>
            ))}
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="px-2 py-6 text-center text-muted-foreground">
                  {empty ?? 'No data.'}
                </td>
              </tr>
            ) : (
              rows.map((row) => (
                <tr
                  key={row.id}
                  className={cn(
                    'border-b border-border/60 last:border-0 hover:bg-panel-raised/60',
                    onRowClick && 'cursor-pointer',
                    rowClassName?.(row.original),
                  )}
                  onClick={onRowClick ? () => onRowClick(row.original) : undefined}
                  onKeyDown={
                    onRowClick
                      ? (e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault()
                            onRowClick(row.original)
                          }
                        }
                      : undefined
                  }
                  tabIndex={onRowClick ? 0 : undefined}
                >
                  {row.getAllCells().map((cell) => {
                    const align = (cell.column.columnDef.meta as { align?: string } | undefined)?.align
                    return (
                      <td key={cell.id} className={cn('h-8 px-2 whitespace-nowrap', align === 'right' && 'text-right')}>
                        <FlexRender cell={cell} />
                      </td>
                    )
                  })}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
      {filtered > pagination.pageSize && (
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>
            Rows {pagination.pageIndex * pagination.pageSize + 1}–
            {Math.min(filtered, (pagination.pageIndex + 1) * pagination.pageSize)} of {filtered}
          </span>
          <div className="flex gap-1">
            <Button
              size="sm"
              variant="outline"
              onClick={() => table.previousPage()}
              disabled={!table.getCanPreviousPage()}
            >
              Previous
            </Button>
            <Button size="sm" variant="outline" onClick={() => table.nextPage()} disabled={!table.getCanNextPage()}>
              Next
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}
