import {
  columnFilteringFeature,
  createFilteredRowModel,
  createPaginatedRowModel,
  createSortedRowModel,
  filterFns,
  globalFilteringFeature,
  rowPaginationFeature,
  rowSortingFeature,
  sortFns,
  tableFeatures,
  type ColumnDef,
  type RowData,
} from '@tanstack/react-table'

/** The TanStack Table features every DataTable uses: sorting, filtering and pagination. */
export const tableFeaturesSet = tableFeatures({
  rowSortingFeature,
  columnFilteringFeature,
  globalFilteringFeature,
  rowPaginationFeature,
  sortedRowModel: createSortedRowModel(),
  filteredRowModel: createFilteredRowModel(),
  paginatedRowModel: createPaginatedRowModel(),
  sortFns,
  filterFns,
})
export type Features = typeof tableFeaturesSet
// A column list mixes value types (string, number, ...), so TValue cannot be one concrete type.
export type Columns<T extends RowData> = ColumnDef<Features, T, any>[]
