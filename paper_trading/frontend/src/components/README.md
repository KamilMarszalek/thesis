# `src/components/` — Shared UI & Visualization Components

> [Root](../../../../README.md) / [paper_trading](../../../README.md) / [frontend](../../README.md) / **components**

Reusable presentation, layout, table, and charting components shared across all views in [`../pages/`](../pages/README.md).

## Components

| Path                                                                                  | Purpose                                                                                               |
| ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| [`Layout.tsx`](Layout.tsx)                                                            | Top-level application shell: sidebar/top navigation, active session banner, and main content outlet.  |
| [`CycleStrip.tsx`](CycleStrip.tsx)                                                    | Compact status strip summarizing the latest hourly cycle timestamp, freshness, and scheduler state.   |
| [`Chart.tsx`](Chart.tsx) / [`chart-theme.ts`](chart-theme.ts)                         | ECharts wrapper and shared color/axis theme for equity, drawdown, exposure, and score-history charts. |
| [`DataTable.tsx`](DataTable.tsx) / [`data-table-features.ts`](data-table-features.ts) | TanStack Table wrapper providing sorting, filtering, numeric alignment, and responsive scrolling.     |
| [`Metric.tsx`](Metric.tsx)                                                            | KPI summary card with formatted primary value and optional secondary caption.                         |
| [`QueryState.tsx`](QueryState.tsx)                                                    | Consistent loading, error, and empty-state wrappers for TanStack Query views.                         |
| [`StateBadge.tsx`](StateBadge.tsx)                                                    | Semantic status pills for session states, cycle outcomes, and order fill statuses.                    |
| [`ui/`](ui/)                                                                          | Low-level styled primitives (`badge.tsx`, `button.tsx`, `card.tsx`, `table.tsx`, `tabs.tsx`).         |

## Tests

- [`components.test.tsx`](components.test.tsx) — Vitest component tests for shared UI elements and table/state behaviors.

## See Also

- Route views consuming these components: [`../pages/`](../pages/README.md)
- Frontend overview: [`../../README.md`](../../README.md)
