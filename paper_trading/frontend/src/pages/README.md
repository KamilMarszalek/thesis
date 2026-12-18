# `src/pages/` — Dashboard Views

> [Root](../../../../README.md) / [paper_trading](../../../README.md) / [frontend](../../README.md) / **pages**

Seven route-level views mounted in [`../App.tsx`](../App.tsx). Views fetch session data through [`../api/client.ts`](../api/client.ts) and compose shared charts and tables from [`../components/`](../components/README.md).

## Views

| File                                     | Route            | Purpose                                                                                                                                                |
| ---------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`Dashboard.tsx`](Dashboard.tsx)         | `/`              | Session overview: headline KPIs, latest decision cycle status, recent equity curve, and active sleeve summary.                                         |
| [`Ranking.tsx`](Ranking.tsx)             | `/ranking`       | Cross-sectional asset ranking table with model scores, 72 h smoothed ranks, momentum ranks, tranche weights, and per-symbol score history.             |
| [`Portfolio.tsx`](Portfolio.tsx)         | `/portfolio`     | Current holdings vs. target weights for both sleeves, gross/net exposure breakdown, and next-hour target preview.                                      |
| [`Trades.tsx`](Trades.tsx)               | `/trades`        | Simulated order and trade history with fill-status filters (`filled`, `partly filled`, `blocked`) showing requested vs. executed notionals and fees.   |
| [`Performance.tsx`](Performance.tsx)     | `/performance`   | Cumulative equity curves, drawdown series, cost/funding decomposition, and side-by-side comparison with the model package's frozen backtest reference. |
| [`Monitoring.tsx`](Monitoring.tsx)       | `/system`        | Operational health: hourly cycle log, market data quality, active model package metadata, and system events.                                           |
| [`Configuration.tsx`](Configuration.tsx) | `/configuration` | Read-only strategy parameters plus the single interactive control for scheduling next-day UTC capital allocation split updates.                        |

## Tests

- [`pages.test.tsx`](pages.test.tsx) — Vitest + React Testing Library tests covering page rendering, empty/loading states, and user interactions.

## See Also

- Shared UI & visualization components: [`../components/`](../components/README.md)
- Frontend overview: [`../../README.md`](../../README.md)
