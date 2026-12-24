# `paper_trading/frontend/` — Web Dashboard

> [Root](../../README.md) / [paper_trading](../README.md) / **frontend**

React 19 + TypeScript + Vite + Tailwind CSS + ECharts dashboard for observing the paper trading session in a browser. Polls the backend REST API via TanStack Query using types generated directly from [`openapi.json`](openapi.json).

## Structure

| Path                                                    | Responsibility                                                                                                                                                           |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`src/App.tsx`](src/App.tsx)                            | Route table wiring the 7 views inside the shared app shell.                                                                                                              |
| [`src/pages/`](src/pages/README.md)                     | Top-level route views (Dashboard, Ranking, Portfolio, Trades, Performance, Monitoring, Configuration) and page tests.                                                    |
| [`src/components/`](src/components/README.md)           | Reusable charts, sortable tables, layout shell, KPI cards, state badges, and UI primitives (`ui/`).                                                                      |
| [`src/api/`](src/api/)                                  | Typed fetch wrapper ([`client.ts`](src/api/client.ts)) and OpenAPI-generated schema types ([`schema.d.ts`](src/api/schema.d.ts)).                                        |
| [`src/lib/`](src/lib/)                                  | Number/date formatters ([`format.ts`](src/lib/format.ts)), live clock hook ([`use-now.ts`](src/lib/use-now.ts)), and class-name helper ([`utils.ts`](src/lib/utils.ts)). |
| [`e2e/`](e2e/)                                          | Playwright browser end-to-end suite ([`app.spec.ts`](e2e/app.spec.ts)) backed by the backend's deterministic E2E server.                                                 |
| [`openapi.json`](openapi.json)                          | Checked-in FastAPI OpenAPI snapshot verified against the backend in CI.                                                                                                  |
| [`nginx.conf`](nginx.conf) / [`Dockerfile`](Dockerfile) | Static SPA serving and `/api` reverse-proxy configuration for Docker Compose.                                                                                            |

## Commands

```powershell
cd paper_trading\frontend
npm ci
npm run dev          # Vite dev server
npm run format:check # oxfmt check
npm run lint         # oxlint (warnings fail build)
npm run typecheck    # TypeScript check
npm test             # Vitest unit/component tests
npm run e2e          # Playwright end-to-end tests
npm run build        # Production bundle
```

The dev server and `vite preview` forward API calls to `http://127.0.0.1:8000`. Set `PT_BACKEND_URL` to use another backend. The end-to-end tests need Google Chrome and the backend environment (`uv sync --locked --dev` in `paper_trading/backend`).

## See Also

- Backend REST API & OpenAPI generator: [`../backend/paper_trading/api/`](../backend/paper_trading/api/README.md)
- Container stack: [`../docker-compose.yml`](../docker-compose.yml)
