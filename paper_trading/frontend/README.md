# Frontend — paper trading TCN_L24

React 19 + TypeScript (Vite), TanStack Query (polling 15 s) i TanStack Table, React Router,
Tailwind v4 + shadcn/ui, ECharts. Interfejs w języku angielskim, ciemny motyw, czasy w UTC.
Aplikacja czyta API (`GET /api/v1/*`); jedyny zapis to podział kapitału TCN/TREND w widoku Configuration
(`PUT /api/v1/config/allocation`, obowiązuje od następnego dnia UTC).

| Widok | Ścieżka | Zawartość |
|---|---|---|
| Overview | `/` | kapitał, wynik, obsunięcie, krzywa wyniku, ostatnia decyzja, ekspozycja, jakość danych |
| Ranking | `/ranking` | ranking ostatniej decyzji (sortowanie, filtr, paginacja) i historia rangi aktywa |
| Portfolio | `/portfolio` | pozycje rękawów A i B, cel vs bieżące wagi, ekspozycja w czasie |
| Trades | `/trades` | zlecenia (z filtrem statusu) i symulowane transakcje |
| Performance | `/performance` | krzywa kapitału, obsunięcie, metryki (null → „—”), koszty i funding |
| Model & system | `/system` | stan, ostatnie 48 cykli z legendą, jakość danych, pakiet modelu i cechy, dziennik zdarzeń |
| Configuration | `/configuration` | podział kapitału TCN/TREND: bieżący, zmiana od następnego dnia, anulowanie, historia |

## Komendy

| Komenda | Opis |
|---|---|
| `npm run dev` | serwer deweloperski (5173), proxy `/api`, `/health`, `/ready` → `PT_BACKEND_URL` (domyślnie `http://127.0.0.1:8000`) |
| `npm run build` | `tsc -b` + build produkcyjny do `dist/` |
| `npx vite preview --host 127.0.0.1` | podgląd buildu z tym samym proxy |
| `npm run gen:api` | typy z `openapi.json` → `src/api/schema.d.ts` |
| `npm run typecheck` / `npm run lint` | kontrola typów / oxlint |
| `npm test` | Vitest + React Testing Library |
| `npm run e2e` | Playwright w lokalnym Chrome; sam uruchamia backend z syntetycznym rynkiem (port 8020) i build (port 5190) |

Zrzuty ekranu z działającej aplikacji: `node scripts/screenshots.mjs <url> ../docs/screenshots <prefiks>`.
W kontenerze build serwuje nginx (`nginx.conf`: proxy GET do backendu, PUT tylko dla `/api/v1/config/allocation`).
