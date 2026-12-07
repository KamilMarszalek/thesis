# Paper trading — TCN_L24

Lokalna aplikacja do **symulowanego** handlu (paper trading) strategią TCN_L24 na publicznych danych
Binance w czasie rzeczywistym. Backend: FastAPI + zamrożony model TCN (CPU) + SQLite. Frontend: React +
TypeScript (Vite, TanStack Query/Table, Tailwind, shadcn/ui, ECharts), interfejs w języku angielskim.

> Aplikacja nie składa zleceń na giełdzie, nie przyjmuje kluczy API i nie ma żadnego endpointu zapisu.
> Kapitał (domyślnie 10 000 USDT) jest wyłącznie referencyjny.

Dokumentacja: [architektura](docs/ARCHITECTURE.md) · [integracja modelu](docs/MODEL_INTEGRATION.md) ·
[zgodność z backtestem](docs/BACKTEST_LIVE_PARITY_REPORT.md) · [przyczynowość](docs/CAUSALITY_AND_REGRESSION_AUDIT.md) ·
[raport końcowy](docs/FINAL_IMPLEMENTATION_REPORT.md) · [wykorzystanie w pracy](docs/THESIS_INTEGRATION_GUIDE.md).

## Kod strategii

Aplikacja nie ma własnej kopii strategii. Importuje na miejscu kod produkcyjny repozytorium:
`crypto_quant` (`src/`: uniwersum, persystencja 72 h, wagi XSEC i B3, mieszanie 50/50, transze,
księga C13 z wymuszonym wyjściem bez ceny, obserwowany funding, rękaw TREND) oraz `research.serving`
(cechy i sieć TCN). Backend dokłada tylko pobieranie danych, zegar, bazę i API. Skróty SHA-256 tych
modułów są zapisywane z każdą sesją:

```powershell
cd paper_trading\backend; .venv\Scripts\python.exe -m paper_trading shared-code
```

Sesja założona przed przejściem na `crypto_quant` (manifest pakietu `xsec13_regime9`) nie zostanie
wznowiona; trzeba założyć nową.

## Wymagania

* Python 3.14 i [uv](https://docs.astral.sh/uv/) (backend ma własne środowisko `backend/.venv`; wspólne `.venv` repozytorium nie jest używane).
* Node.js 22+ (frontend).
* Archiwa badawcze w `data/raw` (Binance Vision, do 2026-11-01) — z nich startuje historia; brakujące godziny pobierane są z REST.
  Katalog z danymi wskazuje `PT_DATA_ROOT` (domyślnie korzeń repozytorium), np. gdy kod jest w osobnym worktree.
* Dostęp do `api.binance.com`, `fapi.binance.com`, `data.binance.vision` (tylko publiczne GET).

## Uruchomienie lokalne (bez Dockera)

```powershell
cd paper_trading\backend; uv sync
```

```powershell
cd paper_trading\frontend; npm ci
```

Backend (sesja live, harmonogram godzinowy; dane i baza w `paper_trading/var/live`):

```powershell
cd paper_trading\backend; $env:PT_VAR_DIR = "..\var\live"; .venv\Scripts\python.exe -m paper_trading serve --port 8000
```

Frontend (zbudowany, proxy `/api` → backend):

```powershell
cd paper_trading\frontend; npm run build; $env:PT_BACKEND_URL = "http://127.0.0.1:8000"; npx vite preview --host 127.0.0.1 --port 4173
```

UI: <http://127.0.0.1:4173>, API: <http://127.0.0.1:8000/docs>. Tryb deweloperski frontendu: `npm run dev` (port 5173).

Pierwsze uruchomienie zakłada sesję zaczynającą się o następnej pełnej godzinie, pobiera brakującą
historię i rozgrzewa łańcuch na 73 godzinach prawdziwych danych (`WARMING_UP`); pierwszy cykl live
rusza 1 h 90 s po starcie sesji. Ponowne uruchomienie wznawia tę samą sesję.

## Uruchomienie w Dockerze

```powershell
cd paper_trading; docker compose up --build
```

UI: <http://127.0.0.1:8080>, API: <http://127.0.0.1:8000/docs>. Porty są wiązane tylko do `127.0.0.1`;
archiwa i artefakty V1 montowane tylko do odczytu, stan w wolumenie `paper-var`. Gdy port jest zajęty
(np. przez lokalny backend), zmień porty hosta zmiennymi `PT_API_PORT` / `PT_WEB_PORT`:

```powershell
$env:PT_API_PORT = "8001"; docker compose up --build -d
```

Kontener prowadzi własną sesję w wolumenie `paper-var` (niezależną od sesji lokalnej w `var/live`).
Zatrzymanie: `docker compose down` (stan zostaje w wolumenie; `docker compose down -v` go usuwa).

## Konfiguracja

Podział kapitału między rękawy TCN i TREND ustawia się w widoku **Configuration** (lub
`PUT /api/v1/config/allocation` z `{"tcn_share": 0.8}`); zmiana obowiązuje od następnego dnia UTC,
domyślnie obowiązuje podział zatwierdzonego produktu (66,96 % / 33,04 %). Szczegóły:
`docs/FINAL_IMPLEMENTATION_REPORT.md` §13a.

Ustawienia procesu:

Kolejność: wartości domyślne < plik JSON wskazany w `PT_CONFIG` < zmienne `PT_<POLE>`.
Najważniejsze: `PT_DATA_ROOT`, `PT_VAR_DIR`, `PT_DB_PATH`, `PT_MODEL_PACKAGE`, `PT_INITIAL_CAPITAL` (10000),
`PT_SESSION_START` (`next_hour` lub ISO), `PT_SESSION_ID`, `PT_RUN_SCHEDULER` (`false` = tylko odczyt bazy),
`PT_HOST`/`PT_PORT`, `PT_ALLOWED_HOSTS` (dozwolone nagłówki `Host`, domyślnie `127.0.0.1,localhost`; chroni przed DNS rebinding — dodaj nazwę hosta, jeśli API jest otwierane pod inną nazwą),
`PT_TORCH_THREADS`, `PT_CYCLE_GRACE_SECONDS` (90), `PT_EXECUTION_DEADLINE_MINUTES` (50),
`PT_LOG_LEVEL`. Pełna lista: `backend/paper_trading/settings.py`.

## Replay i weryfikacja

Replay okresu historycznego tym samym silnikiem (zegar replay, tylko archiwa; wynik oznaczony jako replay):

```powershell
cd paper_trading\backend; .venv\Scripts\python.exe -m paper_trading replay --start 2026-10-01 --end 2026-11-01 --db ..\var\replay\replay_2026-10_model.sqlite3
```

Opcje: `--scores archive` (wyniki z archiwum zamiast modelu), `--strict` (cechy godzina po godzinie pod strażnikiem as-of),
`--resume` (dokończenie przerwanego replayu). Podgląd bazy replayu w UI: `PT_RUN_SCHEDULER=false PT_DB_PATH=<baza> … serve`.

Zgodność z backtestem (P1–P7) i weryfikacja pakietu modelu. Silniki aplikacji, liczone godzina po
godzinie, porównywane są z przebiegiem wsadowym tej samej sesji liczonym wyłącznie przez `crypto_quant`
(`backend/tests/batch_reference.py`); artefakty V1 są tylko raportowane (`P4_V1`):

```powershell
cd paper_trading\backend; .venv\Scripts\python.exe -m paper_trading parity --out ..\docs\evidence\parity.json
```

```powershell
cd paper_trading\backend; .venv\Scripts\python.exe -m paper_trading verify-model ..\model_packages\tcn_l24_repaired_final_pre2026
```

## Testy

```powershell
cd paper_trading\backend; .venv\Scripts\python.exe -m pytest -q
```

```powershell
cd paper_trading\frontend; npm run typecheck; npm test; npm run e2e
```

`pytest` obejmuje testy jednostkowe, integracyjne, wymienialności modeli i — gdy archiwa są dostępne
(`PT_DATA_ROOT`) — testy zgodności na prawdziwych danych (`-m "not reference_data"` je pomija). `npm run e2e` (Playwright, lokalny Chrome)
sam uruchamia backend z syntetycznym rynkiem (`tests/e2e_server.py`, sesja oznaczona jako demo) i zbudowany frontend.
Zrzuty ekranu: `node scripts/screenshots.mjs <url> ../docs/screenshots <prefiks>`.

Typy API frontendu są generowane z OpenAPI:

```powershell
cd paper_trading\backend; .venv\Scripts\python.exe -m paper_trading openapi --out ..\frontend\openapi.json; cd ..\frontend; npm run gen:api
```
