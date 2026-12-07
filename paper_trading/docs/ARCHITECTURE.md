# ARCHITECTURE — aplikacja paper trading TCN_L24

Aplikacja wykonuje **symulowany** handel (paper trading) strategią TCN_L24 w czasie rzeczywistym:
co godzinę pobiera publiczne dane Binance, liczy cechy, uruchamia zamrożony model TCN, buduje
ranking i portfel docelowy, symuluje realizację zleceń i rozlicza portfel. Nie ma żadnej ścieżki
kodu, która mogłaby złożyć, podpisać lub przekazać zlecenie na giełdę; aplikacja nie przyjmuje kluczy API.

Diagramy są w Mermaid (edytowalne; GitHub/VS Code renderują je do SVG).

## 1. Podział odpowiedzialności

| Warstwa | Moduł (`backend/paper_trading/…`) | Odpowiedzialność |
|---|---|---|
| Konfiguracja | `settings.py` | `Settings` (pydantic) z env `PT_*` / pliku `PT_CONFIG`; ścieżki archiwów, bazy, pakietu modelu, kapitał, port, urządzenie |
| Zegar | `clock.py` | `SystemClock` (live), `ManualClock` (testy), `ReplayClock` (replay) — wspólny protokół `now()/sleep_until()` |
| Kod strategii | import `crypto_quant` (`src/`) i `research.serving` | jedyna implementacja strategii, importowana na miejscu (bez kopii); `shared_code.report()` zapisuje SHA-256 modułów z sesją |
| Dane rynkowe | `market/binance.py` | klient publicznego REST/Vision: limity wagi, ponowienia z backoffem, paginacja, walidacja schematu, odrzucanie niezamkniętych świec |
| | `market/store.py` | `LiveStore`: magazyn append-only (Parquet), deduplikacja, liczenie konfliktów, zapis atomowy |
| | `market/acquisition.py` | `DataAcquisition`: synchronizacja zbiorów, raporty jakości (`OK/DEGRADED/STALE/ERROR`) |
| | `market/sources.py`, `market/reader.py` | jeden widok archiwum (Vision) + danych live; strażnik as-of (replay), odczyt cen/fundingu |
| Model | `model/contract.py`, `model/package.py`, `model/architectures.py` | kontrakt `[B, L, F] → [B]`, wersjonowany pakiet (manifest + SHA-256), rejestr architektur |
| Strategia | `strategy/features.py` | `FeaturePipeline`: dane z archiwów i live → `crypto_quant.universe.membership` i `research.serving.tcn_features.compute_tcn_features` (22 cechy, reżim z opóźnieniem 48 h, okna L = 24) |
| | `strategy/prediction.py` | `PredictionEngine`: ocena gotowych originów, jedna godzina na przebieg |
| | `strategy/signals.py` | `SignalEngine`: sesja jako jeden rosnący fold; origin t finalizowany w t + 2 h przez `prepare_futures`, `weights_from_support`, `weights_from_anchors`, `blend_targets`; `PortfolioEngine`: `desired_futures` (12 transz, origins u−13…u−2) |
| | `strategy/book.py` | `PaperBook`: stan księgi między restartami; krok godzinowy to `crypto_quant.execution.book_tracking.track_hour` (C13: limit obrotu, koszt 15 bp, wymuszone wyjście bez ceny) i `ObservedFunding` |
| | `strategy/trend.py`, `strategy/accounting.py` | rękaw B (TREND), produkt 0,669608·A + 0,330392·B, metryki, zatrzymanie ryzyka |
| Orkiestracja | `engine/orchestrator.py` | sesja, rozgrzewanie, cykl godzinowy (1 transakcja SQLite), idempotencja, stany |
| | `runtime.py` | wątek harmonogramu, blokada zapisującego, ponowienia danych, CATCH_UP, ERROR po 3 porażkach |
| | `engine/replay.py` | ten sam orkiestrator z `ReplayClock` na archiwach (`--resume`) |
| Trwałość | `storage/db.py` | SQLite WAL, migracje wersjonowane, `BEGIN IMMEDIATE`, tryb tylko-do-odczytu |
| API | `api/app.py`, `api/schemas.py` | FastAPI, GET (jedyny zapis: `PUT /api/v1/config/allocation`), koperta `{meta, data}`, OpenAPI |
| Weryfikacja | `parity.py` | etapy P1–P7 zgodności z backtestem → `docs/evidence/parity.json` |
| Frontend | `frontend/src` | React 19 + TS, TanStack Query/Table, Router, Tailwind v4, shadcn/ui, ECharts; typy z OpenAPI |

## 2. Diagram komponentów

```mermaid
flowchart LR
  subgraph EXT[Źródła zewnętrzne - tylko odczyt]
    BREST[Binance REST\nspot + USDⓈ-M futures]
    BVIS[Binance Vision\nmetrics zip]
    ARCH[(Archiwa badawcze\ndata/raw - read-only)]
  end
  subgraph BE[Backend - proces Python]
    CL[BinanceClient]
    ACQ[DataAcquisition]
    LS[(LiveStore\nvar/market)]
    MD[DirectoryMarketData\n+ MarketReader]
    FP[FeaturePipeline]
    PKG[ModelPackage\nmanifest + checkpoint]
    PE[PredictionEngine]
    SE[SignalEngine]
    PFE[PortfolioEngine]
    PB[PaperBook]
    TR[TrendEngine]
    ORC[Orchestrator]
    RT[Runtime\nscheduler thread]
    DB[(SQLite WAL\nvar/paper_trading.sqlite3)]
    API[FastAPI\nGET /api/v1/*]
    RES[[crypto_quant + research.serving\nimported in place]]
  end
  subgraph FE[Frontend - przeglądarka]
    UI[React SPA\n6 widoków]
  end
  BREST --> CL
  BVIS --> CL
  CL --> ACQ --> LS
  ARCH --> MD
  LS --> MD
  MD --> FP --> PE --> SE --> PFE --> PB
  PKG --> PE
  MD --> PB
  FP --> TR
  RES -.-> FP & SE & PFE & PB & TR
  RT --> ORC
  ORC --> ACQ & FP & PE & SE & PFE & PB & TR
  ORC --> DB
  DB --> API --> UI
```

## 3. Przepływ danych

```mermaid
flowchart TD
  A[Świece 1h spot, 1d spot, 1h perp\nfunding, metrics Vision] -->|walidacja, deduplikacja,\nodrzucenie niezamkniętej świecy| B[(LiveStore Parquet\nappend-only)]
  A0[(Archiwa Vision\ndo 2026-11-01)] --> C
  B --> C[Widok rynku:\narchiwum ∪ live, as-of]
  C --> D[Uniwersum dnia\n+ panel cech 13 rang]
  C --> E[Cechy reżimu 9\nopóźnienie 48 h]
  D & E --> F[Okna L×F\nflagi gotowości]
  F --> G[Model TCN CPU\nwynik na aktywo]
  G --> H[Ranga w godzinie\n→ trwałość 72 h, siła]
  H --> I[Kwintyle + sizing\n+ B3 → blend 50/50]
  I --> J[12 rękawów:\ncel u = średnia decyzji u−13…u−2]
  J --> K[PaperBook: fill po close u,\nkoszt 15 bp, budżet obrotu,\nfunding zdarzeniowy]
  C --> K
  K --> L[Ledger godzinowy rękawa A]
  D --> M[TREND dzienny - rękaw B]
  L & M --> N[Produkt 0,67·A + 0,33·B\nkapitał stały, zwroty addytywne]
  N --> O{obsunięcie < −21,46 %?}
  O -->|tak| P[PAUSED: decyzje zapisywane,\nnie trafiają do portfela]
  L & N --> Q[(SQLite)] --> R[REST API] --> S[Dashboard]
```

## 4. Godzinowy cykl decyzyjny (sekwencja)

Wiersz/znacznik `u` = czas otwarcia świecy; świeca zamyka się w `u + 1h − 1 ms`. Cykl dla `u`
rusza w `u + 1h + 90 s` (grace), dane są ponawiane do `u + 1h + 50 min` (deadline); po deadline
cykl wykonuje się jako `CATCH_UP` bez transakcji (ceny NaN → zlecenia zablokowane).

```mermaid
sequenceDiagram
  autonumber
  participant S as Runtime (wątek harmonogramu)
  participant C as Clock
  participant A as DataAcquisition
  participant O as Orchestrator
  participant B as PaperBook
  participant F as FeaturePipeline + PredictionEngine
  participant G as SignalEngine / PortfolioEngine
  participant D as SQLite
  S->>C: sleep_until(u + 1h + grace)
  S->>A: ensure_data(u): spot 1d/1h, perp 1h, funding, metrics
  alt dane niekompletne i przed deadline
    A-->>S: DataNotReady → stan DEGRADED, ponowienie za 60 s
  else po deadline
    S->>O: run_cycle(u, CATCH_UP)
  end
  S->>O: run_cycle(u, LIVE)
  O->>D: czy cykl u już COMPLETED? (idempotencja)
  O->>B: step(u, cel(u), close[u], funding (C_{u−1}, C_u])
  O->>F: cechy dla u (dane z open_time ≤ u) → wyniki TCN
  O->>G: decyzja u (trwałość, kwintyle, blend) → rękaw dla u+2
  O->>D: BEGIN IMMEDIATE: predictions, signals, ledger, positions,<br/>orders, trades, funding, pending u+1, [zamknięcie dnia], cycle, book_state, app_state
  D-->>O: COMMIT (albo ROLLBACK + odtworzenie silników z bazy)
  O-->>S: COMPLETED → RUNNING / DEGRADED / PAUSED
```

## 5. Stany aplikacji

```mermaid
stateDiagram-v2
  [*] --> INITIALIZING
  INITIALIZING --> ERROR: niezgodny pakiet modelu,\nnaruszony pin SHA-256, inna sesja
  INITIALIZING --> WARMING_UP: nowa sesja
  INITIALIZING --> RUNNING: wznowienie sesji
  WARMING_UP --> WARMING_UP: brak historii (ponowienie)
  WARMING_UP --> READY: 73 h ocenione
  READY --> RUNNING: pierwszy cykl
  RUNNING --> DEGRADED: dane opóźnione / CATCH_UP / błąd cyklu
  DEGRADED --> RUNNING: cykl z kompletnymi danymi
  RUNNING --> PAUSED: obsunięcie produktu < próg
  DEGRADED --> ERROR: 3 kolejne nieudane cykle
  PAUSED --> PAUSED: decyzje rejestrowane, portfel wygasza się
```

## 6. Schemat przechowywania stanu (SQLite, migracje 1–2)

```mermaid
erDiagram
  sessions ||--|| app_state : "stan"
  sessions ||--o{ cycles : "cycle_id = sesja:stamp"
  sessions ||--o{ predictions : "(stamp, symbol)"
  sessions ||--o{ origins : "gotowość wejść"
  sessions ||--o{ signals : "p_mag, siła, kwintyl, wagi"
  sessions ||--o{ targets : "cel wiersza"
  sessions ||--o{ ledger : "wiersz godzinowy A"
  sessions ||--o{ positions : "po wierszu"
  sessions ||--|| book_state : "stan księgi (JSON)"
  sessions ||--o{ orders : "order_id = sesja:wiersz:symbol"
  orders ||--o| trades : "T:order_id"
  sessions ||--o{ funding_payments : "(stamp, symbol)"
  sessions ||--o{ trend_days : "rękaw B dziennie"
  sessions ||--o{ trend_positions : "wagi TREND"
  sessions ||--o{ equity_daily : "produkt, szczyt, obsunięcie"
  sessions ||--o{ events : "dziennik"
  sessions ||--o{ data_quality : "kontrole danych"
  sessions ||--o{ allocations : "podział TCN/TREND od dnia (migracja 2)"
```

Klucze są deterministyczne (identyfikator sesji + znacznik czasu + symbol), więc ponowne
przetworzenie tego samego zdarzenia nadpisuje identyczny wiersz zamiast go dublować. Cały cykl to
jedna transakcja `BEGIN IMMEDIATE`; jeżeli cokolwiek się nie powiedzie, następuje `ROLLBACK`, a
silniki w pamięci są odtwarzane z bazy (`Orchestrator._restore`), więc pamięć i baza nie rozjeżdżają się.
Schemat jest wersjonowany (`schema_migrations`); baza nowsza niż aplikacja jest odrzucana.

Dane rynkowe live leżą poza bazą: `var/market/{spot_1d,spot_1h,perp_1h,funding}/<SYMBOL>.parquet`
(kolumna `received_at`) i `var/market/metrics/<SYMBOL>/*.zip`. Archiwa badawcze są czytane wyłącznie do odczytu.

## 7. Architektura fizyczna

```mermaid
flowchart LR
  subgraph HOST[Komputer lokalny - 127.0.0.1]
    subgraph C1[kontener / proces backend :8000]
      U[uvicorn + FastAPI] --- W[wątek harmonogramu]
      W --- T[torch CPU, 1 wątek]
    end
    subgraph C2[kontener frontend :8080 / vite :5173]
      N[nginx / vite\nSPA + proxy GET /api]
    end
    V[(wolumen var:\nSQLite + Parquet)]
    R[(data/raw :ro)]
  end
  N -->|GET| U
  C1 --- V
  C1 --- R
  C1 -->|HTTPS, publiczne GET| X[api.binance.com\nfapi.binance.com\ndata.binance.vision]
```

Domyślnie wszystkie porty są wiązane do `127.0.0.1`. Jeden proces zapisuje bazę (blokada pliku
`*.sqlite3.lock`); proces API uruchomiony z `PT_RUN_SCHEDULER=false` serwuje dowolną bazę (np. replay) tylko do odczytu.

## 8. Inicjalizacja (cold start)

1. `shared_code.report()` — SHA-256 importowanych modułów `crypto_quant` i `research.serving`, zapisywane z sesją.
2. `load_package()` — manifest, SHA-256 checkpointu i manifestu, rejestr architektury, kontrakt; `verify_strategy()` porównuje `strategy.json` ze stałymi i regułami `crypto_quant` (stałe wprost, kwintyle, transze i proporcję mieszania przez uruchomienie na małym wejściu).
3. Nowa sesja: `S` = następna pełna godzina (lub `PT_SESSION_START`), kotwica łańcucha `S − 73 h`, start TREND `ceil(S, dzień)`.
4. Rozgrzewanie: pobranie brakującej historii (od końca archiwów, 2026-11-01) i ocena 73 godzin `[S−73h, S)` z **prawdziwych danych** — tak jak w backteście V1 (kotwica `S − 73 h`). Ostatnia godzina rozgrzewania (`S−1h`) jest gotowa dopiero po zamknięciu jej świecy, więc rozgrzewanie czeka do `S`.
5. `READY`, potem pierwszy cykl `S` w `S + 1h + 90 s`. Portfel buduje się od wiersza `S + 2h` (cel = średnia decyzji u−13…u−2; pełne 12 rękawów po 13 godzinach).

## 9. Ponowne uruchomienie

Proces czyta ostatnią sesję (lub `PT_SESSION_ID`), sprawdza, że pakiet modelu jest identyczny
(model_id, wersja, SHA-256 checkpointu i manifestu — inaczej odmowa), odtwarza `SignalEngine` z
tabeli `predictions`, `PortfolioEngine` z `signals` (bez decyzji z okresu wstrzymania) i
`PaperBook` z `book_state`, a następnie kontynuuje od `last_stamp + 1h`. Zaległe godziny są
wykonywane kolejno; po upływie deadline jako `CATCH_UP` (bez transakcji). Test
`test_restart_equals_uninterrupted_run` potwierdza, że ledger, sygnały, cele i kapitał po restarcie
są **bitowo** równe przebiegowi bez przerwy.

## 10. REST API (skrót; pełna specyfikacja: `/docs`, `/openapi.json`, `frontend/openapi.json`)

Wszystkie odpowiedzi `/api/v1/*` mają kopertę `{"meta": {...}, "data": ...}`; `meta` zawiera
`generated_at`, `session_id`, `snapshot_id`, `decision_id`, `decision_stamp`, `data_as_of`,
`freshness_seconds`, `model_id`, `model_version`, `state` i `units`. Czasy w ISO-8601 UTC (`Z`),
kwoty w USDT, wagi jako ułamki kapitału rękawa. Metryki niezdefiniowane (np. Sharpe < 30 dni) to `null`, nigdy 0.

| Endpoint | Parametry | Zawartość |
|---|---|---|
| `GET /health` | — | proces żyje, stan |
| `GET /ready` | — | 200 w READY/RUNNING/DEGRADED/PAUSED, 503 w INITIALIZING/WARMING_UP/ERROR |
| `GET /api/v1/system/status` | — | stan, powód, heartbeat, następny cykl, liczniki cykli, sesja, `scheduler_running`, zbiory danych |
| `GET /api/v1/system/cycles` | `limit, offset, include_warmup` | historia cykli (rodzaj, czasy, liczności, powód, błąd) |
| `GET /api/v1/system/data-quality` | `history` | ostatnia kontrola każdego zbioru |
| `GET /api/v1/system/events` | `limit, offset, level` | dziennik zdarzeń |
| `GET /api/v1/model` | — | tożsamość pakietu, architektura, cechy, trening, `synthetic`, SHA-256 kodu strategii (`shared_code`) |
| `GET /api/v1/ranking/latest` | — | ostatni ranking: wynik, ranga, trwałość, siła, wykonalność, waga |
| `GET /api/v1/ranking/history` | `symbol, from, to, limit, offset` | historia rang |
| `GET /api/v1/universe` | — | członkowie, gotowość, przyczyny niegotowości |
| `GET /api/v1/signals/latest` | — | sygnały decyzji |
| `GET /api/v1/portfolio` | — | kapitał, rękawy, ekspozycja, gotówka |
| `GET /api/v1/portfolio/positions` | — | pozycje A i B |
| `GET /api/v1/portfolio/target` | — | cel następnego wiersza vs obecne wagi |
| `GET /api/v1/portfolio/exposure` | `hours` | długie/krótkie/netto w czasie |
| `GET /api/v1/orders` | `status, symbol, limit, offset` | zlecenia (PENDING/FILLED/PARTIAL/BLOCKED) |
| `GET /api/v1/trades` | `symbol, limit, offset` | symulowane transakcje |
| `GET /api/v1/performance` | — | metryki produktu i rękawów, koszty, funding, punkt odniesienia V1 |
| `GET /api/v1/performance/equity` | — | krzywa dzienna (zamknięte dni) i godzinowa rękawa A |
| `GET /api/v1/performance/drawdown` | — | obsunięcie produktu |
| `GET /api/v1/performance/costs` | — | dzienny rozkład: cena, funding, koszty |
| `GET /api/v1/config/allocation` | — | podział kapitału TCN/TREND: dziś, oczekujący, domyślny, historia, `editable` |
| `PUT /api/v1/config/allocation` | body `{tcn_share: 0..1}` | nowy podział od następnego dnia UTC; 409 dla bazy tylko do odczytu, 422 poza [0, 1] |

Poza `PUT /api/v1/config/allocation` nie istnieje żaden endpoint POST/PUT/PATCH/DELETE (test
`test_only_get_routes_exist`, e2e `the API is read-only`); CORS dopuszcza tylko GET, nginx przepuszcza PUT
wyłącznie pod ten adres. Podział kapitału: `strategy/allocation.py` (dzień rozliczany podziałem obowiązującym
w tym dniu; zmiana od następnego dnia UTC; kwoty USDT rękawów liczone kapitałem danego dnia).

## 11. Frontend

SPA w języku angielskim, ciemny motyw, odświeżanie przez polling (15 s; model bez pollingu). Widoki:
Overview, Ranking, Portfolio, Trades, Performance, Model & system, Configuration (podział kapitału
TCN/TREND — jedyny formularz). Typy żądań/odpowiedzi są
generowane z OpenAPI (`npm run gen:api`). Nagłówek pokazuje tytuł widoku i jedną linię stanu: w sesji
live stan aplikacji, czas ostatniego cyklu i odliczanie do następnego (oraz ostrzeżenie o nieświeżych danych);
dla bazy serwowanej tylko do odczytu — znacznik `Replay` lub `Demo data` i zakres zapisu, bez odliczania.
Pasek 48 ostatnich cykli z legendą jest w widoku Model & system. Brak danych to „—”, nie 0; błąd odświeżenia
zostawia ostatnie dane z ostrzeżeniem.
