# FINAL_IMPLEMENTATION_REPORT — aplikacja paper trading TCN_L24

Data raportu: 2026-12-06. Lokalizacja: `C:\Users\kamil\thesis\paper_trading\` (wszystkie zmiany w working
tree, bez `git add/commit/push`). Specyfikacja: `PAPER_TRADING_APP_TASK.md`.

> **Aktualizacja 2026-12-07.** Kopie `research/xsec`, `research/alloc`, `research/port_opt`,
> `research/tcn_l24_final_2026/{causal_*, regime}` i `backend/paper_trading/vendor/` usunięto: backend
> wywołuje bezpośrednio `crypto_quant` (uniwersum, persistence, sizing, blend, księga C13, funding, TREND)
> i `research.serving` (cechy TCN). Reguły, którymi `crypto_quant` różni się od V1 (remisy, wymuszone
> wyjście bez ceny, sesja jako jeden rosnący fold), i nowe wyniki parity opisuje
> `BACKTEST_LIVE_PARITY_REPORT.md`. Opisy kodu `vendor/` i `research.*` poniżej dotyczą stanu z 2026-12-06;
> sesji zapisanej przez tamtą wersję nie da się wznowić.

Oznaczenia statusu używane w raporcie:
**ZWERYFIKOWANE** — zaimplementowane i potwierdzone testem lub uruchomieniem z zapisanym dowodem;
**CZĘŚCIOWO** — zaimplementowane, potwierdzone tylko w części zakresu;
**ZABLOKOWANE** — nie dało się zweryfikować z przyczyn zewnętrznych (podane dowody);
**NIEWYKONANE** — nie zrealizowano.

## 1. Zakres zrealizowanego zadania

Zbudowano kompletną lokalną aplikację paper trading dla zatwierdzonej strategii
`TCN_L24_B3_TREND_PRODUCT` (wariant wykonania `TCN_L24_CAUSAL_EXECUTION_V1`): backend FastAPI z
harmonogramem godzinowym, integracją rzeczywistego modelu TCN, akwizycją publicznych danych Binance,
symulacją wykonania i trwałym stanem w SQLite; frontend React/TypeScript z siedmioma widokami po
angielsku (w tym konfiguracja podziału kapitału TCN/TREND); tryb replay; narzędzia weryfikacji zgodności z backtestem; testy na wszystkich poziomach;
dokumentację. Aplikacja **nie** ma żadnej ścieżki składania prawdziwych zleceń.

| Obszar | Status |
|---|---|
| Backend (API, orkiestrator, harmonogram, stany) | ZWERYFIKOWANE |
| Integracja rzeczywistego checkpointu TCN | ZWERYFIKOWANE |
| Wersjonowane pakiety modeli i wymienność | ZWERYFIKOWANE (modele syntetyczne, nietrenowane) |
| Akwizycja danych Binance (REST + Vision) | ZWERYFIKOWANE (testy offline + realna synchronizacja) |
| Inicjalizacja z prawdziwej historii | ZWERYFIKOWANE (replay i live, §17) |
| Automatyczne cykle godzinowe live | ZWERYFIKOWANE (§17) |
| Symulacja wykonania i rozliczenie | ZWERYFIKOWANE (bitowo vs backtest) |
| Trwałość, restart, idempotencja | ZWERYFIKOWANE |
| Tryb replay | ZWERYFIKOWANE (październik 2026) |
| REST API + OpenAPI | ZWERYFIKOWANE |
| Frontend (7 widoków) | ZWERYFIKOWANE w Chrome (replay, demo, live — §17) |
| Konfiguracja podziału kapitału TCN/TREND | ZWERYFIKOWANE (§13a) |
| Docker Compose | ZWERYFIKOWANE: obrazy zbudowane, stos uruchomiony, healthcheck, proxy tylko do odczytu, UI (§18) |
| Testy jednostkowe, integracyjne, e2e | ZWERYFIKOWANE (§14) |
| Zgodność z backtestem | ZWERYFIKOWANE (§15) |
| Audyt przyczynowości i regresji | ZWERYFIKOWANE (§16) |
| Dokumentacja i zrzuty ekranu | ZWERYFIKOWANE |

## 2. Końcowa architektura

Szczegóły i diagramy Mermaid: `ARCHITECTURE.md` (komponenty, przepływ danych, sekwencja cyklu, stany,
schemat bazy, architektura fizyczna). W skrócie: jeden proces backendu (uvicorn + wątek harmonogramu,
inferencja na CPU w 1 wątku), SQLite w trybie WAL na stan aplikacji, Parquet append-only na dane live,
frontend jako statyczna SPA (Vite preview lub nginx) z proxy dla GET (oraz PUT jednego ustawienia, §13a). Moduły:
`clock`, `market/{binance,store,acquisition,sources,reader}`, `model/{contract,package,architectures,testing}`,
`strategy/{features,prediction,signals,book,trend,accounting,allocation,config}`, `engine/{orchestrator,replay}`,
`runtime`, `storage/db`, `api/{app,schemas}`, `parity`, `live_check`, `vendor`.

## 3. Najważniejsze decyzje projektowe

| Decyzja | Uzasadnienie |
|---|---|
| Wywoływać kod badawczy zamiast go przepisywać (`research.*` + zamrożone `vendor/` z pinami SHA-256) | jedyny sposób na zgodność bitową z backtestem i brak zmiany strategii |
| Silniki przyrostowe (godzina po godzinie) jako cienkie opakowania funkcji wsadowych | cykl live przetwarza jedną godzinę, a wynik musi być równy backtestowi (P3–P4 bitowo) |
| Jeden kod cyklu dla live, replayu i testów; różni się tylko zegar i źródło danych | parity replayu przenosi się na live; testy deterministyczne |
| SQLite (WAL), jedna transakcja na cykl, klucze deterministyczne | atomowość, idempotencja, brak serwera bazy; wystarczające dla 1 zapisującego |
| Parquet append-only z `received_at` dla danych live, osobno od archiwów | archiwa nienaruszone; audyt późno dostarczonych danych |
| Rozgrzewanie na 73 h prawdziwej historii, sesja od pełnej godziny | identycznie jak kotwica `S − 73 h` w backteście V1 |
| CATCH_UP bez transakcji po 50 min | brak „handlu wstecz” informacją zebraną po fakcie |
| CPU, 1 wątek | determinizm i prostota wdrożenia; różnica vs GPU ≤ 10⁻⁶ bez zmiany rankingu |
| Tylko GET w API (poza jednym ustawieniem: podział kapitału), porty na 127.0.0.1, brak kluczy | wymóg bezpieczeństwa: brak jakiejkolwiek ścieżki prawdziwego handlu |
| Zmiana podziału kapitału od następnego dnia UTC | dzień rozliczany jednym podziałem; brak przeliczeń wstecz; sesja działa bez restartu |
| Polling (15 s) zamiast WebSocket | dane zmieniają się raz na godzinę; prostsze i odporne |
| `null` zamiast 0 dla metryk niezdefiniowanych, Sharpe od 30 dni | rzetelna prezentacja krótkich prób |

## 4. SOLID i wzorce projektowe

Opis z przykładami: `THESIS_INTEGRATION_GUIDE.md` §7. Najważniejsze: pojedyncza odpowiedzialność modułów;
rozszerzalność przez rejestr architektur (otwarte/zamknięte); wymienność zegarów i modeli (Liskov,
potwierdzona testami); wąskie interfejsy (`score()`, koperta API); wstrzykiwanie zależności do
orkiestratora i klienta HTTP. Wzorce: adapter, rejestr/fabryka, strategia (zegary), repozytorium,
unit of work (cykl = transakcja), maszyna stanów, metoda szablonowa cyklu.

## 5. Współdzielenie logiki backtestu i paper tradingu

Sygnały (`trwałość 72 h`, kwintyle, B3, blend), rękawy, księga (`CausalFundingEvents`, budżet obrotu,
koszt), TREND (`causal_trend.replay`) i akumulacja produktu pochodzą z modułów
`research/tcn_l24_final_2026`, `research/xsec` i plików `vendor/` (TCNRankNet, builder okien, silnik TREND,
rdzeń forward) — sprawdzanych SHA-256 przy każdym starcie (`verify-vendor`, test `test_vendored_files_match_pins`).
Przy starcie `strategy.json` pakietu jest porównywany ze stałymi kodu badawczego (`verify_strategy`).
Dowód zgodności: §15.

## 6. Integracja modelu predykcyjnego

Pakiet `model_packages/tcn_l24_repaired_final_pre2026`: manifest (tożsamość, architektura TCNRankNet,
22 cechy, L = 24, preprocessing, trening, proweniencja), checkpoint skopiowany bez zmian
(SHA-256 `a0202de5…7ffcc2` = oryginał z `artifacts/tcn_l24_final_2026_equity1/checkpoint`) i `strategy.json`.
Ładowanie: walidacja manifestu, weryfikacja SHA-256, `load_state_dict(strict=True)`, test dymny kontraktu.
Wymiana modelu: rejestr architektur + nowy pakiet, bez zmian strategii (`MODEL_INTEGRATION.md`).
Testy: `test_final_package_loads_and_scores`, `test_incompatible_packages_are_refused` (5 wariantów),
`test_checkpoint_that_does_not_fit_the_architecture_is_refused`, `test_strategy_mismatch_is_refused`,
testy wymienialności (MLP L12/9 cech, GRU L36/permutacja cech, TCN L16) — modele syntetyczne
oznaczone `synthetic: true`, `trained: false`.

## 7. Pozyskiwanie bieżących danych

`BinanceClient` korzysta wyłącznie z publicznych endpointów: `/api/v3/klines`, `/api/v3/exchangeInfo`,
`/api/v3/time` (spot), `/fapi/v1/klines`, `/fapi/v1/exchangeInfo`, `/fapi/v1/fundingRate`,
`/fapi/v1/fundingInfo`, `/fapi/v1/time` (USDⓈ-M) oraz dziennych archiwów metrics z `data.binance.vision`.
Mechanizmy: budżet wagi (50 % limitu, nagłówki `X-MBX-USED-WEIGHT`), ponowienia z wykładniczym backoffem
dla 429/418/5xx/timeoutów z respektowaniem `Retry-After` (maks. 4 próby), brak ponowień dla 4xx,
paginacja, walidacja schematu i typów (`validate_klines`, `validate_funding`), odrzucanie świecy niezamkniętej
względem czasu serwera, deduplikacja i licznik konfliktów w magazynie append-only, synchronizacja
przyrostowa, wykrywanie luk i raport jakości per zbiór (`OK / DEGRADED / STALE / ERROR`, widoczny w API i UI).
Testy (offline, fałszywa sesja HTTP): 10 testów w `test_market.py`. Realne pobranie: §17.

## 8. Inicjalizacja

Weryfikacja plików zamrożonych i pakietu → sesja (`S` = następna pełna godzina, kotwica `S − 73 h`,
start TREND `ceil(S, dzień)`) → pobranie brakującej historii (archiwa kończą się 2026-11-01; reszta z REST
i Vision) → ocena 73 godzin `[S − 73 h, S)` z prawdziwych danych → `READY` → pierwszy cykl `S` o
`S + 1 h + 90 s`. Rozgrzewanie czeka, aż zamknie się świeca `S − 1 h`. Test: `test_warm_up_then_cycles`.

## 9. Cykl decyzyjny

Opis i diagram sekwencji: `ARCHITECTURE.md` §4. Cykl dla `u` startuje o `u + 1 h + 90 s`, sprawdza
kompletność danych (ponowienia co 60 s do 50. minuty), a następnie w jednej transakcji: rozlicza wiersz
księgi `u` (cel = średnia decyzji `u−13…u−2`, wykonanie po cenie zamknięcia perp `u`, funding
`(C_{u−1}, C_u]`), liczy cechy i wyniki modelu dla `u`, podejmuje decyzję `u`, zapisuje predykcje,
ranking, sygnały, zlecenia, transakcje, pozycje i stan księgi, a po zamknięciu dnia — TREND, produkt i
kontrolę zatrzymania ryzyka. Cykl ukończony nie jest powtarzany; po deadline działa jako CATCH_UP bez transakcji.

## 10. Symulowana realizacja transakcji

Zlecenia powstają z różnicy między celem a pozycją; wykonanie po cenie zamknięcia perp wiersza, koszt
15 pb od wartości obrotu, budżet obrotu 24/rok (część zleceń może być wykonana częściowo — `PARTIAL`),
brak ceny → `BLOCKED` (pozycja pozostaje), funding zdarzeniowy, księgowanie na stałym kapitale
referencyjnym 10 000 USDT (zwroty addytywne, produkt 0,669608·A + 0,330392·B). Kolumny księgi są bitowo
równe backtestowi (P4).

## 11. Trwałość stanu

SQLite (migracje wersjonowane, WAL, `BEGIN IMMEDIATE`, blokada zapisującego), 17 tabel (sesje, stan,
cykle, origins, predykcje, uniwersum, sygnały, cele, księga, pozycje, stan księgi, zlecenia, transakcje,
funding, TREND, kapitał dzienny, zdarzenia, jakość danych). Odtworzenie po restarcie i po wyjątku z bazy;
restart bitowo równy pracy ciągłej (`test_restart_equals_uninterrupted_run`). Schemat: `ARCHITECTURE.md` §6.

## 12. REST API

21 endpointów GET pod `/api/v1` + `/health` + `/ready`, koperta `{meta, data}` (sesja, migawka, decyzja,
świeżość, model, stan, jednostki), paginacja i filtry, OpenAPI pod `/docs` i w `frontend/openapi.json`.
Tabela endpointów: `ARCHITECTURE.md` §10. Jedyny zapis to `PUT /api/v1/config/allocation` (podział kapitału
TCN/TREND, §13a); poza nim brak POST/PUT/PATCH/DELETE (405) — test `test_only_get_routes_exist`
i e2e `the API is read-only`. Żaden endpoint nie składa zleceń.

## 13. Interfejs użytkownika

Siedem widoków (Overview, Ranking, Portfolio, Trades, Performance, Model & system, Configuration), ciemny motyw, język
angielski (zmiana z polskiego na prośbę użytkownika 2026-12-06, razem z uproszczeniem nagłówka i panelu bocznego), czasy UTC, polling 15 s, sortowane/filtrowane/paginowane tabele (TanStack Table), wykresy ECharts,
oznaczenia sesji replay/demo i bazy tylko do odczytu, stany ładowania/błędu/braku danych („—” zamiast 0),
układ responsywny do 390 px. Typy generowane z OpenAPI. Zrzuty: `docs/screenshots/`.

## 13a. Konfiguracja podziału kapitału TCN / TREND

Dodane na prośbę użytkownika 2026-12-06. Widok **Configuration** pozwala ustawić, jaka część kapitału
(10 000 USDT) jest zarządzana przez rękaw TCN (A), a jaka przez rękaw TREND (B) — od całkowitego
wyłączenia TREND (TCN 100 %) po dowolne proporcje.

* **Domyślnie** obowiązuje podział zatwierdzonego produktu z pakietu modelu (0,669608 / 0,330392); każda
  sesja zapisuje go przy utworzeniu (`allocations`, źródło `package`), a bazy sprzed tej zmiany dostają go
  przy migracji 2. Bez zmian użytkownika wszystkie wyniki są identyczne jak wcześniej (parity P1–P7 nadal obowiązuje).
* **Zmiana obowiązuje od następnego dnia UTC** (00:00), bez restartu sesji. Dzień zawsze rozlicza się jednym
  podziałem: `produkt(d) = w_A(d)·A(d) + w_B(d)·B(d)`. Dni już rozpoczęte nie są nigdy przeliczane wstecz.
  Ponowne ustawienie podziału obowiązującego dziś anuluje oczekującą zmianę.
* **Decyzje rękawów się nie zmieniają**: wagi, zlecenia i budżet obrotu są ułamkami kapitału rękawa.
  Podział skaluje kwoty USDT rękawów (zlecenia, transakcje, P&L, koszty, funding — liczone kapitałem danego
  dnia) oraz ich udział w produkcie, a przez produkt — obsunięcie i próg zatrzymania −21,46 %. Rękaw z
  udziałem 0 % liczy się dalej (jego wynik jest widoczny), ale nie wpływa na produkt.
* **API**: `GET /api/v1/config/allocation` (podział dziś, oczekujący, domyślny, historia, `editable`) i
  `PUT /api/v1/config/allocation` z `{"tcn_share": 0..1}`. To jedyny zapis w API. Baza serwowana tylko do
  odczytu (replay, demo, archiwum) odpowiada 409; udział spoza [0, 1] — 422. CORS dopuszcza tylko GET, więc
  zmiana jest możliwa tylko z własnego pochodzenia aplikacji; serwer nasłuchuje na 127.0.0.1, a nginx
  przepuszcza PUT wyłącznie pod ten adres. Każda zmiana trafia do dziennika zdarzeń (`ALLOCATION`).
* **Interfejs**: pasek bieżącego podziału z kwotami, suwak i pole udziału TCN (Trend = reszta), przyciski
  „Default” i „TCN only”, informacja o dniu wejścia w życie, oczekująca zmiana z przyciskiem „Cancel change”,
  tabela historii zmian; oznaczenie `custom split`, gdy podział różni się od zatwierdzonego.
* **Zastrzeżenie interpretacyjne**: wynik przy innym podziale nie jest wynikiem zatwierdzonego produktu
  z backtestu V1; próg zatrzymania został zatwierdzony dla podziału domyślnego.
* **Testy**: `tests/test_allocation.py` (walidacja, wejście w życie od następnego dnia — produkt dnia,
  kwoty transakcji równe `traded · K0 · w_A(d)`, TREND 0 % bez wpływu na produkt, anulowanie, migracja
  bazy ze schematu 1, odmowa 409 dla bazy tylko do odczytu), `test_api.py::test_only_get_routes_exist`
  (jedyny zapis to ten adres), Playwright `configuration shows the capital split…`; zapis, anulowanie,
  przecinek dziesiętny i wartość spoza zakresu sprawdzone ręcznie w przeglądarce na zapisywalnym serwerze
  testowym (`python -m tests.e2e_server --port 8021 --writable`).

## 14. Wyniki testów

Przebiegi z 2026-12-06 (wszystkie zakończone sukcesem):

| Zestaw | Wynik |
|---|---|
| pytest backend (`backend/tests`, w tym 6 testów na prawdziwych archiwach) | **70 passed** (273,9 s, po dodaniu podziału kapitału): API 7, podział kapitału 4, silniki 6, wymienność 8, infrastruktura 9, rynek 10, orkiestrator 9, parity 6, vendor/kontrakt 11 |
| TypeScript `tsc -b --noEmit` | 0 błędów |
| oxlint | 0 błędów, 7 ostrzeżeń (fast-refresh, nie dotyczą poprawności) |
| Vitest + RTL | **30 passed** (3 pliki) |
| Playwright (Chrome, desktop 1440×900 + mobile) | **9 passed** (24,9 s) |
| Kontrola odtworzenia sesji live (`live-check`) | **PASS**: 77 godzin (w tym 2 cykle LIVE), wyniki bitowo, 0 spóźnionych wierszy (§17) |
| Migawka chronionych plików `--verify` | 97 plików, 0 zmian |

## 15. Porównanie z backtestem

Pełny raport: `BACKTEST_LIVE_PARITY_REPORT.md`, dowód: `docs/evidence/parity.json`.

| Etap | Wynik | Status |
|---|---|---|
| P1 tensory wejściowe (10 dni × 24 h) | bitowo | PASS |
| P2 wyniki CPU vs GPU | max \|Δ\| 6,0·10⁻⁷, korelacja rang ≥ 0,99999999 | PASS |
| P3 sygnały (194 517 wierszy, I–X 2026) | bitowo | PASS |
| P4 cele i 23 kolumny księgi (7 296 h) | bitowo | PASS |
| P5a replay aplikacji, październik, wyniki z archiwum | ≤ 3,3·10⁻¹⁶ | PASS |
| P5b replay aplikacji, październik, wyniki z modelu CPU | wagi ≤ 3,1·10⁻⁸, 0 zmian znaku, księga ≤ 8,7·10⁻⁸ | REPORTED (wyjaśnione) |
| P6 TREND (304 dni) | 1,0·10⁻¹⁶ | PASS |
| P7 produkt (304 dni) | 1,3·10⁻¹⁶; +21,70 %, Sharpe 2,198 | PASS |

## 16. Audyt przyczynowości

Pełny raport: `CAUSALITY_AND_REGRESSION_AUDIT.md`. Zegary decyzji/wykonania udokumentowane; strażnik as-of
w warstwie danych przetestowany na rynku syntetycznym i na prawdziwym pipeline cech (zegar 11:00 —
cechy dla 10:00 budują się bitowo jak bez strażnika; zegar 10:59 — `FutureReadError`); budowa blokiem =
budowa godzinowa; brak użycia etykiet; prefiks TREND = pełny przebieg; restart/idempotencja/rollback
przetestowane; migawka 97 chronionych plików: 0 zmian. Wykryte i naprawione błędy (6) wraz z testami regresyjnymi.

## 17. Działanie na rzeczywistych danych rynkowych

**Status: ZWERYFIKOWANE** — sesja live działa na bieżących danych Binance; pierwszy cykl LIVE wykonał się
automatycznie, a jego predykcje zostały niezależnie odtworzone bitowo. Wyniki live są prospektywne, ale
obejmują kilka godzin i nie mają znaczenia statystycznego.

Przebieg (2026-12-06, UTC):

| Czas | Zdarzenie |
|---|---|
| 14:10 | utworzenie sesji `S20261206T15Z-TCN_L24_REPAIRED_FINAL_P` (tryb `live`, start S = 15:00, kotwica 2026-12-03 14:00); realna synchronizacja: spot 1d (536 symboli), spot 1h (86), perp 1h (37), metrics BTC/ETH (73 dzienne archiwa) |
| 15:02 | `WARMUP_DONE`: 73 godziny historii ocenione (4 bloki dzienne), stan `READY` |
| ok. 15:16 – 17:52 | proces backendu zatrzymany z zewnątrz (zamknięcie serwerów podglądu przez środowisko) |
| 17:52 | ponowne uruchomienie: `SESSION_RESTORED` (3 682 predykcje odtworzone z bazy) |
| 17:53 – 17:54 | godziny 15:00 i 16:00 wykonane jako `CATCH_UP` (dane po terminie 50 min) — bez transakcji, zgodnie z projektem (§9); stan `DEGRADED` z jawnym powodem |
| 18:01:42 – 18:01:49 | **pierwszy cykl LIVE** (świeca 17:00): uniwersum 53, gotowe 52, ocenione 52, sygnały 22, zlecenia 22 (14 długich, 8 krótkich), czas 6,4 s |
| 18:46 | restart backendu w celu wdrożenia podziału kapitału (§13a): sesja wznowiona, migracja 2 zapisała podział domyślny |
| 19:02:03 – 19:02:10 | **drugi cykl LIVE** (świeca 18:00, nowy kod): ocenione 52, 22 zlecenia `PARTIAL`, ekspozycja brutto TCN 0,27 % → 0,55 % (kolejny krok budżetu obrotu) |

Obserwacje:

* **Zlecenia częściowe.** Wszystkie 22 zlecenia pierwszego cyklu mają status `PARTIAL`: budżet obrotu
  strategii (24 obroty rocznie, czyli 24/8 760 kapitału na godzinę) ogranicza zmianę ekspozycji w jednej
  godzinie, więc portfel dochodzi do celu stopniowo. Ekspozycja brutto sleeve’a TCN po pierwszym cyklu
  ≈ 0,27 %, kapitał 9 999,97 USDT (koszt transakcyjny 15 pb). To zachowanie strategii, nie błąd.
* **Stan DEGRADED.** Zbiór `spot_1h` ma 86/87 kompletnych symboli: dla `SNDKBUSDT` Binance zwrócił świecę
  2026-11-20 00:00 o skróconym interwale (open 1795132800000, close 1795134599999, 30 min). Walidator
  odrzuca całą partię symbolu („close_time does not match the interval”), więc symbol jest wykluczany
  z oceny, a stan sesji to `DEGRADED` z podanym powodem. Pozostałe 52 aktywa są oceniane normalnie.
* **Kontrola odtworzenia (`live-check`)** — `docs/evidence/live_check.json`, 19:09 UTC (po wdrożeniu §13a i
  drugim cyklu; pierwszy przebieg o 18:14 dla 76 godzin także PASS): baza otwarta tylko do
  odczytu, cechy każdej z 77 ocenionych godzin (WARMUP 73, CATCH_UP 2, PROSPECTIVE 2) zbudowane od nowa
  z zapisanych danych i ocenione tym samym pakietem: wszystkie origins/flagi gotowości identyczne, wszystkie
  wyniki identyczne bitowo (max |Δ| = 0), 0 z 5 436 662 wierszy spot 1h otrzymanych po rozpoczęciu
  obliczeń danej godziny (brak informacji z przyszłości). Status **PASS**.
* Dashboard pokazuje dane sesji live z backendu (zrzuty `docs/screenshots/live-*.png`: przegląd, ranking,
  portfel, transakcje, wyniki, model i system, widok mobilny).

## 18. Instrukcja uruchomienia

Pełna instrukcja: `README.md` (lokalnie i w Dockerze, konfiguracja, replay, parity, testy). Skrót:

```powershell
cd paper_trading\backend; uv sync; $env:PT_VAR_DIR = "..\var\live"; .venv\Scripts\python.exe -m paper_trading serve --port 8000
```

```powershell
cd paper_trading\frontend; npm ci; npm run build; $env:PT_BACKEND_URL = "http://127.0.0.1:8000"; npx vite preview --host 127.0.0.1 --port 4173
```

**Docker Compose — ZWERYFIKOWANE (2026-12-06).** Po uruchomieniu Docker Desktop (Docker Engine 29.9.3)
`docker compose build` zbudował oba obrazy (backend 3,24 GB: python:3.14-slim, uv, torch CPU; frontend
94,9 MB: node:22 → nginx 1.29), a `docker compose up -d` uruchomił stos. Lokalna sesja live zajmowała port 8000,
dlatego porty hosta są konfigurowalne (`PT_API_PORT`, `PT_WEB_PORT`; domyślnie 8000 i 8080) i stos
uruchomiono poleceniem `$env:PT_API_PORT = "8001"; docker compose up -d`. Sprawdzono:

* healthcheck kontenera backendu: `healthy`; proces działa jako użytkownik bez uprawnień root (`uid=10001(paper)`);
* `/health` 200 bezpośrednio (8001) i przez nginx (8080); `/ready` 503 w czasie rozgrzewania (zgodnie z projektem);
* tylko odczyt: POST/PUT/DELETE na `/api/v1/orders` → 403 w nginx (`limit_except GET`), 405 w backendzie;
* SPA w nginx: `/` i trasy klienta (`/portfolio`) → 200; UI w przeglądarce pokazuje stan sesji kontenera;
* kontener założył **własną** sesję live (`S20261206T19Z-…`) we własnym wolumenie `paper-var`, pobrał bieżące
  dane Binance do wolumenu (archiwa badawcze tylko do odczytu) i rozpoczął rozgrzewanie; rozgrzewanie zakończyło się o 19:04 UTC (73 h ocenione, stan `READY`, `/ready` 200; pierwszy cykl sesji kontenera wypada o 20:01:30 UTC);
* zużycie pamięci backendu w kontenerze 0,3–0,6 GB w czasie rozgrzewania;
* po przebudowie obrazów z funkcją podziału kapitału (§13a, `docker compose up -d --build`) sesja kontenera
  wznowiła się z wolumenu (`SESSION_RESTORED`, 3 690 predykcji, `READY`), migracja 2 zapisała podział domyślny;
  przez nginx: `GET /api/v1/config/allocation` 200 (`editable: true`), `PUT` z `tcn_share = 1.5` → 422
  (proxy przepuszcza PUT, backend waliduje), PUT/POST na inne adresy → 403, zapytanie CORS z obcego
  pochodzenia → 400 (dozwolone tylko GET); widok Configuration działa w przeglądarce.

Sesja w kontenerze jest niezależna od lokalnej sesji `S20261206T15Z-…` (osobna baza i dane); wyniki obu
sesji nie są łączone. Zatrzymanie: `docker compose down` (wolumen zostaje; `down -v` usuwa stan sesji).

## 19. Znane ograniczenia i status kryteriów akceptacji

| # | Kryterium | Status |
|---|---|---|
| 1 | uruchomienie wg dokumentacji | ZWERYFIKOWANE lokalnie i w Docker Compose (§18) |
| 2 | rzeczywisty checkpoint | ZWERYFIKOWANE |
| 3 | pozyskanie i walidacja danych bieżących | ZWERYFIKOWANE (realna synchronizacja + testy) |
| 4 | inicjalizacja historii | ZWERYFIKOWANE (testy, replay; live: 73 h rozgrzewki, §17) |
| 5 | automatyczne cykle | ZWERYFIKOWANE (testy, replay; live: CATCH_UP po restarcie i cykl LIVE 17:00, §17) |
| 6 | predykcje i ranking | ZWERYFIKOWANE (replay X 2026, P2/P5b; live: 52 aktywa, `live-check` PASS) |
| 7 | pozycje docelowe | ZWERYFIKOWANE (P4) |
| 8 | symulacja transakcji i rozliczenie | ZWERYFIKOWANE (P4, P5) |
| 9 | stan po restarcie | ZWERYFIKOWANE |
| 10 | brak ponownego rozliczenia | ZWERYFIKOWANE |
| 11 | udokumentowane API | ZWERYFIKOWANE (tylko odczyt poza ustawieniem podziału kapitału, §13a) |
| 12 | dashboard z danych backendu | ZWERYFIKOWANE (replay, demo, live; Playwright + przeglądarka) |
| 13 | braki danych i błędy | ZWERYFIKOWANE |
| 14 | wymiana modelu | ZWERYFIKOWANE (modele syntetyczne) |
| 15 | testy | ZWERYFIKOWANE (§14) |
| 16 | zgodność z backtestem | ZWERYFIKOWANE |
| 17 | przyczynowość i regresja | ZWERYFIKOWANE |
| 18 | dokumentacja i raport | ZWERYFIKOWANE |
| 19 | artefakty nienaruszone | ZWERYFIKOWANE |
| 20 | brak prawdziwych zleceń | ZWERYFIKOWANE |

Ograniczenia:

* Dane live nie mają referencji badawczej (dane od 2026-11-01 są zarezerwowane dla protokołu forward_shadow;
  aplikacja ich nie dotyka, a własne dane live trzyma w `paper_trading/var/live`). Zgodność dla live wynika
  z tego samego kodu i z kontroli odtworzenia (`live-check`).
* Okres live jest krótki: wyniki live nie mają znaczenia statystycznego; metryki zależne od długości próby
  są `null` przed 30 dniami.
* Symulacja wykonania jest uproszczona tak jak w backteście (cena zamknięcia, stały koszt 15 pb, bez
  głębokości rynku, poślizgu zależnego od wielkości i opóźnień giełdy).
* Metrics Binance (cechy reżimu) są publikowane w dziennych archiwach Vision z opóźnieniem; model używa ich
  z opóźnieniem 48 h, więc to nie blokuje cykli, ale cecha `metrics_available` może przez krótki czas wynosić 0.
* Jeden proces zapisujący; brak uwierzytelniania API (dostęp tylko z `127.0.0.1`).
* Inferencja CPU różni się od zarchiwizowanych wyników GPU o ≤ 10⁻⁶ (ranking bez zmian).
* Walidacja danych odrzuca całą partię symbolu przy jednej wadliwej świecy (przypadek `SNDKBUSDT`, §17):
  symbol wypada z uniwersum do czasu naprawy danych zamiast utraty jednej świecy.

## 20. Rekomendacje dalszego rozwoju

1. Dodać CI budujące obrazy Docker i uruchamiające testy offline.
2. Prowadzić sesję live przez co najmniej kilka tygodni i okresowo uruchamiać `live-check`; po zakończeniu
   protokołu forward_shadow porównać wyniki live z jego wynikami.
3. Dodać powiadomienia (np. e-mail) o przejściu do DEGRADED/ERROR/PAUSED.
4. Rozszerzyć model kosztów (poślizg zależny od wolumenu) — wyłącznie jako analiza wrażliwości, bez zmiany strategii.
5. Rozważyć inferencję wsadową dla wielu pakietów modeli równolegle (porównanie modeli na tych samych danych live).
6. Eksport raportów (CSV/PDF) z widoku Performance do pracy dyplomowej.
7. Kwarantanna na poziomie wiersza w walidatorze danych (odrzucenie tylko wadliwej świecy i jawne
   oznaczenie braku) — po potwierdzeniu, że cechy pozostają zgodne z backtestem.
