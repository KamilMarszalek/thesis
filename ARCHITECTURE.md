# Architektura systemu

Repozytorium składa się z dwóch wyraźnie rozdzielonych warstw:

1. **[`quant/`](quant/)** — czysta, bezstanowa biblioteka ilościowa (~1,9 tys. LOC). Zero zależności od FastAPI, SQLite, Binance API czy harmonogramu live. Nadaje się zarówno do uruchomień live, jak i bezpośrednio do backtestów i eksperymentów badawczych.
2. **[`paper_trading/`](paper_trading/)** — aplikacja symulowanego handlu na żywo i replayu (FastAPI + SQLite + klient publicznego API Binance + dashboard React), korzystająca wprost z `quant/`.

*(Historyczna warstwa weryfikacyjno-audytowa W9 / C00–C17 została zarchiwizowana pod tagiem git `archive/w9-verification`.)*

---

## Przepływ danych (cykl godzinowy)

```mermaid
flowchart LR
    M["Dane rynkowe\n(Binance REST + Parquet)"] --> U["quant.universe\nPłynne uniwersum USDT (D-1)"]
    U --> F["quant.features\n13 cech spot + 9 makro (okna 24h)"]
    F --> TCN["quant.models.tcn\nTCNRankNet -> score"]
    TCN --> S["quant.signals\n72h persystencja + kwintyle\n50% TCN + 50% momentum 168h\n12 transz godzinowych"]
    S --> E["quant.no_trade_band + execution\nPasmo zmienności (k=0.5, r-2h),\nlimit obrotu 12x/rok, 15 bps, forced exits"]
    M --> FU["quant.funding\nObserwowane stawki funding"]
    FU --> E
    M --> TR["quant.signals.trend\nDzienny sleeve spot (top 10, vol 50%)"]
    E --> MET["quant.metrics\nEquity, drawdown, Sharpe, Sortino"]
    TR --> MET
    MET --> UI["paper_trading\nSQLite -> FastAPI -> React UI"]
```

---

## Mapa katalogów

### 1. Rdzeń ilościowy — `quant/`

| Moduł | Rola | Główne wejścia / wyjścia |
|---|---|---|
| `quant/universe.py` | Punktowe (point-in-time) wyznaczanie płynnych par USDT (historia >= 90 dni, mediana wolumenu >= 5M USDT, wykluczenie stablecoinów/fiat/wrapped/leveraged) | `membership(daily, decision_through)` |
| `quant/features.py` | Budowa 22 cech (13 przekrojowych rang spot + 9 cech makro BTC/ETH z opóźnieniem 48h) oraz tensorów `[N, 22, 24]` (`float32`) | `feature_span()`, `compute_tcn_features()` |
| `quant/models/tcn.py` | Architektura PyTorch `TCNRankNet` (przyczynowe konwolucje dylatacyjne, pole recepcji 29h) | `TCNRankNet`, `TemporalResidualBlock` |
| `quant/signals/persistence.py` | 72-godzinne kroczące uśrednianie rang percentylowych i scentrowanej siły sygnału | `HourlySchedule`, `persistent_signals()` |
| `quant/signals/sizing.py` | Deterministyczny wybór kwintyli long/short (górne/dolne 20%, remisy alfabetycznie) i ważenie nóg (`0.5` gross każda) | `select_quintiles()`, `size_target()` |
| `quant/signals/cross_sectional.py` | Kompletna ścieżka futures (sleeve A): finalizacja z cenami perp, wagi TCN, wagi tygodniowego momentum (`return_168h_rank`), blend 50/50 i uśrednienie 12 transz godzinowych | `prepare_futures()`, `tcn_weights()`, `momentum_weights()`, `blend_weights()`, `desired_book()` |
| `quant/signals/trend.py` | Dzienny sleeve spot trend-following (sleeve B): top 10 par odświeżane co miesiąc, lookbacki 20/60/120d, skalowanie do 50% zmienności, pasmo rebalansu 2% | `DailyBars`, `signal_for_day()`, `apply_band()`, `replay()` |
| `quant/no_trade_band.py` | Przyczynowe pasmo bez handlu skalowane względną zmiennością spot `sigma_168h(r - 2h) / median_168h(r - 2h)` (`k = 0.5`, bez blokowania wyjść do zera) | `spot_vol_multipliers()`, `band_gap()` |
| `quant/execution.py` | Godzinowy krok wykonania z pasmem bez handlu, limitem obrotu (`12 / 8760` na godzinę), prowizją `0.0015` i przymusowym zamknięciem pozycji bez ceny + batchowy symulator `replay_book()` | `TrackedHour`, `track_hour()`, `replay_book()` |
| `quant/funding.py` | Księgowanie zaobserwowanych rozliczeń fundingu w oknie świecy `(C_{u-1}, C_u]` i kontrola kompletności danych | `ObservedFunding` |
| `quant/metrics.py` | Addytywna księgowość na stałym kapitale referencyjnym: krzywa equity, drawdown, risk halt, Sharpe, Sortino, zmienność | `hourly_to_daily()`, `product_daily()`, `equity_path()`, `summary_metrics()` |

### 2. Testy rdzenia — `tests/`

Jeden plik testów na każdą domenę (`test_universe.py`, `test_features.py`, `test_tcn_model.py`, `test_signals.py`, `test_trend.py`, `test_execution.py`, `test_funding.py`, `test_metrics.py`).

### 3. Aplikacja Paper Trading — `paper_trading/`

| Katalog / plik | Rola |
|---|---|
| `backend/paper_trading/engine/` | Pętla godzinowa (`orchestrator.py`), czysta logika zleceń/transakcji (`orders.py`), zapis SQLite sesji (`persistence.py`) i replay (`replay.py`) |
| `backend/paper_trading/strategy/` | Stanowe adaptery wywołujące `quant`: `features.py`, `prediction.py`, `signals.py`, `trend.py`, `book.py`, `allocation.py`, `config.py` |
| `backend/paper_trading/market/` | Publiczny klient Binance REST (`binance.py`), synchronizacja danych (`acquisition.py`), lokalny store Parquet (`store.py`, `sources.py`, `reader.py`, `bars.py`) |
| `backend/paper_trading/model/` | Kontrakt i ładowanie wersjonowanych pakietów modelu (`contract.py`, `package.py`, `architectures.py`) |
| `backend/paper_trading/storage/db.py` | Baza SQLite (schemat, transakcje, blokada zapisu) |
| `backend/paper_trading/api/` | Fabryka FastAPI (`app.py`), warstwa odczytu (`queries.py`), schematy Pydantic (`schemas.py`) i 5 routerów domenowych w `api/routers/` (`system`, `ranking`, `portfolio`, `performance`, `config`) |
| `backend/paper_trading/runtime.py` | Wątek schedulera, blokada zapisu i obsługa restartów/awarii |
| `backend/paper_trading/parity.py` | Weryfikacja parzystości: silniki live vs batch `quant` oraz archiwalny backtest |
| `model_packages/` | Zamrożony pakiet produkcyjny (`checkpoint.pt`, `manifest.json`, `strategy.json`) |
| `frontend/` | Dashboard React + Vite + ECharts (7 widoków, typy generowane z OpenAPI) |

---

## Jak dodać nowy model lub eksperyment

1. **Nowa architektura rankująca**: dodaj moduł w `quant/models/` i zarejestruj builder w `paper_trading/backend/paper_trading/model/architectures.py` (dekorator `@register(...)`).
2. **Szybki backtest w Pythonie**: `quant.features`, `quant.signals`, `quant.execution.replay_book`, `quant.funding.ObservedFunding` i `quant.metrics.summary_metrics` działają samodzielnie z poziomu głównego środowiska (`uv run python ...`).
