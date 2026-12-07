# IMPLEMENTATION_PLAN — aplikacja live paper trading

Spisany 2026-12-06, przed implementacją i przed jakimkolwiek porównaniem z backtestem.

> **Aktualizacja 2026-12-07.** Katalog `vendor/` i kopie `research.*` zastąpiono bezpośrednim użyciem
> `crypto_quant` i `research.serving` (zob. `ARCHITECTURE.md`); plan poniżej pozostaje w wersji pierwotnej.

## 1. Umiejscowienie

Nowy katalog `paper_trading/` w głównym repo (modularny monolit):

```
paper_trading/
  backend/paper_trading/      pakiet Python (FastAPI + domena)
    vendor/                   kopie bajt-w-bajt kodu spoza repo (TCNRankNet, build_windows, TREND) + PINS.json
    model/                    kontrakt modelu, pakiety, rejestr architektur, PredictionEngine
    market/                   klient REST Binance, Vision, magazyn Parquet, MarketDataProvider, jakość danych
    strategy/                 UniverseManager, FeaturePipeline, SignalEngine, Portfolio/Risk, PaperBook, TREND, Accounting
    storage/                  SQLite + migracje + repozytorium
    engine/                   TradingOrchestrator, zegary, blokada, rozgrzewka, replay, parity
    api/                      FastAPI /api/v1 (tylko odczyt)
  backend/tests/              pytest (unit, integration)
  frontend/                   React + TS + Vite + TanStack Query/Table + Router + Tailwind + shadcn/ui + ECharts
  model_packages/             wersjonowane pakiety modeli (manifest + checkpoint + strategia)
  docs/                       raporty, diagramy (Mermaid + SVG), zrzuty ekranu
  var/                        dane runtime (gitignore): SQLite, magazyn rynku, logi
```

Środowisko: **osobny venv** (`paper_trading/backend/.venv`, uv), aby nie zmieniać współdzielonego `.venv` używanego przez równoległe eksperymenty. Kod `research/*` importowany przez `PYTHONPATH` (katalog repo) – bez kopiowania i bez modyfikacji.

## 2. Kluczowe decyzje

1. **Współdzielenie logiki**: każdy krok strategii wywołuje istniejące funkcje (`holdout.build_panel`, `universe_members`, `regime.engineer`, `build_windows`, `causal.decision_inputs/portfolios`, `tracking.desired_portfolio`, `CausalFundingEvents`, `trend_continue`). Nowy kod to adaptery danych, stan, zegar, API.
2. **Księga przyrostowa** `PaperBook.step()` = wierne ciało pętli `causal.replay`; test bitowy: krokowanie po pełnym okresie V1 == `causal.replay`.
3. **Łańcuch decyzyjny** liczony od kotwicy sesji (pierwsza godzina ocen rozgrzewkowych) – brak dryfu ulp; koszt liniowy.
4. **Dane „jak zaobserwowane”**: ceny wykonania i zdarzenia fundingowe zapisywane z czasem otrzymania; godzina finalizowana raz (append-only); spóźnione dane nie zmieniają zapisanych decyzji (oznaczane zdarzeniem).
5. **Model-agnostyczność**: `RankingModel` (wejście `[B, L, F]`, wyjście `[B]`), rejestr architektur, pakiet z manifestem; brak stałych 22/24 w komponentach niezależnych od modelu; niezgodność ⇒ odmowa nowych decyzji.
6. **Rachunkowość**: stały kapitał odniesienia K0 (domyślnie 10 000 USDT), produkt `w_A·A + w_B·B` jak w PRODUCT-DESIGN-0; halt przy addytywnym DD −21,46 % ⇒ stan PAUSED.
7. **Stany aplikacji**: INITIALIZING → WARMING_UP → READY → RUNNING (+ DEGRADED, PAUSED, ERROR).
8. **Cykl godzinowy**: start o `t+1h+grace` (domyślnie 90 s), ponawianie do terminu wykonania (domyślnie 50 min); po terminie godzina przetwarzana w trybie CATCH_UP bez transakcji.

## 3. Kolejność prac (minimalny pełny przepływ najpierw)

1. Vendor + pakiet modelu + PredictionEngine (CPU) – test kontraktu, ładowanie checkpointu.
2. FeaturePipeline z archiwów lokalnych; test bitowy tensorów vs `data/processed/tcn_l24_final`.
3. SignalEngine + PaperBook + Accounting; test bitowy książki vs `causal.replay`.
4. SQLite + Orchestrator (replay clock) → pełny cykl.
5. REST API + frontend (dashboard na danych z backendu).
6. MarketDataProvider (REST + Vision), cold start, pętla live; uruchomienie na rzeczywistych danych.
7. Replay Jan–Oct 2026 i porównanie z V1; audyt przyczynowości; testy e2e (Playwright).
8. Docker Compose, dokumentacja, zrzuty ekranu, raporty.

## 4. Porównanie z backtestem — tolerancje ustalone z góry

Etapy (każdy na tych samych danych i konfiguracji; okres 2026-01-01 … 2026-10-31):

| Etap | Porównanie | Kryterium |
|---|---|---|
| P1 | flagi `input_ready` i tensory 24×22 vs `final_source_values/final_window_indices` | dokładna równość (bitowa float32) |
| P2 | oceny CPU (aplikacja) vs zapisane oceny GPU | `max |Δ| ≤ 1e-4` i korelacja rang ≥ 0,9999 (CPU vs CUDA: inny porządek sumowania w float32); na CUDA — oczekiwana równość bitowa |
| P3 | łańcuch decyzyjny na zapisanych ocenach (persistent, strength, eligible, kwintyle, sized, B3, blended) | zbiory/znaki dokładnie; wartości `atol=1e-12, rtol=0` |
| P4 | księga (target, weights, fills, blocked, ledger: price/funding/cost/traded/gross/net) na zapisanych ocenach | `atol=1e-12, rtol=0` (precedens: `evaluate_causal_execution.compare_prefix`) |
| P5 | pełny przebieg z ocenami aplikacji | raport różnic; brak wymogu równości, każda różnica musi wynikać z P2 |
| P6 | TREND dziennie vs `daily_returns.parquet:B_trend` | `atol=1e-12` |
| P7 | produkt dzienny vs `daily_equity.csv:causal_tcn_product_observed` | `atol=1e-12` (przy P4 i P6 spełnionych) |

Tolerancji nie wolno zmieniać po poznaniu wyników; każda niezgodność jest analizowana w `BACKTEST_LIVE_PARITY_REPORT.md`.
