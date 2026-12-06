# EXISTING_SYSTEM_AUDIT — audyt istniejącej implementacji (Faza 0)

Data audytu: 2026-12-06. Repozytorium: `C:\Users\kamil\thesis` (gałąź `research/forecasting-future-returns`, HEAD `d9bc8213`).
Migawka skrótów 97 chronionych plików przed implementacją: `docs/evidence/protected_snapshot_before.json`;
`git status` przed implementacją: `docs/evidence/git_status_before.txt`.

Dokumentacji nie przyjmowano „na wiarę”: każdy element poniżej potwierdzono w kodzie lub w artefakcie (ścieżka podana).

## 1. Aktualny model końcowy

| Element | Wartość | Źródło |
|---|---|---|
| Nazwa | `TCN_L24_REPAIRED_FINAL_PRE2026` | `artifacts/tcn_l24_final_2026_equity1/FINAL_TCN_TRAINING_PROTOCOL.json` (sha `a4718c71…`) |
| Checkpoint | `artifacts/tcn_l24_final_2026_equity1/checkpoint/TCN_L24_REPAIRED_FINAL_PRE2026.pt`, sha256 `a0202de5…` (state_dict, 5 361 parametrów) | `training_completed.json` |
| Architektura | `TCNRankNet(in_channels=22, hidden_channels=16, sequence_length=24, dilations=[1,2,4], dropout=0.1)` | kod: `~/.codex/worktrees/tcn_history_ablation/.../models.py` (sha `6cba152c…`) — **poza głównym repo** |
| Wejście | `[B, C=22, L=24]` (kanały na osi 1) | `infer.py` — transpozycja `(0,2,1)` przy podawaniu |
| Wyjście | `[B,1]`, nieskalibrowana ocena rankingowa (wyższa = lepsza względna pozycja) | `TCN_2026_PREDICTIONS_MANIFEST.json` |
| Cechy (22, w tej kolejności) | 13 rang przekrojowych (`return_1h_rank` … `trade_count_z_720h_rank`) + 9 metryk reżimu BTC/ETH z opóźnieniem dokładnie 48 h (`btc_oi_log_diff_24h` … `metrics_available`) | protokół, `prepare.py` |
| Okres treningowy | origins 2023-01-01 … 2025-12-28 22:00 UTC, ostatnie zamknięcie etykiety 2025-12-31 23:00 | protokół |
| Inferencja historyczna | GPU (CUDA), deterministyczna; 360 272 wierszy za 2026 | `TCN_2026_PREDICTIONS_MANIFEST.json` |

Ustalenia: kanał `metrics_available` jest stały (=1.0) – ablacja (`TCN_L24_INPUT_REPRESENTATION_ABLATION`) nie zastąpiła modelu.
Równoległe badania (`THESIS_EXPERIMENTAL_STUDY`, ablacje TCN, `forward_shadow`) **nie zmieniły modelu końcowego**.

## 2. Wariant symulacji: `TCN_L24_CAUSAL_EXECUTION_V1`

* Kod: `research/tcn_l24_final_2026/causal_execution.py` (sha `505d8cd5…`), uruchomienie: `evaluate_causal_execution.py`.
* Artefakty: `artifacts/TCN_L24_CAUSAL_EXECUTION_V1/causal_tcn/{eligible,quintiles,blended,target,weights,fills,blocked,ledger}.parquet`, `comparison.json`, `daily_equity.csv`.
* Zmiany względem wersji zamrożonej (atrybucja w `comparison.json`): stabilna kolejność remisów (timestamp, symbol), usunięcie warunku na przyszłą cenę wejścia (`close[t+1]`), usunięcie bramki „funding istnieje”, przenoszenie niewycenionych pozycji bez wymuszonego wyjścia, przyczynowy funding (tylko zdarzenia zaobserwowane, brak = UNKNOWN zamiast zera).
* Testy prefix invariance (4 cięcia, scenariusze „truncated” i „mutated”) – PASS.
* Wynik sleeve A (TCN) 2026-01…10: +28,23 % (addytywnie), produkt (A·0,669608 + B·0,330392) +21,70 %.

## 3. Łańcuch strategii (zweryfikowany w kodzie)

| Etap | Funkcja (moduł współdzielony) | Uwagi przyczynowe |
|---|---|---|
| Uniwersum (dzienne) | `research.xsec.holdout.universe_members` → `universe.trailing/eligible` | statystyka dnia D tylko z dziennych świec ≤ D−1; wymóg 90 dni historii segmentu, mediana wolumenu 30 d ≥ 5 mln USDT, pokrycie ≥ 0,9, aktywność 2 dni; wykluczenia mechaniczne (stablecoiny, fiat, wrapped, tokeny lewarowane) |
| 13 cech bazowych | `research.xsec.holdout.build_panel` (spot 1h) | cechy godziny t z świecy t (zamknięta o t+1h); okna do 720 h; rangi przekrojowe w obrębie godziny |
| 9 metryk reżimu | `research.tcn_l24_final_2026.regime.engineer/hourly` (archiwa Binance Vision `metrics` BTC/ETH, 5 min) | wiersz godzinowy = ostatni snapshot w [h, h+1h); do modelu trafia wiersz u−48 h, bez uzupełniania |
| Sekwencje 24 h | `sequences.build_windows` (sha `06ae2670…`, worktree Codex) | 24 kolejne godziny tego samego aktywa, `available_at ≤ decyzja`; `input_ready` = VALID i ≥ 20 aktywów w godzinie |
| Inferencja | `TCNRankNet` | brak etykiet na wejściu (etykiety tylko w treningu) |
| Persistence | `research.xsec.persistence` (średnia 72 kolejnych rang przekrojowych) | 72/72 kolejnych godzin, inaczej brak oceny |
| Siła (sizing) | `research.xsec.sizing.persistent_strength/size_legs` | średnia 72 h scentrowanej predykcji |
| Kwalifikacja | `causal_execution.qualify` | cena perp `close[t]` znana o t+1h; ≥ 20 aktywów |
| Kwintyle | `research.xsec.economics.build_weights` (top/bottom 20 %, ±0,5 brutto) | |
| B3 | `return_168h_rank` × 1 → kwintyle; blend 50/50 (`research.xsec.blend`) | |
| Portfel docelowy | `research.xsec.tracking.desired_portfolio` (12 sleeve'ów, sygnał t w celu od t+2 do t+13) | |
| Realizacja | `causal_execution.replay` (budżet obrotu 24×/rok, koszt 15 bp jednostronnie) | brak ceny ⇒ brak transakcji (blocked), pozycja przenoszona po ostatniej cenie |
| Funding | `causal_execution.CausalFundingEvents` | zdarzenie z `calc_time ∈ (C_{u−1}, C_u]` w wierszu u; brak pokrycia ⇒ UNKNOWN |
| TREND (sleeve B) | `research/carry/trend.py` + `forward/append_only/core.trend_continue` (worktree Codex `50b8`) + `research.tcn_l24_final_2026.causal_trend.replay` | dzienny long/flat TSMOM top-10, rekonstytucja 1. dnia miesiąca |
| Produkt | `w_A=0,669608`, `w_B=0,330392`, stały kapitał, halt przy addytywnym DD −21,46 % | `PRODUCT-DESIGN-0` (`50b8/artifacts/product_design0/protocol.json`) |

Częstotliwość decyzji: **godzinowa** (sygnał co godzinę, docelowy portfel co godzinę); TREND – dzienna.

## 4. Klasyfikacja modułów

**Do bezpośredniego użycia (import bez zmian):** `research.xsec.{holdout, universe, panel, contract, persistence, sizing, economics, blend, slow, tracking, funding_events, futures, magnitude}`, `research.tcn_l24_final_2026.{causal_execution, causal_universe, causal_trend, regime}`.

**Wymagające wydzielenia / ponownego użycia spoza repo:** `TCNRankNet` (models.py), `sequences.build_windows`, `research/carry/{trend,engine}.py`, `trend_continue` — leżą w worktree Codex. Decyzja: kopie **bajt-w-bajt** w `paper_trading/backend/paper_trading/vendor/` z przypiętymi skrótami SHA-256 oryginałów i testem równości (worktree nie są modyfikowane ani wymagane w Dockerze).

**Pętla księgi:** `causal_execution.replay` liczy cały okres od zera (wsadowo). Tryb bieżący potrzebuje kroku przyrostowego z trwałym stanem. Decyzja: krok przyrostowy jest wierną re-ekspresją ciała pętli `replay`, a jego równoważność z `replay` jest **wymuszana testem bitowym** na pełnych danych V1. Pliku `causal_execution.py` nie modyfikuję (jego skrót jest przypięty w manifestach V1 i audytu).

## 5. Zależności od plików historycznych i zapisanych predykcji

* Backtest V1 czyta zapisane predykcje (`tcn_2026_predictions.parquet`) i panele z czterech różnych przebiegów (xsec1, holdout1, forward1 IX, SCORES_2026-10 X).
* `backtest.py` przy imporcie modyfikuje `sys.path` i importuje `run_forward` z worktree – **nie importować** go w aplikacji.
* Dane surowe: `data/raw/{xsec0/spot_1d, xsec1/spot_1h, xsec2/klines, xsec2/funding, holdout1/*, forward1/2026-09..10/*}` – kończą się na 2026-10-31; metryki `data/raw/binance_metrics` + `tcn_l24_final_metrics` do 2026-10-31.

## 6. Założenia właściwe wyłącznie backtestowi

1. Wszystkie dane są dostępne „od razu” – w trybie bieżącym świeca/zdarzenie fundingowe pojawia się z opóźnieniem.
2. Księga jest liczona od zera dla całego okresu – w trybie bieżącym potrzebny trwały stan.
3. Wyniki od 2026-01-01; rozgrzewka z danych sprzed startu – w aplikacji start sesji jest dowolny.
4. Ceny wykonania = `close` świecy perp z archiwum; w trybie bieżącym = `close` z REST po zamknięciu świecy (symulacja, nie realna cena zlecenia).

## 7. Wymagania danych w czasie rzeczywistym (Binance, publiczne endpointy, bez kluczy)

| Strumień | Archiwum (historia) | Bieżący (REST) | Ryzyka |
|---|---|---|---|
| Spot 1h (cechy) | Vision `spot/monthly/klines/1h` | `GET /api/v3/klines` | świeca w trakcie musi być odrzucana |
| Spot 1d (uniwersum, TREND) | Vision `spot/monthly/klines/1d` | `GET /api/v3/klines?interval=1d` | j.w. |
| Perp 1h (ceny wykonania) | Vision `futures/um/monthly/klines/1h` | `GET /fapi/v1/klines` | – |
| Funding | Vision `futures/um/monthly/fundingRate` (`calc_time`, `funding_interval_hours`, `last_funding_rate`) | `GET /fapi/v1/fundingRate` (+ `fundingInfo` dla interwału) | REST nie zwraca interwału per zdarzenie; limit 500/5 min |
| Metryki BTC/ETH (OI, L/S) | Vision `futures/um/daily/metrics` (5 min) | `GET /futures/data/{openInterestHist, globalLongShortAccountRatio, topLongShortPositionRatio, takerlongshortRatio}` (tylko 30 dni) | semantyka znaczników czasu i pól do zweryfikowania; publikacja dzienna z opóźnieniem |

## 8. Ryzyka przyczynowości, inicjalizacji i trwałości

* **Persistence** (średnia krocząca pandas) liczona na krótszym oknie daje wynik różny o ≤ 1 ulp (zmierzone: max 2,2e-16, 0 zmian kwintyli w próbie 560 godzin) – w trybie bieżącym łańcuch decyzyjny liczony jest od zakotwiczenia sesji (koszt liniowy, mały), co usuwa tę różnicę.
* **Inferencja CPU vs GPU** – drobne różnice ocen mogą przestawić rangi sąsiadów; dlatego porównanie z backtestem jest etapowe (tensory, oceny, łańcuch decyzyjny na tych samych ocenach, pełny przebieg).
* **Zimny start** wymaga pełnej dziennej historii (wiek segmentu ≥ 90 dni), 1464 h godzinowych świec (okna 720 h + rozgrzewka panelu jak w FORWARD-1), 216 h metryk (168 h + 48 h), 24+71 h ocen do persistence, 180 dni dziennych dla TREND.
* **Późne dane**: wiersz godziny jest finalizowany raz; spóźnione zdarzenia fundingowe nie mogą zmieniać zapisanych decyzji.
* **Dwa procesy zapisujące** tę samą sesję – potrzebna blokada.
* Dostęp do danych ≥ 2026-11: protokół `forward_shadow` zastrzega listopad 2026+ dla badań; aplikacja pobiera dane do **osobnego** magazynu (`paper_trading/var/market`) i nie dotyka artefaktów `forward_shadow` (uwaga w raporcie końcowym).
