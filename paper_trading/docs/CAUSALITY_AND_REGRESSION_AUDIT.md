# CAUSALITY_AND_REGRESSION_AUDIT — przyczynowość i brak regresji

Cel: wykazać, że (1) każda decyzja aplikacji korzysta wyłącznie z informacji dostępnej w chwili jej
podjęcia, (2) aplikacja nie zmieniła strategii ani modelu względem zatwierdzonego badania i (3) nie
naruszyła istniejących artefaktów. Każde twierdzenie ma wskazany dowód (test, plik lub komenda).

> **Aktualizacja 2026-12-07.** Audyt opisuje wersję z 2026-12-06 (kopie `research.*` i `vendor/` z pinami
> SHA-256). Obecnie backend wywołuje `crypto_quant` i `research.serving` w miejscu, a skróty używanych
> modułów raportuje `python -m paper_trading shared-code`; zgodność z batchem `crypto_quant` pokazuje
> `BACKTEST_LIVE_PARITY_REPORT.md`.

## 1. Zegary decyzji i wykonania

Oznaczenia: `u` — znacznik godziny (czas otwarcia świecy 1h); świeca `u` jest znana po `u + 1h`.

| Zdarzenie | Czas | Dane, z których korzysta |
|---|---|---|
| Cechy rang dla originu `u` | budowane w cyklu o `u + 1h + 90 s` | świece spot 1h z `open_time ≤ u` (zamknięte do `u + 1h`), okno 24 kolejnych godzin, bez uzupełniania braków |
| Cechy reżimu (BTC/ETH OI, ratio, taker) | jw. | migawki metrics opóźnione o **48 h** (`regime_lag_hours`) i `metrics_available` |
| Uniwersum dnia `D` | jw. | dzienne świece spot z datą `< D` (`causal_universe.load_daily(…, end_day)`) |
| Decyzja `u` (ranga → trwałość 72 h → kwintyle → B3 → blend) | `u + 1h` | wyniki modelu z godzin `≤ u` |
| Cel wiersza księgi `r` | — | średnia decyzji `r−13 … r−2` (12 rękawów); najnowsza decyzja ma co najmniej godzinę przed wykonaniem |
| Wykonanie wiersza `r` | cykl `r + 1h + 90 s` | cena zamknięcia perp `r` (znana o `r + 1h`); brak ceny → zlecenie `BLOCKED` |
| Funding wiersza `r` | jw. | zdarzenia fundingu z przedziału `(C_{r−1}, C_r]` (`CausalFundingEvents`) |
| TREND dnia `D` | zamknięcie dnia | dzienne świece do `D − 1` włącznie (`causal_trend.replay`) |
| Zatrzymanie ryzyka | zamknięcie dnia | obsunięcie produktu z zamkniętych dni |

Cykl, który nie zdążył przed `u + 1h + 50 min`, wykonuje się jako `CATCH_UP` **bez transakcji**:
nie wolno kupić „po cenie z przeszłości” informacją zebraną później (`test_catch_up_cycle_does_not_fill`).

## 2. Kontrola mechaniczna: strażnik as-of

`DirectoryMarketData(as_of=clock.now)` (`backend/paper_trading/market/sources.py`) podnosi
`FutureReadError`, gdy jakikolwiek odczyt sięga poza zegar: dzienne świece (`FeaturePipeline.daily`),
panel cech (`FeaturePipeline.build` — koniec odczytu `u + 1h`), ceny księgi (`MarketReader.perp_closes`) i migawki metrics.
Strażnik działa w replayu ścisłym (`replay --strict`) i w testach.

| Dowód | Wynik |
|---|---|
| `tests/test_market.py::test_as_of_guard_refuses_reads_past_the_clock` | świeca zamknięta o `now` czytelna; świeca zamykająca się o `now + 1h` i migawki po `now` → `FutureReadError` |
| `tests/test_reference_parity.py::test_as_of_guard_on_the_real_feature_pipeline` | prawdziwe archiwa: cechy dla 2026-10-15 10:00 przy zegarze 11:00 budują się i są bitowo równe budowie bez strażnika; przy zegarze 10:59 → `FutureReadError` |
| `test_day_block_features_equal_per_hour_builds` | budowa całego dnia blokiem (tryb szybki replayu, bez strażnika) jest bitowo równa budowie godzina po godzinie (pod strażnikiem) — blok nie wnosi informacji z przyszłości |

## 3. Zgodność z danymi treningowymi i backtestem

* Tensory wejściowe są **bitowo** równe tensorom, na których działa badanie (`final_source_values.npy` +
  `final_window_indices.npy`): P1 w 10 dniach × 24 h i test `test_one_hour_features_are_bitwise_the_archive`.
* Wyniki modelu (CPU) zgodne z zarchiwizowanymi (GPU) w granicach \|Δ\| ≤ 6·10⁻⁷, ranking identyczny (P2).
* Sygnały, cele, księga, TREND i produkt — bitowo lub ≤ 10⁻¹⁶ (P3–P7). Szczegóły: `BACKTEST_LIVE_PARITY_REPORT.md`.
* Ponieważ archiwalne cechy pochodzą z protokołu `TCN_L24_FULL_CAUSALITY_AUDIT`, bitowa równość przenosi jego wnioski o przyczynowości na aplikację.

## 4. Brak użycia etykiet

Ścieżka inferencji nie czyta żadnej etykiety ani zwrotu z przyszłości: w `backend/paper_trading/`
słowo „label” występuje tylko w metadanych manifestu (`last_label_close_utc`), w opisie modeli
syntetycznych i w nazwach etapów parity; zamrożony builder okien `vendor/sequences.py` jest opisany
jako „No label values, row lagging, filling or interpolation” (SHA-256 przypięty w `vendor/__init__.py`, test `test_vendored_files_match_pins`).
Wyniki aplikacji (P&L) są liczone z cen zamknięcia po wykonaniu, nie z etykiet treningowych.

## 5. Niezmienniczość prefiksowa i odporność na przerwy

| Własność | Dowód |
|---|---|
| Wynik godziny nie zależy od tego, co będzie później | `test_trend_prefix_equals_the_full_run`; budowa blokiem = budowa godzinowa; P5a (replay godzina po godzinie = backtest pełnookresowy) |
| Restart = przebieg ciągły (bitowo) | `test_restart_equals_uninterrupted_run`, `test_book_steps_equal_replay_bitwise_and_survive_restart`, `test_replay_resumes_an_interrupted_database` |
| Idempotencja i kolejność | `test_cycles_are_idempotent_and_ordered`, `test_book_refuses_out_of_order_steps` |
| Nieudany cykl nie zostawia śladu | `test_failed_cycle_leaves_no_trace_and_can_be_retried` (ROLLBACK + odtworzenie silników z bazy, ponowienie daje identyczny wynik) |
| Brak nakładania cykli | jeden wątek harmonogramu + blokada zapisującego (`test_writer_lock_is_exclusive`) |
| Zatrzymanie ryzyka przetrwa restart, decyzje z okresu wstrzymania nie trafiają do portfela | `test_risk_halt_pauses_and_survives_restart` |
| Inny pakiet modelu nie może wznowić sesji | `test_session_refuses_another_model_package` |

## 6. Brak regresji strategii i modelu

* Strategia nie jest re-implementowana: sygnały, rękawy, księga, TREND i produkt wywołują współdzielone
  moduły `research.*` oraz zamrożone pliki `paper_trading/vendor/` przypięte SHA-256
  (`python -m paper_trading verify-vendor`; niezgodność → stan `ERROR`).
* `strategy.json` pakietu jest porównywany ze stałymi kodu badawczego przy starcie (`verify_strategy`);
  aplikacja nie ma żadnego parametru strategii do strojenia.
* Model: checkpoint skopiowany bajt w bajt (SHA-256 `a0202de5…7ffcc2` = oryginał), ładowany `strict=True`;
  brak treningu, brak optymalizacji hiperparametrów.

## 7. Nienaruszalność istniejących artefaktów

Przed implementacją zapisano SHA-256 97 plików, które aplikacja czyta (artefakty V1, audyt
przyczynowości, checkpoint, predykcje, protokół treningu, dane przetworzone, moduły `research/xsec`,
`research/tcn_l24_final_2026`, źródła z worktree Codex): `docs/evidence/protected_snapshot_before.json`.
Weryfikacje 2026-12-06 14:19:55 UTC i ponownie 18:26:54 UTC (po cyklu live i wszystkich testach): **97 plików, 0 zmian** (`docs/evidence/protected_snapshot_verify.txt`).

```powershell
cd C:\Users\kamil\thesis; paper_trading\backend\.venv\Scripts\python.exe paper_trading\tools\protected_snapshot.py --verify paper_trading\docs\evidence\protected_snapshot_before.json
```

Zmienione pliki śledzone przez git są te same co przed rozpoczęciem pracy (`docs/evidence/git_status_before.txt`):
zmiany w `research/analysis`, `research/features`, `research/models`, `pyproject.toml`, `uv.lock` pochodzą z
równoległych prac i nie były dotykane. Aplikacja ma własne środowisko (`paper_trading/backend/.venv`),
nie modyfikuje wspólnego `.venv`, a dane live zapisuje wyłącznie w `paper_trading/var/`
(oddzielnie od danych protokołu forward_shadow).

## 8. Błędy znalezione w trakcie audytu i naprawione

| Błąd | Skutek, gdyby został | Naprawa i test regresyjny |
|---|---|---|
| `causal_trend.replay` dla odcinka `start + MonthBegin == end` (`pd.date_range(x, x, inclusive="left")` zwraca `[x]`) | awaria TREND przy zamknięciu 31 października (KeyError 2026-11-01) | adapter zwraca pusty odcinek; `test_trend_run_ending_one_month_after_its_start` |
| wyjątek w cyklu zostawiał silniki w pamięci przed bazą | ponowienie cyklu odrzucone jako „out of order” | `run_cycle` odtwarza silniki z bazy po wyjątku; `test_failed_cycle_leaves_no_trace_and_can_be_retried` |
| odtworzenie po zatrzymaniu ryzyka dodawało decyzje z okresu wstrzymania | portfel po restarcie ≠ portfel bez restartu | filtr `reason = 'PAUSED'` w `_restore`; `test_risk_halt_pauses_and_survives_restart` |
| syntetyczne braki cen były ignorowane (znaczniki bez strefy czasowej) | test blokowania zleceń niczego nie sprawdzał | znaczniki UTC w `tests/synthetic.py`; `test_missing_prices_block_orders` |
| narzędzie parity porównywało dzień z całym archiwum (P2 FAIL) | fałszywy alarm | zawężenie do godzin dnia; P2 PASS |
| docstring replayu wskazywał nieistniejący test | błędna dokumentacja dowodu | poprawiony odnośnik |

## 8a. Podział kapitału TCN/TREND (zmiana 2026-12-06)

Zmiana podziału działa wyłącznie od następnego dnia UTC: dzień już rozpoczęty, a tym bardziej zamknięty,
nie jest przeliczany. Decyzje rękawów (sygnały, wagi, zlecenia jako ułamki kapitału) nie zależą od podziału,
więc nie powstaje kanał wpływu informacji z przyszłości na decyzję. Przy podziale domyślnym arytmetyka
produktu jest identyczna jak wcześniej (`w_A·A + w_B·B` z tymi samymi wagami), a parity P1–P7 pozostaje
ważne; potwierdza to pełny pytest (w tym `test_restart_equals_uninterrupted_run` i testy parity).

## 9. Ograniczenia audytu

* Dane live (od 2026-12-03) nie mają referencji badawczej; ich przyczynowość wynika z tego samego
  kodu i strażnika czasu, a poprawność pobrania — z walidacji schematu, odrzucania niezamkniętych świec
  i raportów jakości danych. Status cykli live: `FINAL_IMPLEMENTATION_REPORT.md` §17.
* Kontrola ex post (`live-check`, `docs/evidence/live_check.json`): dla każdej ocenionej godziny sesji
  live policzono wiersze spot 1h z `open_time` ≤ godzina decyzji, które trafiły do magazynu live po
  rozpoczęciu obliczeń tej godziny — 0 z 5 436 662; wyniki odtworzone z zapisanych danych są bitowo
  równe zapisanym (77 godzin, w tym cykl wykonany po wdrożeniu podziału kapitału). Decyzje live nie korzystały więc z danych, których w chwili decyzji nie było.
* W trybie live strażnik as-of nie jest włączony (zegar systemowy; dane, których jeszcze nie ma, nie
  mogą zostać pobrane, a niezamknięta świeca jest odrzucana przez klienta — `test_klines_paginate_and_drop_the_open_candle`).
