# BACKTEST_LIVE_PARITY_REPORT — zgodność aplikacji z backtestem V1

**Pytanie:** czy aplikacja, dostając te same dane, liczy to samo co zatwierdzony backtest
`TCN_L24_CAUSAL_EXECUTION_V1` (cechy → wyniki modelu → sygnały → cele → księga → TREND → produkt)?

**Odpowiedź:** tak. Wszystkie etapy ze zdefiniowaną z góry tolerancją przeszły (P1–P4, P5a, P6, P7);
większość jest zgodna **bitowo**. Jedyne różnice liczbowe wynikają z inferencji na CPU zamiast GPU
(wyniki modelu różnią się o ≤ 8,3·10⁻⁷, a ranking jest identyczny), a ich skutki w księdze nie przekraczają 10⁻⁷.

Dowód maszynowy: [`docs/evidence/parity.json`](evidence/parity.json) (wygenerowany 2026-12-06, Python 3.14.4,
numpy 2.4.6, pandas 3.0.3, CPU, torch 1 wątek). Odtworzenie:

```powershell
cd paper_trading\backend; .venv\Scripts\python.exe -m paper_trading parity --out ..\docs\evidence\parity.json --archive-db ..\var\replay\replay_2026-10_archive.sqlite3 --model-db ..\var\replay\replay_2026-10_model.sqlite3
```

## 1. Tolerancje (zadeklarowane przed implementacją, `IMPLEMENTATION_PLAN.md` §4)

| Etap | Porównanie | Tolerancja |
|---|---|---|
| P1 | tensory wejściowe modelu (okna 24×22) i flagi gotowości | bitowo (float32) |
| P2 | wyniki TCN na CPU vs zarchiwizowane wyniki GPU | \|Δ\| ≤ 10⁻⁴ i korelacja rang w każdej godzinie ≥ 0,9999 |
| P3 | sygnały: `w_x7`, `w_b3`, `weight` dla każdej godziny decyzji | 10⁻¹² |
| P4 | cel portfela i wszystkie kolumny księgi godzinowej | 10⁻¹² |
| P5 | pełny replay aplikacji (orkiestrator, SQLite) vs `causal_execution.simulate` | 10⁻¹² przy wynikach z archiwum; raport różnic przy wynikach z modelu |
| P6 | dzienne zwroty TREND | 10⁻¹² |
| P7 | dzienne zwroty produktu 0,669608·A + 0,330392·B | 10⁻¹² |

## 2. Wyniki

| Etap | Zakres | Wynik | Status |
|---|---|---|---|
| P1 | 10 losowo rozłożonych dni × 24 h (2026-01-15 … 2026-10-29), 816–1560 originów dziennie | origins, gotowość i tensory **bitowo równe** w 10/10 dniach | **PASS** |
| P2 | te same 10 dni, 11 764 wyników | max \|Δ\| = 5,96·10⁻⁷; min. korelacja rang 0,99999999999999978; 0 wierszy tylko po jednej stronie | **PASS** |
| P3 | 2026-01-01 … 2026-10-31, każda godzina, 194 517 wierszy | klucze identyczne; `w_x7`, `w_b3`, `weight` **bitowo** | **PASS** |
| P4 | 7 296 wierszy księgi | cel: max \|Δ\| = 0; 23/23 kolumny księgi **bitowo** (cena, funding, koszt, obrót, alfa, gross, net, net_return, tracking error, gotówka, liczności, `funding_complete` …) | **PASS** |
| P5a | replay aplikacji, październik 2026 (744 h), wyniki z archiwum | max \|Δ\| ≤ 3,3·10⁻¹⁶; liczności (long/short/fill/blocked) identyczne; skumulowany rękaw A 0,019857342232 po obu stronach | **PASS** |
| P5b | replay aplikacji, październik 2026, **wyniki liczone przez model na CPU** | wyniki: 51 394 wierszy, max \|Δ\| 8,3·10⁻⁷, korelacja rang 1,0; wagi: 24 386 wierszy, max \|Δ\| 3,1·10⁻⁸, 0 zmian znaku; księga max \|Δ\| 8,7·10⁻⁸ (tracking error), net_return 8,7·10⁻¹⁰; liczności identyczne; rękaw A 0,0198573429 vs 0,0198573422 (Δ 7·10⁻¹⁰) | **REPORTED** (różnice wyjaśnione przez P2) |
| P6 | 304 dni TREND | max \|Δ\| = 1,0·10⁻¹⁶ | **PASS** |
| P7 | 304 dni produktu | max \|Δ\| = 1,3·10⁻¹⁶ (rękaw A 1,0·10⁻¹⁶); skumulowany zwrot +21,70 %, Sharpe 2,198, max DD −5,50 % — jak w V1 | **PASS** |

Czas: P1+P2 166 s, P3+P4 421 s, P5 9,5 s, P6+P7 7,1 s.

## 3. Wyjaśnienie różnic

1. **CPU vs GPU (P2, P5b).** Wyniki referencyjne policzono na CUDA, aplikacja liczy na CPU w jednym
   wątku. Różna kolejność sumowania w splotach daje różnice rzędu jednostki ostatniego miejsca float32
   (≤ 8,3·10⁻⁷ przy wynikach rzędu 10⁻¹). Ranking w żadnej godzinie się nie zmienia, więc wybór kwintyli
   jest ten sam, a w wagach (liczonych z wartości centrowanych) zostaje ślad ≤ 3,1·10⁻⁸ bez zmian znaku.
2. **Kolejność sumowania w float64 (P5a, test jednostkowy).** Funding i `net_return` są sumami po
   aktywach; NumPy wybiera ścieżkę SIMD zależnie od wyrównania pamięci, stąd różnice ≤ 3,3·10⁻¹⁶
   (i 2·10⁻²² w teście syntetycznym). P3/P4, liczone w tej samej kolejności co badanie, są bitowe.
3. **Decyzje z ostatniej godziny (P5b).** Aplikacja podejmuje decyzję także w ostatniej godzinie
   replayu (`end − 1h`, dla wiersza księgi poza replayem); `simulate` z konstrukcji jej nie liczy.
   30 takich decyzji wyłączono z porównania wag.
4. **Produkt w replayu październikowym (−0,46 %).** Replay jest nową sesją: TREND startuje płasko od
   początku sesji (pierwsza pozycja po zamknięciu pierwszego dnia), tak jak w trybie live. Dlatego produkt
   z replayu nie jest równy produktowi z ciągłego backtestu V1 (gdzie TREND działa od 2025-01-01);
   zgodność samego produktu sprawdza P7 na pełnym okresie.
5. **`funding_complete` = 0 od lipca 2026.** To właściwość archiwum fundingu (w V1 jest identycznie:
   styczeń–maj 1,0, czerwiec 0,754, lipiec–październik 0); aplikacja odtwarza ją bitowo. W trybie live
   funding jest pobierany z REST, a interwał z `fundingInfo`.

## 4. Testy automatyczne parity (`backend/tests/test_reference_parity.py`, znacznik `reference_data`)

| Test | Wynik |
|---|---|
| `test_one_hour_features_are_bitwise_the_archive` | PASS (2026-10-15 10:00, tensory bitowo) |
| `test_day_block_features_equal_per_hour_builds` | PASS (budowa blokiem dnia = budowa godzina po godzinie) |
| `test_cpu_scores_match_the_archived_scores` | PASS (4 godziny, \|Δ\| ≤ 10⁻⁴, korelacja ≥ 0,9999) |
| `test_app_replay_equals_the_research_simulation` | PASS (48 h, księga i wagi ≤ 10⁻¹², liczności równe) |
| `test_trend_prefix_equals_the_full_run` | PASS (TREND przerwany w połowie = pełny przebieg) |

Testy są pomijane, gdy na maszynie nie ma archiwów badawczych (np. w kontenerze CI).

## 5. Czego ten raport nie pokazuje

* **Danych live nie da się porównać z backtestem**, bo od 2026-11-01 nie ma referencji badawczej
  (dane od listopada są zarezerwowane dla protokołu forward_shadow i nie były tu używane). Dla danych
  live zgodność wynika z tego, że cykl live i replay to ten sam kod (`Orchestrator.run_cycle`), co
  potwierdzają testy `test_replay_command_runs_the_same_engine` i `test_restart_equals_uninterrupted_run`,
  oraz z kontroli odtworzenia z zapisanych danych live (`python -m paper_trading live-check`,
  `docs/evidence/live_check.json`): 77 ocenionych godzin sesji live (rozgrzewka 73, CATCH_UP 2, LIVE 2)
  zbudowanych od nowa daje identyczne origins i bitowo identyczne wyniki modelu (max |Δ| = 0),
  status PASS (szczegóły: `FINAL_IMPLEMENTATION_REPORT.md` §17).
* Wynik replayu **nie jest** wynikiem paper tradingu prospektywnego — jest odtworzeniem historycznym
  i tak jest oznaczony w API (`session.mode = "replay"`) i UI (znacznik „Replay” w nagłówku).
