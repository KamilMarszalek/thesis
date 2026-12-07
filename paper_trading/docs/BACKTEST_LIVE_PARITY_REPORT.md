# BACKTEST_LIVE_PARITY_REPORT — zgodność aplikacji z kodem produkcyjnym `crypto_quant`

**Pytanie:** czy aplikacja, licząc godzina po godzinie tak jak w trybie live, daje to samo co przebieg
wsadowy (batch) kodu produkcyjnego `crypto_quant` na tych samych danych (cechy → wyniki modelu → sygnały
→ cele → księga → TREND → produkt)? I jak wynik ma się do zatwierdzonego wcześniej backtestu
`TCN_L24_CAUSAL_EXECUTION_V1`?

**Odpowiedź:** tak. Wszystkie etapy z tolerancją zdefiniowaną z góry przechodzą (P1–P4, P5a, P6, P7).
Sygnały są **bitowo** równe batchowi `crypto_quant`, a księga różni się o ≤ 4,4·10⁻¹⁶, czyli o kolejność
sumowania float64. Wyniki modelu różnią się od archiwum o ≤ 8,3·10⁻⁷, bo aplikacja liczy na CPU, a archiwum
policzono na GPU; ranking jest przy tym identyczny. Od V1 aplikacja różni się wyłącznie tam, gdzie
`crypto_quant` ma inną regułę niż V1 (§3.4), czyli w 3 godzinach z remisem wyników na granicy kwintyla. Skumulowany rękaw A w okresie
styczeń–październik 2026 wynosi 28,2305 % wobec 28,2283 % w V1.

Dowód maszynowy: [`docs/evidence/parity.json`](evidence/parity.json) (wygenerowany 2026-12-07, Python 3.14.4,
numpy 2.4.6, pandas 3.0.3, CPU, torch 1 wątek; skróty SHA-256 użytych modułów `crypto_quant` i
`research.serving` w polu `shared_code`). Odtworzenie (replaye październikowe tworzy `python -m paper_trading
replay --start 2026-10-01 --end 2026-11-01 --scores archive|model --db …`):

```powershell
cd paper_trading\backend; .venv\Scripts\python.exe -m paper_trading parity --out ..\docs\evidence\parity.json --archive-db ..\var\replay\replay_2026-10_archive.sqlite3 --model-db ..\var\replay\replay_2026-10_model.sqlite3
```

Referencję wsadową buduje `backend/tests/batch_reference.py` wyłącznie z funkcji `crypto_quant`:
`prepare_futures` na foldzie sesji (persistence 72 h), `weights_from_support`, `weights_from_anchors`,
`blend_targets`, `desired_futures`, księga `book_replay.replay` (C13) i funding `ObservedFunding`.

## 1. Tolerancje (zadeklarowane przed implementacją, `IMPLEMENTATION_PLAN.md` §4)

| Etap | Porównanie | Tolerancja |
|---|---|---|
| P1 | tensory wejściowe modelu (okna 24×22) i flagi gotowości | bitowo (float32) |
| P2 | wyniki TCN na CPU vs zarchiwizowane wyniki GPU | \|Δ\| ≤ 10⁻⁴ i korelacja rang w każdej godzinie ≥ 0,9999 |
| P3 | sygnały: `w_x7`, `w_b3`, `weight` dla każdej godziny decyzji, silniki aplikacji vs batch `crypto_quant` | 10⁻¹² |
| P4 | cel portfela i wszystkie kolumny księgi godzinowej, silniki aplikacji vs batch `crypto_quant` | 10⁻¹² |
| P5 | pełny replay aplikacji (orkiestrator, SQLite) vs batch `crypto_quant` | 10⁻¹² przy wynikach z archiwum; raport różnic przy wynikach z modelu |
| P6 | dzienne zwroty TREND | 10⁻¹² |
| P7 | dzienne zwroty produktu 0,669608·A + 0,330392·B | 10⁻¹² |
| P4_V1 | batch `crypto_quant` (jedna ciągła sesja) vs artefakty V1 | raport różnic (bez progu) |

## 2. Wyniki

| Etap | Zakres | Wynik | Status |
|---|---|---|---|
| P1 | 10 dni × 24 h (2026-01-15 … 2026-10-29), 816–1560 originów dziennie | origins, gotowość i tensory **bitowo równe** w 10/10 dniach | **PASS** |
| P2 | te same 10 dni, 11 764 wyników | max \|Δ\| = 5,96·10⁻⁷; min. korelacja rang 0,9999999999999998; 0 wierszy tylko po jednej stronie | **PASS** |
| P3 | 2026-01-01 … 2026-10-31, każda godzina, 10 sesji miesięcznych (§3.3), 194 024 wiersze | klucze identyczne; `w_x7`, `w_b3`, `weight` **bitowo** | **PASS** |
| P4 | 7 296 wierszy księgi w tych samych 10 sesjach | cel portfela: max \|Δ\| = 0; księga: max \|Δ\| = 4,4·10⁻¹⁶ (`pre_gross`, `tracking_error`), `net_return` 4,3·10⁻¹⁸; liczności (long/short/fill/blocked/forced) i `funding_complete` **bitowo** | **PASS** |
| P5a | replay aplikacji, październik 2026 (744 h), wyniki z archiwum | max \|Δ\| ≤ 3,3·10⁻¹⁶; liczności identyczne; skumulowany rękaw A 0,019857342232 po obu stronach | **PASS** |
| P5b | replay aplikacji, październik 2026, **wyniki liczone przez model na CPU** | wyniki: 51 394 wiersze, max \|Δ\| 8,3·10⁻⁷, min. korelacja rang 0,9999999999999998; wagi: 24 356 wierszy, ten sam zbiór niezerowych wag, max \|Δ\| 3,1·10⁻⁸; księga max \|Δ\| 8,7·10⁻⁸ (tracking error), `net_return` 8,7·10⁻¹⁰; liczności identyczne; rękaw A 0,0198573429 vs 0,0198573422 | **REPORTED** (różnice wyjaśnia P2) |
| P6 | 304 dni TREND | max \|Δ\| = 1,0·10⁻¹⁶ | **PASS** |
| P7 | 304 dni produktu | max \|Δ\| = 1,3·10⁻¹⁶ (rękaw A 1,0·10⁻¹⁶); skumulowany zwrot +21,70 %, Sharpe 2,198, max DD −5,50 % | **PASS** |
| P4_V1 | 2026-01-01 … 2026-10-31, jedna ciągła sesja | sygnały różnią się w 3 godzinach (max \|Δ`weight`\| 0,0425; 3 wiersze tylko w `crypto_quant`); księga od 2026-01-10 10:00: gross ≤ 1,1·10⁻⁴, `net_return` ≤ 8,6·10⁻⁶ na godzinę, koszt i obrót równe (≤ 4·10⁻²¹); skumulowany rękaw A 0,282305 vs 0,282283 | **REPORTED** (§3.4) |

Czas: P1+P2 219 s, P3+P4 4029 s (10 sesji po 320–390 s; ciągła sesja do porównania z V1 ok. 400 s),
P5 75 s, P6+P7 13 s.

## 3. Wyjaśnienie różnic

1. **CPU vs GPU (P2, P5b).** Wyniki referencyjne policzono na CUDA, aplikacja liczy na CPU w jednym
   wątku. Inna kolejność sumowania w splotach daje różnice rzędu jednostki ostatniego miejsca float32
   (≤ 8,3·10⁻⁷ przy wynikach rzędu 10⁻¹). Ranking w żadnej godzinie się nie zmienia, więc wybór kwintyli
   jest ten sam, a w wagach (liczonych z wartości centrowanych) zostaje ślad ≤ 3,1·10⁻⁸.
2. **Kolejność sumowania float64 (P4, P5a).** Aplikacja rejestruje aktywa w kolejności, w jakiej się
   pojawiają, i liczy księgę wiersz po wierszu. Batch trzyma stałą, posortowaną listę aktywów i liczy
   macierzowo, więc sumy po aktywach różnią się w ostatnich bitach (≤ 4,4·10⁻¹⁶). Wagi i cele, które nie
   sumują po aktywach w innej kolejności, są bitowe.
3. **Sesje miesięczne (P3, P4).** Sesja live to jeden rosnący fold. Co godzinę persistence jest liczona
   od nowa na całej tabeli sesji, tak jak liczy ją batch na tym samym foldzie, więc koszt rośnie z
   kwadratem długości sesji. W trybie live to jedno wywołanie na godzinę; dziesięciomiesięczny replay
   godzina po godzinie trwałby jednak ponad 3 godziny. Dlatego P3/P4 sprawdzają każdy miesiąc jako osobną
   sesję: start płaski, 73 h rozgrzewki, porównanie z batchem na tym samym foldzie. Porównanie obejmuje
   każdą godzinę okresu, a w każdym z 10 miesięcy wynik jest PASS. Ostatni origin miesiąca (23:00) decyduje
   się dopiero w pierwszej godzinie następnego miesiąca, więc w sesji miesięcznej nie występuje; dlatego
   P3 ma 194 024 wiersze, a ciągła sesja w P4_V1 194 490.
4. **Reguły `crypto_quant` różne od V1 (P4_V1).** Porównanie z V1 używa batcha `crypto_quant` na jednej
   ciągłej sesji 2026-01-01 … 2026-10-31; P3/P4 pokazują, że silniki aplikacji dają to samo co ten batch.
   * **Remisy wyników.** W 3 godzinach dwa aktywa miały równy wynik na granicy kwintyla: 2026-01-10 08:00
     (SUI/SOL), 2026-04-11 15:00 (XLM/ASTER) i 2026-08-19 15:00 (ETH/ADA). V1 rozstrzygał remis kolejnością
     wierszy po sortowaniu niestabilnym, `crypto_quant` wybiera symbol pierwszy alfabetycznie (polityka
     `SP550_B1_CAUSAL_ASOF_TIES_V1`, sortowanie stabilne). Stąd 3 wiersze tylko po stronie `crypto_quant`
     i różnica `w_x7` ≤ 0,085 (`weight` ≤ 0,0425) w tych godzinach.
     `w_b3` jest wszędzie bitowo równe.
   * **Skutek w księdze.** Księga C13 trzyma ilości między rebalansami, więc różnica z pierwszej godziny
     remisu zostaje w pozycjach na stałe. Pierwsze 226 wierszy księgi (do 2026-01-10 09:00, czyli
     origin remisu + 2 h) jest równe V1; od tego miejsca różnią się wszystkie kolejne wiersze: gross
     o ≤ 1,1·10⁻⁴, `net_return` o ≤ 8,6·10⁻⁶, tracking error o ≤ 5,7·10⁻³. Funding i `funding_unknown_gross` różnią się o ≤ 1,4·10⁻⁷, bo zależą od tych
     pozycji. Obrót i koszt są równe, a łączny efekt to +2,2·10⁻⁵ skumulowanego rękawa A.
   * **Wymuszone wyjście bez ceny (C13).** V1 trzymał aktywo bez ceny, `crypto_quant` je zamyka. W archiwum
     2026-01 … 2026-10 taka sytuacja nie wystąpiła (`forced_exits` = 0), więc ta reguła nie wpływa na
     wynik; sprawdzają ją testy syntetyczne (`test_engines.py`, `test_orchestrator.py`).
5. **Produkt w replayu październikowym (−0,46 %).** Replay jest nową sesją: TREND startuje płasko od
   początku sesji (pierwsza pozycja po zamknięciu pierwszego dnia), tak jak w trybie live. Dlatego produkt
   z replayu nie jest równy produktowi z ciągłego backtestu (TREND od 2025-01-01); zgodność samego
   produktu sprawdza P7 na pełnym okresie.
6. **`funding_complete` = 0 od lipca 2026.** To właściwość archiwum fundingu (styczeń–maj 1,0, czerwiec
   0,754, lipiec–październik 0); aplikacja i batch dają tu to samo. W trybie live funding jest pobierany z
   REST, a interwał z `fundingInfo`.

## 4. Testy automatyczne parity

Na prawdziwych archiwach (`backend/tests/test_reference_parity.py`, znacznik `reference_data`):

| Test | Sprawdza |
|---|---|
| `test_one_hour_features_are_bitwise_the_archive` | tensory jednej godziny (2026-10-15 10:00) bitowo jak w archiwum |
| `test_day_block_features_equal_per_hour_builds` | budowa blokiem dnia = budowa godzina po godzinie |
| `test_cpu_scores_match_the_archived_scores` | 4 godziny, \|Δ\| ≤ 10⁻⁴, korelacja rang ≥ 0,9999 |
| `test_app_replay_equals_the_crypto_quant_batch` | replay aplikacji 48 h = batch `crypto_quant` (księga ≤ 10⁻¹², liczności i wagi równe) |
| `test_trend_prefix_equals_the_full_run` | TREND przerwany w połowie = pełny przebieg |
| `test_as_of_guard_on_the_real_feature_pipeline` | strażnik as-of na prawdziwym pipeline cech |

Na danych syntetycznych, z brakującymi cenami (`backend/tests/test_engines.py`): silniki = batch
`crypto_quant` (sygnały i cele bitowo, księga ≤ 10⁻¹², z wymuszonymi wyjściami), kroki księgi = replay
C13 także po restarcie w połowie, odmowa kroków poza kolejnością, rejestr aktywów w dowolnej kolejności,
wiersze CATCH_UP bez handlu. Ostatni przebieg: backend 68 passed, testy kanoniczne `crypto_quant`
566 passed / 2 skipped. Testy z archiwami są pomijane, gdy na maszynie ich nie ma (np. w kontenerze).

## 5. Czego ten raport nie pokazuje

* **Danych live nie da się porównać z backtestem**, bo od 2026-11-01 nie ma referencji badawczej
  (dane od listopada są zarezerwowane dla protokołu forward_shadow i nie były tu używane). Dla danych
  live zgodność wynika z tego, że cykl live i replay to ten sam kod (`Orchestrator.run_cycle`), co
  potwierdzają `test_replay_command_runs_the_same_engine` i `test_restart_equals_uninterrupted_run`,
  oraz z kontroli odtworzenia zapisanych danych live (`python -m paper_trading live-check`). Zapisany
  wynik `docs/evidence/live_check.json` (77 godzin, PASS, bitowo) dotyczy sesji uruchomionej poprzednią
  wersją z 2026-12-06. Ta wersja wymaga nowej sesji, a dla niej kontrolę trzeba powtórzyć.
* Wynik replayu **nie jest** wynikiem paper tradingu prospektywnego. Jest odtworzeniem historycznym
  i tak jest oznaczony w API (`session.mode = "replay"`) i UI (znacznik „Replay” w nagłówku).
