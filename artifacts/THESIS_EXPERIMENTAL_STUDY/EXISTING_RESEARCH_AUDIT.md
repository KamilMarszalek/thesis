# EXISTING_RESEARCH_AUDIT — analiza wcześniejszych eksperymentów (Faza 0)

Zakres: repozytorium `C:\Users\kamil\thesis` (gałąź `research/forecasting-future-returns`, zmiany
niezacommitowane), worktrees Codex (`C:\Users\kamil\.codex\worktrees\*`), artefakty replikacji
(`…/XSEC-TCN-L24-CONTROL-COMPLETION-AND-FROZEN-REPLICATION-1/artifacts/xsec_tcn_l24_control_completion_replication1`,
dalej REPL), `artifacts/TCN_L24_INPUT_REPRESENTATION_ABLATION` (dalej ABL), `docs/thesis/*.md`,
moduły `research/tcn_l24_final_2026`, `research/tcn_input_ablation`, `research/xsec_ranking`.
Żaden z tych artefaktów nie został zmodyfikowany.

## 1. Stan obecnego systemu (fakty z implementacji)

| Element | Stan zweryfikowany w kodzie |
|---|---|
| Model końcowy | `TCN_L24_REPAIRED_FINAL_PRE2026`: TCNRankNet (moduł zamrożony SHA 6cba152c…), 22 kanały, hidden 16, 3 bloki rezydualne (po 2 sploty przyczynowe, k = 3, dylatacje 1-2-4, GELU, dropout 0,1), RF = 29, odczyt ostatniej pozycji, głowica Linear(16,16)-GELU-Dropout-Linear(16,1); **5 361 parametrów** (F1: 5 345). Trening na w6 przez 9 epok, ziarno 1735. Test: model badania `models.TCN` ma identyczny `state_dict` i wyjścia (`test_tcn_identical_to_frozen_tcnranknet`). |
| Wejście 22 kanałów | 13 cech spot + 8 zmiennych cech rynku perp (6 BTC: w tym rozbieżność pozycjonowania, 2 ETH), opóźnienie 48 h, + stały kanał `metrics_available` = 1 (w całym zbiorze CV i final stały — potwierdzone w ABL). Opis z zadania jest zgodny z implementacją. |
| Sekwencje | Zamrożone okna L24 tego samego aktywa o dokładnie kolejnych godzinach (po naprawie: brak bfill, brak luk); 4 424 981 kompletnych okien CV. Builder badania odtwarza je bit w bit. |
| Etykiety | `exec_train_raw` (72 h, jądro dostarczenia, minus mediana przekroju), winsoryzacja P1/P99 per fold z treningu (granice zarchiwizowane w kontrakcie REPL). Ewaluacja: `execution_72h` (xsec4). |
| Strata | `cost_aware_ranknet_loss`, alpha_tail = 2 (moduł SHA 43a92b7b…): pary w przekroju godzinowym ważone |Δy| i wagą ogonów. |
| Strategia | `TCN_L24_CAUSAL_EXECUTION_V1` (`research/tcn_l24_final_2026/causal_execution.py`): persistence 72 h, kwintyle, sizing, blend 50/50 z B3 (`return_168h_rank`), budżet obrotu, koszt 15 pb/stronę, przyczynowy funding; PRODUCT = 0,669608·SLEEVE + 0,330392·TREND. |
| Audyt przyczynowości | `docs/thesis/full-causality-audit.md`, `causal-execution-audit.md`; testy `research/tests/xsec/test_tcn_*` (89 testów — wszystkie zaliczone 2026-12-05 przed zamrożeniem protokołu). |

## 2. Klasyfikacja wcześniejszych wyników

### 2.1 Poprawne metodologicznie i bezpośrednio porównywalne (wykorzystane bez ponownego uruchamiania)

| Wynik | Źródło | Zastosowanie w badaniu |
|---|---|---|
| Replikacja TCN L24 po naprawie (6 foldów, ziarno k = 0, przepis historyczny) | REPL `predictive_results.json`, predykcje OOF | definicje foldów, wierszy, okien, granic winsoryzacji; regresja trenera |
| Ablacja wejścia F0/F1/F2 (A/B/C), 6 foldów × 5 ziaren, przepis historyczny; IC A 0,0762 ± 0,0053, B 0,0824 ± 0,0042, C 0,0644 ± 0,0062; Sharpe SLEEVE 1,433 / 1,383 / 1,457; PRODUCT 1,632 / 1,619 / 1,512 | ABL `REPORT.md`, `eval/*`, `runs/cv/{A,B,C}/s{0..4}` | faza 2 (F0–F2), referencje TCN_REF_F0/F1 w fazie 8; **uwaga:** wyniki na w3–w5 są znane, więc nie są używane do decyzji |
| Test równoważności stałego kanału (przeniesienie wag do biasu): maks. |Δ| ≤ 4,44e-16 | ABL `verification/` | odpowiedź na wymagany test; powtórzenie w audycie |
| Analiza dostępności metryk (częstość wartości zastępczych) | ABL `availability/` | Q6/Q7 |
| Modele końcowe w6 (A i B, 5 ziaren, w tym A_1735) i ich ewaluacja 2026 | ABL `runs/final`, `eval/final_2026` | referencje retrospektywy 2026 (2026 już analizowany — nie jest niezależnym testem) |
| Ewaluator badania vs ABL B_s0 w2 | `evaluate.py` | IC godzinowe identyczne (maks. |Δ| = 0), dzienne stopy STANDALONE/SLEEVE/PRODUCT identyczne (maks. |Δ| = 0) |

### 2.2 Wyniki eksploracyjne lub nieporównywalne (tylko kontekst / benchmark historyczny)

| Wynik | Powód |
|---|---|
| XSEC-6 Ridge (`artifacts/xsec6`, `xsec_dl1/ridge_matched_predictions.parquet`) | inne wejście (cechy przekrojowe decyzji), inny cel treningu; używany jako HIST_RIDGE_XSEC6 na kluczach OOF badania |
| XSEC-DL-1 MLP vs Ridge (MLP lepszy predykcyjnie) | inne wejście i etykieta; HIST_MLP_XSEC_DL1 |
| EXEC_RANK (IC 0,1196 vs TCN 0,0714 w REPL) | model rankingowy o innym zestawie informacji; HIST_EXEC_RANK — benchmark historyczny, nie dowód przewagi architektury |
| XSEC-ATTN-1 (Transformer przekrojowy: uwaga zapada się), TEMP-DL-1 (Transformer czasowy, ΔIC ujemne) | inne zadania/wejścia, przed naprawą sekwencji |
| Warianty TCN Codex (tcn_attention, tcn_gated itp.), GHP E1/E2 (TCN IC 0,107 vs Ridge 0,0895) | inny potok danych i uniwersum, brak wspólnych kluczy |
| Benchmark kosztu tego badania (`benchmark/`, w2, ziarno 0; smoke w0) | pomiar czasu; ujawnia pojedyncze krzywe na foldach strojących — jawnie odnotowane w protokole |

### 2.3 Wymagające ponownego przeliczenia

| Wynik | Działanie |
|---|---|
| Porównanie rodzin modeli (brak wspólnego potoku) | faza 3 badania |
| Badanie długości sekwencji | faza 4 badania (wspólny nośnik L48) |
| Ridge porównywalny z modelami głębokimi (te same wiersze, okna, etykiety) | `ridge.py` (7 wariantów, 6 α) |

### 2.4 Unieważnione przez później wykryte problemy

| Wynik | Problem |
|---|---|
| Ablacja historii L6/L12/L24 (`docs/thesis/model-training.md`, worktree `tcn_history_ablation`) | sekwencje sprzed naprawy: uzupełnianie wsteczne (bfill) i 128 685 okien nieciągłych; wyniki nie mogą uzasadniać wyboru L24 |
| Wcześniejsze wersje symulatora (przed `CAUSAL_EXECUTION_V1`) | zidentyfikowane zależności od przyszłej dostępności — nie używane |
| DIR-EARLY LSTM/GRU (prognoza kierunkowa) | inne zadanie (klasyfikacja kierunku), błędne przesłanki danych; nieważne dla rankingu |

### 2.5 Zaplanowane, ale niewykonane (przed tym badaniem)

F3 SPOT_ONLY, F4 SPOT_BTC, F5 SPOT_ETH; porównanie MLP/LSTM/GRU/Transformer we wspólnym potoku;
ablacja funkcji straty (L0–L2); badanie szerokości/głębokości TCN; L48; komponenty strategii
i wrażliwość na koszty/opóźnienia dla nowych kandydatów.

## 3. Pochodzenie konfiguracji referencyjnej TCN

Zgodnie z `docs/thesis/model-training.md` szerokość 16, dylatacje 1-2-4 (dobrane tak, by RF ≥ L)
i liczby epok historycznych (11, 8, 9, 8, 7, 15; końcowo 9) pochodzą z wcześniejszych prac
rozwojowych, a nie z udokumentowanego przeszukiwania; ich zasadność jest przedmiotem fazy 3–4
(Q3). Krzywe uczenia z pomiaru kosztu (w2, ziarno 0) sugerowały, że najlepszy IC OOF wielu rodzin
występuje po 1–3 epokach — to obserwacja pojedyncza, nie wynik badania.

## 4. Wnioski audytu dla protokołu

1. Dane, okna, etykiety, foldy i symulator są przejmowane bez zmian (zweryfikowane bitowo/testami).
2. F0/F1/F2 TCN nie są trenowane ponownie; trener badania odtwarza ABL B_s0.
3. Ponieważ wyniki ABL na wszystkich foldach są znane, rozdzielenie strojenia (w0–w2) i potwierdzenia
   (w3–w5) chroni decyzje nowe; ograniczenie to jest opisane w protokole i raporcie.
4. Benchmarki historyczne są raportowane osobno i nie są dowodem przewagi.
