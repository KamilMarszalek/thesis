# CAUSALITY_AND_REGRESSION_AUDIT — THESIS-EXPERIMENTAL-STUDY

Data: 2026-12-06. Kod kontroli: `research/thesis_experimental_study/audit.py` → `audit/audit_checks.json`
(16/16 PASS). Wyniki testów: `preflight/*.txt` (przed treningami, 2026-12-05) oraz `audit/*_post.txt`
(ponowne uruchomienie po zakończeniu badań, 2026-12-06).

Rozróżnienie wymagane specyfikacją: **[W]** — wcześniejsze wyniki audytów niezmienionych komponentów,
**[P]** — kontrole ponownie wykonane, **[N]** — nowe kontrole tego badania, **[F]** — kontrole nieudane,
**[U]** — obszary nieweryfikowalne.

## 1. Komponenty i ich status

| Komponent | Zmieniony w badaniu? | Podstawa poprawności |
|---|---|---|
| Dane źródłowe, uniwersum, cechy spot i 8 metryk rynkowych | nie (tablice zamrożone A/B/C, tylko wybór kolumn) | [W] `docs/thesis/full-causality-audit.md`; [P] testy przyczynowości (63); [N] `inputs/representation_checks.json` (F3–F5 = kolumny B, zgodność bitowa) |
| Maski dostępności (F2, opóźnienie 48 h) | nie (tablica C z ablacji) | [W] ablacja reprezentacji; [P] `test_tcn_input_ablation*` (26 + 2) |
| Okna sekwencji L6/L12/L48 | **tak (nowe)** | [N] `test_window_core_prefix_invariance_and_exactness`; budowniczy odtwarza zamrożone L24 bit w bit (`inputs/windows_build.json`) |
| Etykieta ewaluacyjna `execution_72h` na wierszach CV | **tak (nowe wyrównanie)** | [N] `inputs/eval_label_build.json` |
| Modele MLP, LSTM, GRU, Transformer, LINEAR | **tak (nowe)** | [N] 53 testy badania (sekcja 3) |
| TCN | nie (identyczny z zamrożonym TCNRankNet) | [N] `test_tcn_identical_to_frozen_tcnranknet`; [P] regresja przebiegu (sekcja 4) |
| Funkcje straty L1–L3 | nie (zamrożony moduł) | [N] `test_losses_match_frozen_implementation`; L0 (MSE) nowa — test skończoności |
| Ridge (rozwiązanie zamknięte, GPU) | **tak (nowy)** | [N] `test_ridge_solution_matches_lstsq` |
| Symulator TCN_L24_CAUSAL_EXECUTION_V1 | nie | [W] `docs/thesis/causal-execution-audit.md`; [P] `test_tcn_causal_execution` (11) |
| Warianty ekonomiczne (okno persistence, opóźnienie, budżet, koszt) | **tak (kompozycje)** | [N] równoważność bitowa wariantu bazowego (sekcja 4) |

## 2. Kontrola danych i chronologii ([N], `audit_checks.json`)

| Kontrola | Wynik | Dowód |
|---|---|---|
| Protokół JSON i MD niezmienione od zamrożenia | PASS | SHA vs `PROTOCOL_FREEZE.json` |
| Zamrożony kod (common, data, models, losses, train, ridge, evaluate, select, labels, plan, build_inputs) niezmieniony | PASS | SHA 11 plików |
| Wszystkie przebiegi badania rozpoczęte po zamrożeniu protokołu | PASS | `runs/*/started.json` (pomiary `BENCH_`/`TIME_`/`SMOKE_` wyłączone — etap przedprotokołowy, w2) |
| Przebiegi K rozpoczęte po `CANDIDATES_FROZEN.json` | PASS | 70 przebiegów `K_*` |
| Żadna ewaluacja w3–w5 przed `CANDIDATES_FROZEN.json` | PASS | 1503 pliki cache; pierwszy 2026-12-06 01:06 UTC (po zamrożeniu) |
| Krzywe uczenia (wybór epok) wyłącznie na foldach T | PASS | wszystkie specyfikacje `curve` mają foldy ⊆ {0,1,2}; dodatkowo `train.py` odmawia innych |
| Konwencja ziaren `1729 + w + 1000·k` | PASS | każdy `fold.json` |
| Przerwa ≥ 73 h między ostatnim pochodzeniem treningowym a pierwszym ocenianym znacznikiem | PASS | w0–w5: 74 h; w6: 74 h do 2026-01-01 |
| `FINAL_FREEZE.json` przed ewaluacją 2026; decyzja K przed 2026 | PASS | znaczniki czasu plików |

**Kontrola nieudana i jej przyczyna [F→poprawiona definicja].** Pierwsze uruchomienie kontroli przerwy
dla w6 zwróciło FAIL (1 h): `final_infer_idx` zaczyna się 2025-12-28 23:00, tuż po końcu treningu. Te
wiersze służą wyłącznie rozbiegowi 72 h persistence zamrożonego replayu V1; okres oceniany (IC
i ekonomia) zaczyna się `backtest.START` = 2026-01-01 00:00, 74 h po ostatnim pochodzeniu
treningowym. Zmieniono definicję kontroli (pomiar do początku okresu ocenianego, rozbieg zapisany
osobno), nie dane ani tolerancję. Zapis obu wersji: `RESEARCH_PROGRESS.md`, etap 9.

## 3. Testy modeli ([N], `research/tests/xsec/test_thesis_experimental_study.py`, 53 przypadki)

| Test | Zakres |
|---|---|
| `test_forward_backward_finite` | skończone wyjście, strata i gradienty dla 6 rodzin × reprezentacje |
| `test_eval_scores_independent_of_batch_composition` | predykcja próbki nie zależy od składu porcji (tryb eval) |
| `test_checkpoint_round_trip` | zapis/odczyt `model.pt` daje identyczne predykcje |
| `test_sequence_models_are_causal_in_time` | zmiana przyszłych pozycji okna nie zmienia wyjść dla wcześniejszych pozycji (LSTM, GRU, TCN, Transformer z maską przyczynową) |
| `test_tcn_identical_to_frozen_tcnranknet`, `test_tcn_receptive_field_values` | TCN badania = zamrożony TCN; pole recepcyjne |
| `test_matched_parameter_counts` | liczby parametrów konfiguracji zgodne z planem |
| `test_window_core_prefix_invariance_and_exactness` | okna L: niezmienniczość względem usunięcia przyszłych rekordów, dokładne godziny |
| `test_inner_split_purge`, `test_losses_match_frozen_implementation`, `test_ridge_solution_matches_lstsq`, `test_sweep_budget_and_uniqueness` | przerwa podziału wewnętrznego, straty, Ridge, budżet przeglądów |

Wyniki: przed treningami 53/53 (`preflight/study_tests.txt`); po badaniu 53/53 (`audit/study_tests_post.txt`).

## 4. Regresja systemu ([P] i [N])

| Kontrola | Wynik | Źródło |
|---|---|---|
| Testy przyczynowości i wykonania istniejącego systemu (7 plików, 63 przypadki) | 63/63 PASS (przed: 89/89 łącznie z ablacją) | `audit/existing_causality_tests_post.txt` |
| Testy ablacji reprezentacji (26) | 26/26 PASS | `audit/input_ablation_tests_post.txt` |
| Istniejący końcowy TCN (A_1735) przez kod ewaluacji 2026 badania vs archiwalny rejestr V1 | maks. |różnica| = 0,0; indeks identyczny | `eval/final_2026/final_2026_summary.json` |
| Ablacja A_s0 (final) = istniejący końcowy TCN w 2026 | Sharpe SLEEVE 2,141 = 2,141 | jw. |
| Wariant ekonomiczny bazowy (`econ.simulate`, okno 72 h, opóźnienie 0, budżet ×1) vs zamrożone warstwy | różnica dziennych zwrotów 0,0 (STANDALONE i SLEEVE, 184 dni, ABL_B_s0 w2); przeliczenie kosztu 15 pb z rejestru godzinowego — 0,0 | `RESEARCH_PROGRESS.md`, etap 7 |
| Przebieg badania TCN M (F1, lr 1e-3) vs ablacja B, s0, w2, epoka 9 | IC 0,073242 vs 0,073246 (|Δ| 4e-6 < 0,002) | `RESEARCH_PROGRESS.md` |
| CTRL_TCN (K, 5 ziaren) vs ablacja B na K | IC 0,075332 vs 0,075333; SLEEVE 2,22114 vs 2,22128 — zgodność do niedeterminizmu GPU, nie bitowa | `MODEL_COMPARISON_RESULTS.csv` |

## 5. Incydenty techniczne

* `P4_GRU_layers2`, `P4_GRU_layers3`: proces zakończony kodem 0xC0000409 (STATUS_STACK_BUFFER_OVERRUN)
  **po** zapisaniu wszystkich `fold.json` i `completed.json` (3 ziarna × w0–w2). Wiersze FAILED
  pozostawiono w `queue/P4a_sweeps.ledger.jsonl`; wyniki uznano za ważne, bo awaria wystąpiła przy
  zamykaniu procesu (sumy SHA predykcji i checkpointów zapisane w `fold.json`). Nie wpływa to na wybór
  (oba warianty poza zbiorem bliskim).
* Kontrola przerwy w6 — patrz sekcja 2.

## 6. Obszary nieweryfikowalne [U]

* Rzeczywiste historyczne momenty publikacji metryk rynku kontraktów (open interest, long/short,
  taker) — przyjęta konwencja opóźnienia 48 h jest założeniem, nie dowodem dostępności.
* Niekompletna historia finansowania: rejestr godzinowy zawiera `funding_unknown_gross`; luki
  finansowania są obsługiwane przez zamrożoną regułę przyczynową V1, ale ich wpływ ekonomiczny nie
  jest w pełni znany.
* Świece bez transakcji i ceny wykonania: obsługiwane regułami V1 (bez zmian w badaniu).
* Niedeterminizm GPU: powtórzenia nie są identyczne bitowo (różnice rzędu 1e-6 IC).
* Rok 2026 był analizowany przed tym badaniem (ablacja reprezentacji) — nie stanowi testu
  niezależnego; kontrola chronologii dotyczy wyłącznie decyzji tego badania.
