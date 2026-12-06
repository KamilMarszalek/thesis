# RESEARCH_PROGRESS — THESIS-EXPERIMENTAL-STUDY

Specyfikacja: `C:\Users\kamil\OneDrive\Desktop\RESEARCH_TASK.md`. Protokół: `EXPERIMENT_PROTOCOL.md`
(+ `.json`, zamrożony: `PROTOCOL_FREEZE.json`, SHA protokołu JSON ee50b829…). Kod:
`research/thesis_experimental_study/`. Po wznowieniu sesji: przeczytać specyfikację, protokół,
ten plik i `queue/*.ledger.jsonl`; kontynuować od ostatniego zweryfikowanego etapu.

## Stan etapów

| Etap | Status | Dowód |
|---|---|---|
| 0 Audyt | UKOŃCZONY | `EXISTING_RESEARCH_AUDIT.md` |
| Dane pochodne (okna L48, kontrola reprezentacji, etykieta ewaluacyjna) | UKOŃCZONY | `inputs/*.json` |
| Testy przed treningami | ZALICZONE (53 + 89) | `preflight/*.txt` |
| 1 Protokół | ZAMROŻONY 2026-12-05 | `PROTOCOL_FREEZE.json` |
| Ridge (7 wariantów × 6 foldów) | UKOŃCZONY | `queue/RIDGE_cv.ledger.jsonl` |
| 3 Przesiew rodzin (22 konfiguracje × 3 ziarna × T) | UKOŃCZONY 2026-12-05 20:35 (4,28 h z 9 h) | `analysis/phase3_screening.csv` |
| 2 F3–F5 na TCN (6 foldów × 5 ziaren) | TRENING UKOŃCZONY (1,14 h); tabela T: `analysis/phase2_T.csv`; K po odślepieniu | `queue/P2_representation.json` |
| 3b ziarna 3–4 best-of-budget, ekonomia T, shortlista | UKOŃCZONY: GRU M + TCN S | `ARCHITECTURE_SHORTLIST.md` |
| 4 Finaliści: przeglądy, kombinacje, długość sekwencji | UKOŃCZONY; A*: GRU hidden16, TCN blocks2; L* = 6 dla obu | `analysis/phase4a_sweeps.csv`, `analysis/phase4_A_star.json` |
| 5 Strata i reprezentacja finalistów | UKOŃCZONY (0,95 h): CAND_GRU = F5×L1, L6, E*12; CAND_TCN = F1×L1, L6, E*12 | `analysis/phase5_selection.json` |
| 8 Zamrożenie kandydatów, potwierdzenie na K | ZAMROŻONO 2026-12-06 ~02:35; trening K UKOŃCZONY 04:05 (14/14, 1,98 h z 10 h); **final_decision: TCN_REF_F0 (żaden kandydat nie przeszedł bramki Sharpe)** | `CANDIDATES_FROZEN.json`, `queue/K_confirm.ledger.jsonl` |
| 7 Ekonomia, komponenty, wrażliwość | UKOŃCZONY (420 symulacji; TCN_REF_F0, RIDGE_BEST, CAND_GRU informacyjnie) | `ECONOMIC_RESULTS.csv`, `analysis/phase7_*` |
| 8b Trening w6, retrospektywa 2026 | UKOŃCZONY (trening 0,10 h z 3 h; ewaluacja 2026 zamrożonym kodem) | `FINAL_FREEZE.json`, `eval/final_2026/` |
| 9 Audyt przyczynowości i regresji | UKOŃCZONY: 16/16 kontroli, testy 53 + 63 + 26 zaliczone | `audit/audit_checks.json` |
| Raporty końcowe i wykresy | UKOŃCZONY 2026-12-06: 17 artefaktów specyfikacji, 26 wykresów (PDF+SVG+CSV), rejestr 974 wierszy | `FINAL_REPORT.md`, `FINAL_MODEL_SELECTION.md`, `THESIS_UPDATE_GUIDE.md`, `CAUSALITY_AND_REGRESSION_AUDIT.md`, `figures/` |

## Decyzje i bramki

* 2026-12-05: wybór epok przez krzywe uczenia na T (zamiast wewnętrznego early stopping: ES na
  90-dniowym wewnętrznym okresie wybierał epokę 1 we wszystkich rodzinach — pomiar `benchmark/`).
* 2026-12-05: zadania GPU uruchamiane sekwencyjnie (równoległe procesy powodowały 10–20× spowolnienie).

## Uwagi

* Wyniki F0/F1/F2 TCN na foldach K są znane z wcześniejszej ablacji — nie służą decyzjom.

## Przesiew rodzin (T = w0–w2, 3 ziarna, krzywe 12 epok)

* Kontrola regresji: P3_TCN_M_lr1e-3 s0 w2, epoka 9 = 0,073242 vs ablacja B_s0 0,073246 (|Δ| 4e-6 < 0,002) — ZALICZONA.
* E* (argmax średniej ruchomej 3-pkt) wynosi 1–4 we wszystkich rodzinach; liczby epok z historycznej
  konfiguracji (11/8/9) leżą daleko za optimum (np. TCN M: krzywa w2 0,093 → 0,061).
* Najlepsze T-IC (best-of-budget): GRU M lr1e-3 0,1160; TCN S 0,1145; GRU S 0,1130; TCN M 0,1124;
  MLP M lr3e-4 0,1110; TRANSFORMER L 0,1096; LSTM S 0,1082; LINEAR (NN) 0,1080.
  Ridge RIDGE_DH α=1: 0,1208 (wyżej niż wszystkie sieci na T — wynik do weryfikacji na K).
* Best-of-budget per rodzina → kolejka `P3b_seeds` (ziarna 3–4, stałe E*).

## Shortlista (2026-12-05 ~22:10)

* Finaliści wg zamrożonej reguły: GRU M lr1e-3 (T-IC5 0,1164) i TCN S lr1e-3 (0,1148); remis w
  slocie 1 rozstrzygnięty Sharpe SLEEVE na T (0,514 vs 0,471). Brak wykluczeń bramkami.
* `linear_competitive = true`: RIDGE_DH α=1 T-IC 0,1208 > najlepsza sieć; ale SLEEVE Sharpe Ridge na T 0,155.
* F0–F5 na T (TCN, epoki historyczne): IC F3 0,102 > F4 0,096 > F1 0,089 > F5 0,088 > F0 0,078 > F2 0,065;
  Sharpe SLEEVE odwrotnie (F2 1,12; F3 0,46).

## Incydenty techniczne

* 2026-12-05 ~23:00, P4a: zadania P4_GRU_layers2 i P4_GRU_layers3 zakończyły proces kodem
  3221226505 (0xC0000409, STATUS_STACK_BUFFER_OVERRUN, Windows) **po** zapisaniu wszystkich wyników:
  każde z 3 ziaren ma `completed.json` i `fold.json` dla w0–w2, log kończy się wpisem fold w2 ziarna 2.
  Awaria nastąpiła przy zamykaniu procesu (wielowarstwowy GRU/cuDNN), nie w trakcie treningu ani
  oceny. Wyniki uznane za technicznie poprawne (kryterium `technical_ok` sprawdza pliki przebiegów);
  wpis „FAILED” w ledgerze pozostawiony bez zmian jako ślad incydentu.

## Etap 4a (2026-12-06 00:30)

* GRU: żaden wymiar nie poprawia T-IC o ≥ δ/2 (najlepsze REF/head0 0,1159). Zbiór bliski (w obrębie δ):
  REF, hidden16, dropout0.2, head0, head32 → SEL_SIMPLE: **hidden16** (2 161 parametrów, T-IC 0,1130).
  Głębsze (2–3 warstwy) i szersze (64/128) GRU gorsze (0,106–0,110).
* TCN: poprawia tylko kernel2 (0,1163, +0,0018 ≥ δ/2) → brak kombinacji (potrzebne ≥ 2 wymiary).
  Zbiór bliski: kernel2, REF, dil111, dropout0.2, blocks2 → SEL_SIMPLE: **blocks2** (dylatacje [1,2],
  1 137 parametrów, T-IC 0,1136). Szersze TCN (16/32/64 kanałów) i 4 bloki gorsze (0,108–0,112).
* Długość sekwencji: P4L (L 6/12/24/48 na wspólnym nośniku L48; TCN z dylatacjami [1,2,4,8], RF 61).

## Długość sekwencji P4L (2026-12-06 ~01:20, 0,66 h z 6 h)

Wspólny nośnik L48 (te same próbki dla wszystkich L), 3 ziarna, krzywe; TCN z dylatacjami [1,2,4,8].

| Finalista | L6 | L12 | L24 | L48 | L* (SEL_SIMPLE, złożoność = L) |
|---|---:|---:|---:|---:|---|
| GRU hidden16 | 0,1088 | 0,1064 | 0,1059 | 0,1099 | **6** (zbiór bliski: L6, L48) |
| TCN blocks2 | 0,1134 | 0,1104 | 0,1087 | 0,1058 | **6** (zbiór bliski: L6, L12) |

Dłuższa historia nie poprawia T-IC; dla TCN monotonicznie pogarsza. Etap 5 (P5_loss_rep, 18 zadań,
budżet 12 h) uruchomiony przy (A*, L* = 6).

## Etap 5 — strata i reprezentacja (2026-12-06 ~02:20, 0,86 h z 12 h)

Przy (A*, L* = 6), 3 ziarna, krzywe 12 epok, T-IC:

| Wariant | GRU | TCN |
|---|---:|---:|
| BASE (F1, L3) | 0,1113 | 0,1152 |
| L0 MSE | 0,1099 | 0,0916 |
| **L1 RankNet (jednolite wagi par)** | **0,1300** | **0,1293** |
| L2 RankNet ważony \|Δy\| | 0,1154 | 0,1159 |
| F0 | 0,1102 | 0,1152 |
| F2 | 0,1139 | 0,1162 |
| F3 | 0,1164 | 0,1150 |
| F4 | 0,1121 | 0,1157 |
| F5 | 0,1166 | 0,1117 |

* L1 daje +0,019 (GRU) i +0,014 (TCN) względem L3 (strata systemu) — największy efekt w badaniu,
  powyżej Ridge (0,1208). Krzywa L1 nie przeucza się: plateau ~0,128–0,130 od epoki 3 do 12
  (E* = 10 GRU, 12 TCN leży na płaskim plateau; różnice < 0,002, limit E_max = 12 nie jest wiążący).
  Ważenie ogonów (L3) i różnic (L2) obniża IC i przyspiesza przeuczenie.
* Interakcja (jedna na finalistę): GRU F5 × L1, TCN F2 × L1 — kolejka P5_combo.

## Zamrożenie kandydatów (2026-12-06 ~02:35)

* Interakcje: GRU F5×L1 0,1306 (wybrany — 15 kanałów < 21), TCN F2×L1 0,1289 (nie wybrany; wybrany L1 na F1, 0,1293).
* `CANDIDATES_FROZEN.json` zapisany przed jakimkolwiek dostępem do K. final_decision: referencja TCN_REF_F0;
  kandydaci CAND_GRU, CAND_TCN, RIDGE_BEST (benchmark liniowy jako pełnoprawny kandydat — interpretacja protokołu
  zapisana w pliku). Druga rodzina Holma: CAND_GRU (wyższy T-IC) vs RIDGE_BEST i vs MOMENTUM.
* Kod zestawiający: `research/thesis_experimental_study/confirm.py` (niezamrożony; reguły w `select.py` bez zmian).

## Etap 7 — przygotowanie (2026-12-06 ~04:10)

* Kontrola równoważności: `econ.simulate` (persistence 72 h, opóźnienie 0, budżet ×1) dla ABL_B_s0 w2
  odtwarza zamrożone warstwy STANDALONE i SLEEVE z `evaluate.economic_fold` z różnicą 0,0 (184 dni);
  przeliczenie kosztu 15 pb z rejestru godzinowego również daje różnicę 0,0.
* Obserwacja: budżet obrotu wiąże w ~98 % godzin (obrót = 1/365 kapitału na godzinę we wszystkich
  warstwach), więc wariant budżetu ×0,5/×2 jest istotną osią wrażliwości.
* Tabele wynikowe zbudowane z zapisanych analiz (`tables.py`): FEATURE_ABLATION_RESULTS.csv,
  ARCHITECTURE_TUNING_RESULTS.csv, TCN_ARCHITECTURE_RESULTS.csv, LOSS_ABLATION_RESULTS.csv,
  COMPUTATIONAL_EFFICIENCY.csv.

## Etap 8 — potwierdzenie na K (w3–w5), wynik reguły zamrożonej

Godzinowy IC na K (średnia ziaren), Sharpe = średnia z Sharpe'ów ziaren (dzienne netto, K łącznie):

| Grupa | K-IC | ΔIC vs TCN_REF [95 % CI] | STANDALONE | SLEEVE | PRODUCT |
|---|---:|---|---:|---:|---:|
| TCN_REF_F0 (obecny system) | 0,0741 | — | 2,049 | **2,299** | 2,098 |
| CAND_GRU (F5, L1, L6) | 0,1067 | +0,0326 [0,018; 0,047], 3/3 foldy | 1,184 | 1,584 | 1,786 |
| CAND_TCN (F1, L1, L6) | 0,1082 | dodatnia, 3/3 foldy | 1,238 | 1,610 | 1,834 |
| RIDGE_BEST (α 1) | 0,1004 | dodatnia, 3/3 foldy | 0,726 | 1,007 | 1,392 |
| CTRL_TRANSFORMER (hist. epoki) | 0,0781 | eksploracyjnie | 2,044 | 2,323 | **2,174** |

* final_decision (`select.py`, bez zmian): wszyscy trzej kandydaci przechodzą test non-inferiority IC (z dużym
  zapasem — lepsze IC we wszystkich foldach K), ale **nie przechodzą bramki Sharpe SLEEVE** (≥ 2,299 − 0,10).
  Rekomendacja reguły: **pozostawić TCN_REF_F0**. Model końcowy nie jest zmieniany.
* Druga rodzina (Holm): CAND_GRU vs RIDGE_BEST ΔIC +0,0063 [−0,0032; 0,0142], p = 0,11 — brak wyższości;
  CAND_GRU vs MOMENTUM ΔIC +0,134, p < 0,001 — wyższość.
* Główne zjawisko: na K IC i Sharpe są ujemnie powiązane między modelami — warianty z historycznymi
  (późnymi) epokami mają niski IC i najwyższy Sharpe. Diagnostyka trwałości rang score'ów: `compare.py`.
* Kontrola regresji: CTRL_TCN (TCN M, F1, lr 1e-3, epoki historyczne) odtwarza ablację B na K niemal dokładnie
  (IC 0,075332 vs 0,075333; SLEEVE 2,22114 vs 2,22128; ΔIC [−0,0035; 0,0062]) — różnice na poziomie
  niedeterminizmu GPU, nie identyczność bitowa.
* Najlepsze rozwiązanie ekonomiczne na K (PRODUCT): CTRL_TRANSFORMER 2,174 vs TCN_REF_F0 2,098; różnica Sharpe
  PRODUCT +0,083 [−0,099; 0,297], SLEEVE +0,030 [−0,268; 0,316] — opisowo, brak rozróżnialnej przewagi
  (`analysis/phase8_best_economic.json`).
* Diagnostyka (eksploracyjna, `analysis/phase8_score_persistence.csv`): średnia autokorelacja rang score'ów
  przy przesunięciu 24 h vs Sharpe SLEEVE na 22 grupach — korelacja Spearmana −0,59 (IC vs SLEEVE −0,45).
  Modele trenowane dłużej (epoki historyczne) mają rangi mniej trwałe (0,32–0,59) i wyższy Sharpe;
  modele z najwyższym IC mają rangi bardzo trwałe (0,83–0,94) i niższy Sharpe. Przy wiążącym budżecie obrotu
  (98 % godzin) i 72 h persistence warstwa wykonawcza premiuje inną właściwość sygnału niż IC na
  execution_72h — to wyjaśnienie hipotetyczne, nie zweryfikowane eksperymentem przyczynowym.
* Kandydaci do składowych etapu 7: ponieważ rekomendacją jest sam TCN_REF_F0, dołączono kandydata głębokiego
  drugiej rodziny (CAND_GRU) informacyjnie (odstępstwo udokumentowane w `phase7.py`).

## Etap 7 — wyniki (foldy w0–w5, koszt 15 pb, Sharpe średniej dziennej z ziaren)

| Warstwa | TCN_REF_F0 | CAND_GRU | RIDGE_BEST |
|---|---:|---:|---:|
| sygnał bez persistence (RAW STANDALONE) | 1,080 | 0,653 | 0,182 |
| + persistence 72 h (STANDALONE) | 1,096 | 0,704 | 0,300 |
| + B3 (SLEEVE) | 1,486 | 1,050 | 0,585 |
| + TREND (PRODUCT) | 1,661 | 1,469 | 1,104 |
| B3 samodzielnie | 0,778 | 0,778 | 0,778 |
| TREND samodzielnie | 0,836 | | |

* Persistence prawie nie zmienia Sharpe (+0,02 TCN); główny wkład dywersyfikacyjny daje B3 i TREND.
* Opóźnienie 1/2/6 h: SLEEVE TCN 1,486 → 1,482 / 1,479 / 1,465 (pomijalne przy horyzoncie 72 h).
* Budżet obrotu ×0,5: SLEEVE TCN 1,621 (lepiej), ×2: 0,961 (gorzej) — ten sam kierunek dla wszystkich modeli;
  wynik wrażliwości, nie podstawa zmiany konfiguracji (zamrożona strategia bez strojenia).
* Koszt 0 → 45 pb: SLEEVE TCN 1,902 → 0,655; PRODUCT 1,945 → 1,092.
* Różnice Sharpe vs TCN_REF (20-dniowy bootstrap blokowy, `analysis/phase7_sharpe_difference_ci.csv`):
  CAND_GRU SLEEVE na T −0,06 [−0,66; 0,53], na K −0,81 [−1,73; 0,03]; RIDGE SLEEVE na K −1,39 [−2,68; −0,17].

## Etap 8b — retrospektywa 2026 (sty–paź; po FINAL_FREEZE.json, bez wpływu na wybór)

| Model | IC | SLEEVE | PRODUCT |
|---|---:|---:|---:|
| TCN_REF_F0 ENS5 (5 ziaren A) | 0,1052 | 1,891 | 2,000 |
| istniejący końcowy TCN A_1735 | 0,0962 | 2,141 | 2,198 |
| TCN_REF_F1 ENS5 | 0,1027 | 1,964 | 2,068 |
| CAND_GRU ENS5 | 0,1348 | 2,226 | 2,288 |
| CAND_TCN ENS5 | 0,1305 | 2,202 | 2,287 |
| RIDGE_BEST (w6) | 0,1292 | 1,855 | 2,018 |
| MOMENTUM 24 h | 0,0174 | 1,353 | 1,332 |

* Kandydaci vs TCN_REF ENS5: ΔIC GRU +0,030 [0,015; 0,041], TCN +0,025 [0,011; 0,036]; ΔSharpe SLEEVE GRU
  +0,34 [−0,35; 0,96], TCN +0,31 [−0,26; 0,84] — opisowo (`analysis/final_2026_differences_vs_TCN_REF_ENS5.json`).
* Regresja: istniejący końcowy TCN odtwarza archiwalny rejestr V1 z różnicą 0,0; A_s0 = A_1735.
* Rok 2026 był wcześniej analizowany (ablacja reprezentacji) — to retrospektywa, nie test niezależny.

## Etap 9 — audyt

* `audit.py`: 16/16 PASS (integralność protokołu i zamrożonego kodu, chronologia T→K→2026, krzywe tylko na T,
  konwencja ziaren, przerwa ≥ 73 h na każdej granicy, regresja V1). Pierwsza wersja kontroli przerwy dla w6
  zgłosiła FAIL (1 h) — błąd definicji kontroli: wiersze 2025-12-28 23:00–2025-12-31 to rozbieg persistence,
  okres oceniany zaczyna się 2026-01-01 (74 h po ostatnim pochodzeniu treningowym); poprawiono kontrolę, nie dane.
* Testy ponownie uruchomione: 53 (badanie), 63 + 26 (istniejąca przyczynowość i ablacja) — wszystkie zaliczone.
* Zużycie GPU łącznie ≈ 11,3 h (P3 4,28; P2 1,14; P4a 2,08; P4L 0,66; P5 0,95; K 1,98; final 0,10; Ridge 0,06).

## Zamknięcie programu (2026-12-06)

Wszystkie etapy 0–9 ukończone. Rekomendacja zamrożonej reguły: pozostawić TCN_REF_F0; model końcowy
niezmieniony (decyzja o ewentualnej zamianie należy do autora). Nie wykonywano git add/commit/push;
pliki LaTeX pracy nie były modyfikowane. Pozostałe (poza zakresem): eksperyment przyczynowy dla hipotezy
trwałości rang; test prospektywny.

## Dalsze kroki po zamknięciu (decyzja autora 2026-12-06)

Autor wybrał: opcja 1 (praca pozostaje przy istniejącym TCN) + opcja 3 (test prospektywny) + opcja 4 (test
hipotezy trwałości). Projekty protokołów (status PROJEKT, nic nie uruchomiono, brak dostępu do danych od 2026-11):

* `followup/FORWARD_SHADOW_PROTOCOL.md` — FORWARD-SHADOW-1: inkumbent A_1735 vs CAND_GRU ENS5, miesiące od
  2026-11, decyzja po 12 miesiącach (non-inferiority IC −0,005 + bramka Sharpe SLEEVE −0,10); wymaga budowy
  potoku miesięcznego i bramek G1–G4 na danych do 2026-10; pobrania danych tylko po autoryzacji.
* `followup/PERSISTENCE_TEST_PROTOCOL.md` — PERSIST-1: eksploracyjny, w0–w5, transformacje SMOOTH/INNOV/NOISE
  na TCN_REF_F0 i CAND_GRU, 540 symulacji CPU, werdykt SUPPORTED/PARTIAL/NOT SUPPORTED.
* Kolejność: akceptacja → zamrożenie FORWARD-SHADOW-1 → zamrożenie PERSIST-1 → uruchomienie PERSIST-1.

## Zamrożenie protokołów i uruchomienie PERSIST-1 (2026-12-06)

* Autor zaakceptował oba protokoły („Accept, freeze both”). Pliki protokołów pozostawiono bez zmian (status
  „PROJEKT” w treści; akceptację dokumentują pliki zamrożenia).
* `followup/FORWARD_SHADOW_FREEZE.json` (09:45 UTC): SHA protokołu 57d88046…, SHA checkpointów wszystkich ramion
  (inkumbent a0202de5…, CAND_GRU/CAND_TCN/TCN_REF_F0/F1 s0–s4, Ridge w6), reguła decyzyjna, SHA kodu ewaluacji;
  w chwili zamrożenia `data/raw/forward1` zawiera tylko 2026-09 i 2026-10 — żaden model nie ocenił godziny ≥ 2026-11.
  Potok miesięczny jeszcze nie istnieje (bramki G1–G4 przed pierwszym miesiącem).
* Kod PERSIST-1: `research/thesis_experimental_study/persist.py` + testy syntetyczne
  `research/tests/xsec/test_thesis_persist.py` (13 PASS: momenty Z, zgodność SMOOTH/INNOV z implementacją
  referencyjną z restartem/brakiem lagu, determinizm i ziarna NOISE, przyczynowość przy obcięciu przyszłości,
  kierunek zmian trwałości na danych syntetycznych). Żadne dane badania nie były czytane przed zamrożeniem.
* `followup/PERSIST_FREEZE.json`: SHA protokołu 133d067a…, persist.py edd3b841…, SHA zamrożenia FORWARD (kolejność
  zachowana), uwagi interpretacyjne (warunek trwałości w P1/P2 jako kontrola manipulacji; std przekroju
  jednoelementowego = 1; P3 z Z jako wspólnym punktem; „wiążący budżet” = alpha < 1).
* Bramka równoważności (`followup/persist/persist_gate.json`): PASS — surowe score'y przez nowy kod odtwarzają
  rejestry fazy 7 BASE bitowo (różnica dzienna 0,0; indeks i kolumny godzinowe identyczne) dla TCN_REF_F0 s0 w0
  i CAND_GRU s0 w3, warstwy STANDALONE i SLEEVE.
* Uruchomiono 540 symulacji (CPU, 6 procesów); wykres f21 dodany do `make_figures.py` (opcja `persist`).
* **Wynik PERSIST-1 (2026-12-06): NOT SUPPORTED.** 540/540 symulacji (~65 min CPU, 6 procesów). P1 niespełnione
  (SMOOTH72 podnosi Sharpe SLEEVE TCN_REF: 1,494 → 1,561, CI różnicy [−0,16; 0,30]); P2 niespełnione (INNOV1 − Z
  dla CAND_GRU = −0,005, CI [−0,073; 0,067], 2/6 foldów); P3: INNOV < NOISE we wszystkich 3 punktach. Budżet
  wiąże w 98,3 % godzin we wszystkich wariantach; efekty transformacji ≤ ±0,12 Sharpe wobec różnicy modeli 0,45.
  Ramię PERSIST nie jest dodawane do FORWARD-SHADOW-1. Uzupełnienie w `FINAL_REPORT.md` (sekcja na końcu), rys. f21.
* Następny krok FORWARD-SHADOW-1: budowa potoku miesięcznego i bramek G1–G4 na danych ≤ 2026-10-31; pobranie
  2026-11 dopiero po przejściu bramek i za autoryzacją autora.

## FORWARD-SHADOW-1 — potok miesięczny zbudowany, bramki G1–G4 PASS (2026-12-06)

* Kod: `research/thesis_experimental_study/forward_shadow.py` (+ testy `research/tests/xsec/test_forward_shadow.py`, 4 PASS:
  odmowa odczytu miesiąca ≥ 2026-11 bez autoryzacji przed dotknięciem danych, kolejność etapów). Zamrożone moduły
  bez zmian; funkcje zamrożone ze stałą END = 2026-11-01 (observations, market_inputs, labels_2026, final_sim)
  powtórzone z końcem jako parametrem.
* Bramki na danych ≤ 2026-10-31 (`followup/forward_shadow/gates/`), wszystkie **bitowo** (różnica 0,0):
  G1 wejścia odbudowane miesiąc po miesiącu (wiersze źródłowe, flagi pochodzeń, indeksy okien, tensory) dla
  2026-01…10; G2 predykcje 23 ramion ziarnowych + 4 ENS5 (364 192 wiersze; Ridge ze współczynnikami odtworzonymi
  z danych treningowych w6); G3 replay 12 ramion (SLEEVE/STANDALONE) = `eval/final_2026`, rejestr inkumbenta =
  archiwalny rejestr V1; G4 etykiety 2026-01…10 = `labels_2026()`. Wydłużenie replayu o miesiąc: ≤ 1e-17.
* Próba generalna na scratch (udawany start 2026-09; `forward_shadow/rehearsal_2026_09.json`): predict 09 →
  predict 10 → evaluate 09 → stan S_2026-09; predykcje ≤ 3e-7 od referencji (skład partii GPU), IC identyczny,
  stopy dzienne ≤ 7,7e-12.
* Stan startowy `states/S_2026-10.json` (65b79f07…), zamrożenie potoku `forward_shadow/PIPELINE_FREEZE.json`
  (kod a7871773…). Instrukcja: `followup/FORWARD_SHADOW_RUNBOOK.md`.
* Żadne dane od 2026-11-01 nie zostały pobrane ani odczytane. Następny krok: autoryzacja autora na pobranie
  2026-11 (spot/perp/funding + metryki BTC/ETH), potem `predict 2026-11`; ocena listopada po danych grudnia.
* 2026-12-06: autor autoryzował pobranie i etap 1 listopada („Yes, when available”; zapis
  `forward_shadow/authorizations/2026-11.json`). Kontrola dostępności: miesięczne archiwa spot 1h/1d za 2026-11
  jeszcze nieopublikowane (404), futures/funding/metryki dostępne — pobranie wstrzymane do publikacji spot
  (sprawdzanie co 3 h w tej sesji). Nic z 2026-11 nie zostało pobrane.
* 2026-12-06: za zgodą autora kod i małe artefakty badania zacommitowane lokalnie (bez push) na gałęzi
  `research/thesis-experimental-study` wg `COMMIT_PLAN.md`: C1 6e609fca (moduły xsec), C2 487ded98 (TCN L24),
  C3 0b1512ab (kopie kodu zewnętrznego + MANIFEST sha256), C4 f32ba070 (pakiet badania + testy), C5 artefakty.
  Pliki zapisane bez konwersji EOL (`.gitattributes -text`), bajty zgodne z zamrożonymi hashami.
