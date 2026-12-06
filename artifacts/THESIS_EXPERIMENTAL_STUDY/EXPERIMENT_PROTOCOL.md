# THESIS-EXPERIMENTAL-STUDY — zamrożony protokół badawczy

Status: **ZAMROŻONY** przed uruchomieniem jakiegokolwiek treningu badania właściwego (etap `STUDY`).
Skróty SHA-256 tego pliku, wersji maszynowej (`EXPERIMENT_PROTOCOL.json`) oraz kodu wykonawczego są
zapisane w `PROTOCOL_FREEZE.json`; trener (`train.py: check_protocol`) odmawia uruchomienia przebiegu
etapu `STUDY`, jeśli protokół lub zamrożony kod zostały zmienione.

Przed zamrożeniem wykonano wyłącznie: audyt (EXISTING_RESEARCH_AUDIT.md), budowę i weryfikację danych
pochodnych (okna L48, kontrola reprezentacji, wyrównanie etykiety ewaluacyjnej), testy poprawności oraz
pomiary kosztu (`benchmark/`, etap `BENCHMARK`, wyłącznie fold w2, ziarno 0). Pomiary kosztu ujawniły
krzywe uczenia sześciu rodzin na foldzie strojącym w2 (jedno ziarno); fakt ten jest jawnie
odnotowany — w2 należy do foldów strojących, a nie potwierdzających.

## 1. Hipotezy (pytania badawcze → hipotezy robocze)

| Pytanie | Hipoteza H1 (alternatywna) | Test podstawowy |
|---|---|---|
| Q1 DL vs prostsze metody | Najlepszy kandydat głęboki ma wyższy średni Rank IC niż najlepszy benchmark liniowy porównywalny (LINEAR-NN / Ridge) oraz niż najlepszy momentum | potwierdzający, foldy K, bootstrap blokowy, Holm |
| Q2 najlepsza rodzina | Rodziny różnią się T-IC przy porównywalnym budżecie strojenia | eksploracyjny (T), potwierdzenie najlepszych na K |
| Q3 zasadność konfiguracji TCN | Konfiguracja referencyjna (h16, bloki 1-2-4, k3, dropout 0,1, epoki historyczne) nie jest zdominowana w obrębie badanej przestrzeni | badanie szerokości/głębokości + krzywe epok (T), K dla TCN_REF |
| Q4 kompromis | Istnieje konfiguracja o istotnie mniejszej złożoności i T-IC w granicy δ od najlepszej | reguła SEL_SIMPLE |
| Q5 długość historii | T-IC zależy od L ∈ {6, 12, 24, 48} na wspólnym zbiorze próbek | eksploracyjny (T) |
| Q6 metryki rynkowe | F1 (spot + 8 metryk) > F3 (tylko spot); F4/F5 rozdzielają BTC i ETH | F0–F5 na TCN (wszystkie foldy, 5 ziaren), powtórzenie dla finalistów (T) |
| Q7 maski dostępności | F2 (F1 + 8 masek) > F1 | jw. |
| Q8 weighted RankNet | L3 > L2 > L1 > L0 (ranking > regresja; ważenie |Δy| i ogonów pomaga) | finaliści, T, 3 ziarna |
| Q9 komponenty strategii | Persistence, B3 i TREND poprawiają Sharpe netto względem samego sygnału | ekonomia na wszystkich foldach CV |
| Q10 stabilność | Wnioski utrzymują się między foldami, ziarnami i przy kosztach 0–45 pb | rozkłady per fold/ziarno, wrażliwość |

Wynik nierozstrzygający oznacza brak dowodu przewagi, nie dowód równoważności; równoważność
deklarowana jest wyłącznie przez test non-inferiority z marginesem `NI_MARGIN`.

## 2. Dane, próbki i etykiety

* Wiersze CV: `tcn_eligibility_and_supervision.parquet` replikacji (4 708 704 wierszy; 4 424 981
  z kompletnym oknem L24 i `input_ready`). Wiersze final (w6): `final_rows.parquet`.
* Wejścia: tablice zamrożone (A = 22 kanały referencyjne, B = 21 bez stałego kanału, C = 29 z maskami
  — z badania `TCN_L24_INPUT_REPRESENTATION_ABLATION`); reprezentacje F3–F5 są podzbiorami kolumn B,
  zweryfikowanymi bitowo (`inputs/representation_checks.json`). Żadna wartość cechy nie jest
  przeliczana.
* Reprezentacje: F0 BASELINE 22, F1 NO_CONSTANT 21, F2 MISSINGNESS_MASKS 29, F3 SPOT_ONLY 13,
  F4 SPOT_BTC 19 (13 + 6 cech BTC), F5 SPOT_ETH 15 (13 + 2 cechy ETH).
* Okna: L24 = zamrożone indeksy okien (identyczne próbki dla F0–F5 i wszystkich rodzin);
  L6/L12 = ostatnie 6/12 pozycji okna L24 (ten sam zbiór próbek); L48 = nowe okna tego samego aktywa
  o dokładnie kolejnych godzinach, zbudowane tym samym algorytmem, który odtwarza zamrożone L24 bit
  w bit (`inputs/windows_build.json`). Badanie długości sekwencji używa wspólnego nośnika L48
  (4 336 347 wierszy) i ostatnich L pozycji okna L48, więc każda długość widzi te same próbki.
* Etykieta treningowa: `exec_train_raw` (72 h, jądro dostarczenia, minus mediana przekroju),
  winsoryzowana granicami P1/P99 zarchiwizowanymi osobno dla każdego foldu i wyznaczonymi wyłącznie
  na jego zbiorze treningowym. Etykieta ewaluacyjna: `execution_72h` (xsec4), wyrównana do wierszy
  CV (`inputs/eval_label_build.json`).
* Etykieta MSE (L0): dodatkowo standaryzowana średnią i odchyleniem wyznaczonymi na wierszach
  treningowych danego foldu (po winsoryzacji).

## 3. Podziały chronologiczne

Sześć zamrożonych foldów półrocznych (te same co w replikacji i ablacji wejścia):

| Fold | Trening | OOF | Rola |
|---|---|---|---|
| w0 | 2020-09-03 – 2022-06-27 22:00 (rozszerzane) | 2022H2 | **T** strojenie |
| w1 | 2020-09-03 – 2022-12-28 22:00 | 2023H1 | **T** strojenie |
| w2 | 2020-09-03 – 2023-06-27 22:00 | 2023H2 | **T** strojenie |
| w3 | 2021-01-01 – 2023-12-28 22:00 (kroczące 3 lata) | 2024H1 | **K** potwierdzenie |
| w4 | 2021-07-01 – 2024-06-27 22:00 | 2024H2 | **K** potwierdzenie |
| w5 | 2022-01-01 – 2024-12-28 22:00 | 2025H1 | **K** potwierdzenie |
| w6 | 2023-01-01 – 2025-12-28 22:00 | 2025-12-28 23:00 – 2026-10-31 | trening końcowy / retrospektywa 2026 |

Przerwa 73 h między końcem treningu a początkiem OOF (etykieta sięga 72 h + 1 h opóźnienia
realizacji). Brak losowych podziałów.

**Organizacja zagnieżdżona.** Wszystkie decyzje fazy 3–5 (wybór epok, konfiguracji, finalistów,
długości, funkcji straty, reprezentacji) zapadają wyłącznie na foldach T. Foldy K są zaślepione:
`evaluate.guard` odmawia ewaluacji w3–w5, dopóki nie istnieje `CANDIDATES_FROZEN.json` (zapisywany po
zamrożeniu kandydatów). Wyjątki jawne: (a) wyniki F0/F1/F2 TCN (ablacja wejścia) na w3–w5 są już
znane z wcześniejszego badania — nie są używane do żadnej decyzji tego protokołu; (b) przebiegi fazy 2
(F3–F5) i Ridge są trenowane na wszystkich foldach, ale ich wyniki na K są liczone dopiero po
odślepieniu. Rok 2026 nie jest używany do żadnej decyzji.

**Krzywe uczenia (tryb `curve`).** Na foldach T model jest trenowany przez E_max = 12 epok; po każdej
epoce zapisywane są predykcje OOF. Ponieważ plan porcji danej epoki nie zależy od łącznej liczby
epok (`batcher.epoch_permutation(n, epoch, seed)`), a ocena nie zużywa generatora losowego, migawka
po epoce E jest tym samym modelem, co trening przez dokładnie E epok (z dokładnością do
niedeterminizmu GPU). Epoka E* = pierwszy maksymalizator 3-punktowej średniej ruchomej (2 punkty na
brzegach) krzywej uśrednionej po ziarnach i foldach T. Wartość T-IC jest przez to optymistycznie
obciążona (wybór na tych samych danych) — dlatego potwierdzenie odbywa się na K z ustaloną liczbą
epok E*, a rok 2026 również z E*.

## 4. Procedura uczenia (wspólna)

Plan porcji `batcher.build_plan` (całe przekroje godzinowe, budżet 16 384 wierszy, ziarno planu
1729), AdamW (lr wg konfiguracji, wd 1e-4), obcinanie gradientu 1,0, float32, wagi z ostatniej epoki
(lub E*), ziarno modelu `1729 + w + 1000·k` (k = numer zestawu ziaren; dla k = 0 identyczne jak
w historycznym TCN). Strata liczona na przekrojach godzinowych z jednolitą siatką dopełnień; żadna
porcja nie rozcina przekroju. Każdy model ocenia wyłącznie własne okno instrumentu (brak interakcji
próbek w przebiegu w przód; test niezależności od składu porcji).

Funkcje straty: L0 MSE (standaryzowany cel), L1 RankNet standardowa, L2 RankNet ważona |Δy|
(`cost_aware_ranknet_loss`, alpha_tail = 0), L3 weighted RankNet systemu (alpha_tail = 2). L1–L3
pochodzą z zamrożonego modułu strat (SHA 43a92b7b…); te same zasady grupowania, remisów (pary
o Δy = 0 pomijane) i uśredniania.

## 5. Modele i konfiguracje

Wspólny interfejs: x [B, L, C] (chronologicznie) → skalar. Pełne konfiguracje i rzeczywiste liczby
parametrów (F1, L24): `MODEL_CONFIGURATIONS.json`.

| Rodzina | S | M (dopasowana do ~5 tys.) | L | Uwagi |
|---|---|---|---|---|
| LINEAR (NN) | — | 505 | — | spłaszczone okno → Linear(1), uczona tą samą stratą |
| MLP | [4] 2 117 | [10] 5 243 | [36] 18 789 | spłaszczone okno 24×21 |
| LSTM | h16 2 785 | h24 4 929 | h56 18 625 | jednokierunkowy, ostatni stan ukryty |
| GRU | h16 2 161 | h32 5 825 | h64 17 761 | jw. |
| TCN | h8 1 537 | h16 5 345 | h32 19 873 | bloki 1-2-4, k3, RF 29; M ≡ zamrożony TCNRankNet (21 kan.) |
| TRANSFORMER | d8 2 gł. ffn16 2 bl. 1 553 | d16 2 gł. ffn32 2 bl. 5 121 | d32 4 gł. ffn64 2 bl. 18 401 | pre-norm, PE sinusoidalne, maska przyczynowa, odczyt ostatniego tokenu |

Wszystkie głębokie modele mają głowicę Linear(H,16)–GELU–Dropout–Linear(16,1) i dropout 0,1.
Benchmarki deterministyczne: MOM_24 (`return_24h_rank`), MOM_168 (`return_168h_rank`) z godziny
decyzji. Ridge (zamknięta postać, standaryzacja na treningu, wyraz wolny, cel winsoryzowany):
RIDGE_DH (godzina decyzji, 21 cech), RIDGE_L6, RIDGE_L12, RIDGE_SEQ (pełne okno 24×21), RIDGE_DH_F3,
RIDGE_SEQ_F3, RIDGE_SEQ_F2; α ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1, 10}, α i wariant wybierane wyłącznie
na T. Benchmarki historyczne (inna konstrukcja wejść; tylko punkt odniesienia, ograniczone do
kluczy OOF badania, pokrycie raportowane): HIST_RIDGE_XSEC6, HIST_MLP_XSEC_DL1, HIST_EXEC_RANK.

## 6. Fazy, warianty i reguły przejścia

Stałe: δ = 0,003 (margines praktycznej równoważności T-IC), NI_MARGIN = 0,005, SHARPE_GUARD = 0,10,
α = 0,05 (Holm), maks. 2 finalistów. SEL_SIMPLE: zbiór bliski = konfiguracje z T-IC ≥ najlepszy − δ;
wybierana jest najmniej złożona (porządek złożoności zdefiniowany dla każdej decyzji), remis →
wyższy T-IC.

**Faza 2 — reprezentacja na TCN referencyjnym.** TCN M, przepis historyczny (epoki per fold
11, 8, 9, 8, 7, 15), L3, 6 foldów × 5 ziaren: F3, F4, F5 (nowe); F0, F1, F2 przejęte z ablacji wejścia
(trener badania odtwarza przebieg B_s0: korelacja wyników 0,999999999). Wynik opisowy (żadna
decyzja badania nie zależy od K fazy 2); test równoważności stałego kanału przejęty z ablacji
(maks. |Δ| 4,44e-16) i powtórzony w audycie.

**Faza 3 — porównanie rodzin (F1, L24, L3).** Budżet strojenia identyczny dla każdej rodziny
głębokiej: 4 konfiguracje (S, M, L przy lr 1e-3 oraz M przy lr 3e-4) × 3 ziarna × 3 foldy T, krzywe
12 epok (wybór epok wliczony w budżet). LINEAR: lr 1e-3 i 3e-4. Następnie:
* *porównanie kontrolowane* — konfiguracja M, lr 1e-3, epoki historyczne (11/8/9) odczytane z krzywych;
* *porównanie najlepszych konfiguracji* — dla każdej rodziny konfiguracja o najwyższym T-IC
  ("best-of-budget") dostaje ziarna k = 3, 4 (tryb fixed, E*), razem 5 ziaren na T, oraz ocenę
  ekonomiczną na T (SLEEVE, 5 ziaren).
* *Shortlista* (`select.shortlist`): bramki — poprawność techniczna wszystkich przebiegów rodziny,
  dodatni uśredniony po ziarnach IC w każdym foldzie T; sloty 1–2 — najwyższy 5-ziarnowy T-IC; zbiór
  remisowy = rodziny w granicy δ; w remisie wyższy Sharpe SLEEVE na T, potem mniej parametrów.
  Model liniowy jest zawsze zachowany jako pełnoprawny kandydat-benchmark w fazie 8; jeśli najlepszy
  benchmark liniowy (LINEAR-NN lub Ridge) ma T-IC ≥ najlepsza rodzina głęboka − δ, raport zapisuje
  wynik „liniowy konkurencyjny”, a faza 4 obejmuje ograniczone badanie Ridge (α, długość okna,
  reprezentacja — warianty Ridge wymienione wyżej, liczone zawsze, bo koszt jest pomijalny).
* Raport pośredni `ARCHITECTURE_SHORTLIST.md`; zadanie jest kontynuowane.

**Faza 4 — finaliści.** (a) Przeglądy jednego parametru wokół konfiguracji best-of-budget
(`plan.sweeps`, ≤ 14 wariantów, kolejność priorytetu: pojemność → głębokość → dropout → parametry
specyficzne), 3 ziarna × T, krzywe. Konfiguracje identyczne z już wykonanymi są przejmowane.
(b) Do 2 kombinacji: K1 = wszystkie wymiary, których najlepszy wariant poprawił T-IC o ≥ δ/2,
ustawione na najlepsze wartości; K2 = dwa wymiary o największej poprawie (jeśli ≥ 2 wymiary
poprawiły). (c) A* = SEL_SIMPLE po {referencja, przeglądy, kombinacje}, złożoność = liczba
parametrów. (d) Długość sekwencji: A* (dla TCN z dylatacjami zapewniającymi RF ≥ 48, `plan.tcn_cover`)
na wspólnym nośniku L48 dla L ∈ {6, 12, 24, 48}; L* = SEL_SIMPLE, złożoność = L. Wyniki L48 na pełnym
nośniku L48 i L ≤ 24 na nośniku L24 raportowane osobno (opisowo). TCN, jeżeli nie jest finalistą,
otrzymuje wyłącznie ograniczone badanie: hidden ∈ {8, 16, 32, 64}, bloki ∈ {2, 3, 4} (8 i 32 z fazy 3),
oraz analizę epok (krzywe vs epoki historyczne).

**Faza 5 — strata i reprezentacja finalistów** przy (A*, L*): L0, L1, L2 vs L3; F0, F2, F3 (P0)
oraz F4, F5 (P1) vs F1; dokładnie 1 kombinacja interakcyjna na finalistę: najlepsza nie-domyślna
reprezentacja × najlepsza nie-domyślna strata. Wybór: SEL_SIMPLE po wszystkich wariantach fazy 5,
złożoność = (liczba kanałów, ranga straty L0 < L1 < L2 < L3). Kandydat finalisty CANDi = (A*, L*,
strata*, reprezentacja*, lr, E*).

**Faza 6/7/8 — potwierdzenie (K, 5 ziaren, E* ustalone).** Po zapisaniu `CANDIDATES_FROZEN.json`
(kandydaci, E*, wybrane α i warianty Ridge/momentum) trenowane są na K: CAND1, CAND2, best-of-budget
każdej rodziny (w tym LINEAR) oraz — P1 — konfiguracje kontrolowane M. Referencja: TCN_REF_F0 =
istniejące przebiegi ablacji A (5 ziaren, przepis historyczny — dokładnie obecny system);
dodatkowo TCN_REF_F1 (ablacja B).

Reguła rekomendacji (`select.final_decision`), metryka nadrzędna = średni Rank IC na K (ICs godzinowe
uśrednione po 5 ziarnach), różnice sparowane godzina do godziny:
* kandydat bardziej złożony od referencji (złożoność = (klasa rodziny, parametry); klasy:
  momentum 0, liniowe 1, MLP 2, LSTM/GRU/TCN/Transformer 3) musi wykazać wyższość: p Holma
  (bootstrap blokowy 336 h, 2000 losowań, jednostronny) < 0,05, ΔIC > 0 w ≥ 2 z 3 foldów K, Sharpe
  SLEEVE nie gorszy o więcej niż 0,10;
* kandydat nie bardziej złożony — non-inferiority: dolna granica 95 % ΔIC > −0,005 i ten sam warunek
  Sharpe;
* spośród kwalifikujących się wybierany jest najprostszy; bardziej złożony zastępuje go tylko przy
  wiarygodnej przewadze (dolna granica 95 % różnicy > 0 i przewaga w ≥ 2 foldach K);
* brak kwalifikujących się → rekomendacja pozostawienia TCN_REF.
Druga rodzina testów potwierdzających (Holm osobno): najlepszy kandydat głęboki (wyższy T-IC) vs
najlepszy benchmark liniowy porównywalny (LINEAR-NN lub Ridge — wyższy T-IC) oraz vs najlepszy
momentum (wyższy T-IC) — test wyższości. Pozostałe porównania są eksploracyjne (raportowane z CI,
bez deklaracji istotności). Osobno raportowane jest najlepsze rozwiązanie ekonomiczne (Sharpe
PRODUCT na K) — opisowo, z CI różnicy względem TCN_REF.

Zastąpienie modelu końcowego systemu wymaga akceptacji autora; badanie formułuje jedynie
rekomendację.

**Faza 7 — ekonomia** wyłącznie zamrożonym symulatorem TCN_L24_CAUSAL_EXECUTION_V1 (persistence 72 h,
kwintyle, sizing, blend 50/50 z B3, budżet obrotu, koszt 15 pb jednostronnie, przyczynowy funding),
bez strojenia pod model. Warstwy: STANDALONE, SLEEVE, PRODUCT = 0,669608·SLEEVE + 0,330392·TREND.
Komponenty (wszystkie foldy CV, rekomendowany model, TCN_REF, najlepszy Ridge): sygnał bez
persistence (okno 1), z persistence, + B3, + TREND; B3 samodzielnie; TREND samodzielnie; ekspozycja
brutto/netto raportowana dla każdej warstwy (Sharpe jest niezależny od skali dźwigni; porównania
zwrotów raportowane także przy wyrównanej zmienności). Wrażliwość (ustalona z góry): koszt
jednostronny {0; 7,5; 15; 22,5; 30; 45} pb; dodatkowe opóźnienie {0, 1, 2, 6} h (przesunięcie
znaczników sygnału — przyczynowe); budżet obrotu ×{0,5; 1; 2} (P1). Rachunkowość: stały kapitał
odniesienia (dzienne stopy netto sumowane), CAGR raportowany wyłącznie dla krzywej kapitalizowanej
i oznaczony.

**Faza 8b — trening końcowy i 2026.** Po decyzji na K, przed dostępem do 2026: zapis
`FINAL_FREEZE.json` (konfiguracje, E*, ziarna, kod ewaluacji 2026). Kandydaci i rekomendowany model
trenowani na w6 przez E* epok, 5 ziaren `1729 + 6 + 1000·k`; forma wdrożeniowa ENS5 (średnia
z-score per godzina z 5 ziaren) zadeklarowana z góry, raportowany także rozkład per ziarno.
Referencje: istniejący końcowy TCN (A, 5 ziaren ablacji, w tym A_1735), F1 (B), Ridge (w6), momentum.
2026 jest retrospektywą na wcześniej analizowanym okresie, nie niezależnym testem.

## 7. Metryki i niepewność

Predykcyjne (execution_72h, Spearman ze średnimi rangami, przekroje z ≥ 20 skończonymi etykietami;
przekroje poniżej progu pomijane i liczone): średni i mediana IC, odchylenie, ICIR godzinowy, udział
dodatnich, kwantyle, IC ogonów (górny+dolny kwintyl), nadwyżka górnego/dolnego kwintyla i spread
Q5−Q1, wyniki per fold i per ziarno. Agregacja: IC godzinowe → średnia w foldzie → średnia foldów
(T-IC) lub średnia godzinowa łączna (K). Ekonomiczne: wynik netto, stopa zwrotu (suma), roczna,
CAGR (krzywa kapitalizowana), Sharpe, Sortino, MDD, Calmar, zmienność, obrót, ekspozycja, koszty,
funding, wyniki miesięczne i roczne. Niepewność: bootstrap blokowy 336 h (IC; sparowany), bootstrap
20-dniowych bloków w foldach (Sharpe; helper replikacji). Brak założenia niezależności godzin.

## 8. Budżet obliczeniowy (GPU RTX 5050 8 GB, przebiegi sekwencyjne)

Zmierzone czasy epoki (w2): LINEAR 1,1 s, MLP 1,2, LSTM 2,5, GRU 3,0, TCN 4,6, Transformer 17,4.
Limity czasu ściennego: faza 2 ≤ 3 h; faza 3 ≤ 9 h (+ 2 h ziarna 3–4); faza 4 ≤ 10 h na finalistę
(przeglądy+kombinacje ≤ 7 h, długość ≤ 3 h), TCN ograniczony ≤ 2 h; faza 5 ≤ 6 h na finalistę;
faza 8 ≤ 10 h; trening końcowy ≤ 3 h. Gdy limit fazy zostanie osiągnięty, kolejne warianty (w ustalonej
kolejności priorytetu) nie są uruchamiane i są oznaczane `NOT_RUN_BUDGET`; kolejność nie jest
zmieniana po poznaniu wyników. Budżet nie jest zwiększany dla żadnej preferowanej architektury.

## 9. Warunki przerwania i poprawność

* Nieskończona strata/gradient/wynik → przebieg FAILED (zapis `failure.json`), konfiguracja
  technicznie niepoprawna; jedno ponowienie dozwolone wyłącznie przy awarii infrastruktury
  (CUDA/sterownik), z identyczną specyfikacją.
* Niezgodność danych (okno niekompletne, wiersz nie `input_ready`, plan porcji niepełny,
  niezgodność kluczy) → zatrzymanie fazy.
* Kontrola regresji: krzywa TCN M lr 1e-3 (F1) po epoce 9 na w2, ziarno 0, musi dać IC w granicy
  0,002 od przebiegu ablacji B_s0 (0,0732); w przeciwnym razie analiza przed kontynuacją.
* Testy przed treningami: `research/tests/xsec/test_thesis_experimental_study.py` (53) oraz istniejące
  testy przyczynowości TCN (89) — wszystkie zaliczone przed zamrożeniem (`preflight/`).
* Żadna istniejąca tablica, checkpoint, predykcja ani raport nie jest nadpisywany (zapisy
  wyłączne `open("x")`).
