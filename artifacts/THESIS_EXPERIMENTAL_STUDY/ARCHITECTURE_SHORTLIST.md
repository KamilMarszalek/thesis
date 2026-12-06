# ARCHITECTURE_SHORTLIST — raport pośredni etapu 3 (porównanie rodzin)

Stan: 2026-12-05, po przesiewie (22 konfiguracje × 3 ziarna) i dodatkowych ziarnach 3–4 dla
konfiguracji best-of-budget. Wszystkie liczby dotyczą wyłącznie foldów strojenia **T = w0–w2**
(2022H2, 2023H1, 2023H2). Foldy potwierdzające K = w3–w5 pozostają zaślepione
(`evaluate.guard`), a dane z 2026 r. nie były używane. Reguły wyboru są zamrożone w
`EXPERIMENT_PROTOCOL.md` / `select.py` (SHA w `PROTOCOL_FREEZE.json`) przed pierwszym treningiem.

Dane źródłowe: `analysis/phase3_screening.csv|json`, `analysis/phase3_shortlist.json`,
`analysis/phase3_linear_T_econ.json`, `queue/P3_screening.ledger.jsonl`, `queue/P3b_seeds.ledger.jsonl`.

## 1. Warunki porównania (wspólny budżet)

* Wejście: F1 (21 kanałów), L = 24 h, strata L3 (ważony RankNet), AdamW, ten sam batcher
  (hour-batching), te same ziarna (1729 + w + 1000k), ten sam cel treningowy (exec_train_raw,
  winsoryzacja per fold) i ta sama etykieta ewaluacyjna (execution_72h).
* Budżet przesiewu na rodzinę: 3 pojemności (S/M/L, ~1,5k / ~5k / ~18k parametrów) przy lr 1e-3
  oraz M przy lr 3e-4; dla sieci liniowej (LINEAR NN) M przy obu lr. Dla każdej konfiguracji
  krzywa uczenia 12 epok, ocena OOF po każdej epoce.
* E* = pierwsze maksimum 3-punktowej średniej ruchomej średniej (ziarna × foldy); T-IC = średnia
  po foldach średniego godzinowego Rank IC przy E*.
* Best-of-budget rodziny = konfiguracja o najwyższym T-IC (3 ziarna), następnie dotrenowana dla
  ziaren 3–4 przy stałym E* → T-IC z 5 ziaren.

Kontrola regresji: P3_TCN_M_lr1e-3, ziarno 0, fold w2, epoka 9 = 0,073242 wobec 0,073246 w
istniejącej ablacji (wariant B) — różnica 4·10⁻⁶ (próg 0,002). Trener badania odtwarza istniejący
model referencyjny.

## 2. Wyniki przesiewu (3 ziarna, T)

| Konfiguracja | Parametry | E* | T-IC | sd ziaren | IC przy epokach historycznych (11/8/9) | IC epoka 12 |
|---|---:|---:|---:|---:|---:|---:|
| GRU M lr1e-3 | 5 825 | 2 | **0,1159** | 0,0040 | 0,0674 | 0,0675 |
| TCN S lr1e-3 | 1 537 | 3 | 0,1145 | 0,0010 | 0,0927 | 0,0887 |
| GRU S lr1e-3 | 2 161 | 2 | 0,1130 | 0,0020 | 0,0817 | 0,0683 |
| TCN M lr1e-3 | 5 345 | 1 | 0,1124 | 0,0015 | 0,0864 | 0,0808 |
| TCN M lr3e-4 | 5 345 | 4 | 0,1118 | 0,0002 | 0,1025 | 0,1009 |
| MLP M lr3e-4 | 5 243 | 2 | 0,1110 | 0,0011 | 0,0946 | 0,0894 |
| GRU M lr3e-4 | 5 825 | 4 | 0,1106 | 0,0037 | 0,1019 | 0,0902 |
| TCN L lr1e-3 | 19 873 | 1 | 0,1098 | 0,0035 | 0,0710 | 0,0609 |
| TRANSFORMER L lr1e-3 | 18 401 | 1 | 0,1096 | 0,0026 | 0,0693 | 0,0622 |
| MLP M lr1e-3 | 5 243 | 1 | 0,1094 | 0,0016 | 0,0748 | 0,0668 |
| GRU L lr1e-3 | 17 761 | 1 | 0,1090 | 0,0010 | 0,0624 | 0,0656 |
| LSTM S lr1e-3 | 2 785 | 1 | 0,1082 | 0,0018 | 0,0727 | 0,0725 |
| TRANSFORMER M lr3e-4 | 5 121 | 4 | 0,1082 | 0,0028 | 0,1023 | 0,1008 |
| LINEAR M lr3e-4 | 505 | 4 | 0,1080 | 0,0001 | 0,1065 | 0,0998 |
| LSTM M lr1e-3 | 4 929 | 1 | 0,1077 | 0,0023 | 0,0615 | 0,0588 |
| LSTM M lr3e-4 | 4 929 | 2 | 0,1070 | 0,0018 | 0,0872 | 0,0733 |
| MLP S lr1e-3 | 2 117 | 1 | 0,1068 | 0,0031 | 0,0861 | 0,0828 |
| TRANSFORMER S lr1e-3 | 1 553 | 4 | 0,1061 | 0,0047 | 0,1014 | 0,0989 |
| TRANSFORMER M lr1e-3 | 5 121 | 2 | 0,1055 | 0,0009 | 0,0909 | 0,0872 |
| LINEAR M lr1e-3 | 505 | 3 | 0,1054 | 0,0007 | 0,0995 | 0,1017 |
| MLP L lr1e-3 | 18 789 | 1 | 0,1045 | 0,0031 | 0,0636 | 0,0558 |
| LSTM L lr1e-3 | 18 625 | 1 | 0,1032 | 0,0032 | 0,0661 | 0,0599 |

Wszystkie 66 przebiegów (22 × 3) zakończyły się technicznie poprawnie; każda konfiguracja ma
dodatni IC we wszystkich trzech foldach T. Zużycie budżetu: 4,28 h z 9 h (przesiew) i 0,09 h z
2 h (ziarna 3–4).

Obserwacje:

1. **Szybkie przeuczenie we wszystkich rodzinach.** E* = 1–4 epoki; przy lr 1e-3 i większej
   pojemności IC spada o 0,03–0,05 do epoki 12. Liczby epok z historycznej konfiguracji
   (11/8/9) leżą daleko za optimum — dotyczy to także istniejącego modelu TCN_L24 (krzywa
   referencyjnego TCN M na w2: 0,093 → 0,061).
2. **Różnice między rodzinami są małe.** Rozpiętość T-IC najlepszych konfiguracji rodzin wynosi
   ~0,008 (0,108–0,116), czyli ok. 2,5 δ; rozrzut między ziarnami 0,001–0,005.
3. **Większa pojemność nie pomaga** w żadnej rodzinie (L ≤ M we wszystkich rodzinach).

## 3. Best-of-budget (5 ziaren, T) i ekonomia na T

| Rodzina | Konfiguracja | E* | T-IC (5 ziaren) | IC w0 / w1 / w2 | sd ziaren | Sharpe SLEEVE | Sharpe PRODUCT | Sharpe STANDALONE |
|---|---|---:|---:|---|---:|---:|---:|---:|
| GRU | M lr1e-3 | 2 | **0,1164** | 0,137 / 0,117 / 0,096 | 0,0031 | 0,514 | 1,061 | 0,248 |
| TCN | S lr1e-3 | 3 | 0,1148 | 0,136 / 0,111 / 0,098 | 0,0022 | 0,471 | 1,022 | 0,196 |
| MLP | M lr3e-4 | 2 | 0,1101 | 0,138 / 0,098 / 0,094 | 0,0015 | 0,484 | 1,039 | 0,218 |
| TRANSFORMER | L lr1e-3 | 1 | 0,1100 | 0,138 / 0,105 / 0,087 | 0,0019 | 0,425 | 0,986 | 0,181 |
| LSTM | S lr1e-3 | 1 | 0,1091 | 0,140 / 0,096 / 0,091 | 0,0018 | 0,528 | 1,075 | 0,281 |
| LINEAR (NN) | M lr3e-4 | 4 | 0,1081 | 0,132 / 0,100 / 0,092 | 0,0003 | 0,336 | 0,908 | 0,027 |

Sharpe: średnia z 5 ziaren, dzienne zwroty netto symulatora TCN_L24_CAUSAL_EXECUTION_V1 (koszt
15 bps w jedną stronę), łącznie T. Ekonomia na T jest tylko rozstrzygaczem remisów.

### Benchmarki liniowe i momentum (T)

| Model | T-IC | IC w0 / w1 / w2 | Sharpe SLEEVE | Sharpe PRODUCT | Sharpe STANDALONE |
|---|---:|---|---:|---:|---:|
| RIDGE_DH α=1 (ostatnia godzina, F1) | **0,1208** | 0,146 / 0,112 / 0,105 | 0,155 | 0,769 | −0,098 |
| RIDGE_DH_F3 α=1 | 0,1208 | 0,146 / 0,112 / 0,105 | — | — | — |
| RIDGE_L6 α=10 | 0,1198 | 0,145 / 0,111 / 0,104 | — | — | — |
| RIDGE_L12 α=10 | 0,1190 | 0,144 / 0,111 / 0,102 | — | — | — |
| RIDGE_SEQ α=10 (24 h × F1, spłaszczone) | 0,1172 | 0,142 / 0,109 / 0,101 | 0,141 | 0,752 | −0,108 |
| RIDGE_SEQ_F2 α=10 | 0,1172 | 0,142 / 0,109 / 0,101 | — | — | — |
| Momentum return_24h_rank | −0,0094 | 0,003 / −0,002 / −0,029 | 0,678 | 0,972 | 0,833 |
| Momentum return_168h_rank | −0,0310 | 0,001 / −0,047 / −0,046 | — | — | — |

α wybierane na T z siatki {1e-4 … 10}; RIDGE_DH_F3 = RIDGE_DH z dokładnością do 1e-4, co
potwierdza, że kanały reżimowe są dla modelu liniowego bezużyteczne.

**Rozbieżność predykcji i ekonomii.** Ridge ma najwyższy IC, ale wyraźnie najgorszą ekonomię
(SLEEVE 0,155 wobec 0,42–0,53 sieci, STANDALONE ujemne). Odwrotnie momentum 24 h: IC ≤ 0, a
STANDALONE Sharpe 0,83. Godzinowy Rank IC względem 72-godzinnej etykiety wykonawczej nie
przekłada się monotonicznie na wynik symulatora (persystencja 72 h, sizing, kwalifikacja,
budżet obrotu, koszty). Dlatego protokół stosuje w decyzji końcowej strażnik Sharpe obok testu
IC, a nie samo IC.

## 4. Zastosowanie zamrożonej reguły shortlisty

Bramki: poprawność techniczna i dodatni IC we wszystkich foldach T — spełnione przez wszystkie
rodziny głębokie (brak wykluczeń). Sloty (maks. 2) wg T-IC z 5 ziaren; remis w obrębie
δ = 0,003 rozstrzyga Sharpe SLEEVE na T, potem mniejsza liczba parametrów.

* **Slot 1:** najlepsze T-IC 0,1164 (GRU); w obrębie δ: GRU i TCN (0,1148, różnica 0,0016).
  Rozstrzygnięcie Sharpe SLEEVE na T: GRU 0,514 > TCN 0,471 → **GRU**.
* **Slot 2:** najlepsze pozostałe T-IC 0,1148 (TCN); w obrębie δ brak innych rodzin
  (MLP 0,1101, różnica 0,0047) → **TCN**.

**Finaliści: GRU (M, lr 1e-3) i TCN (S, lr 1e-3).** TCN przechodzi do finału na podstawie
reguły, a nie z założenia; z tego powodu osobne „ograniczone badanie TCN” (P4T) nie jest
potrzebne — pełny przegląd szerokości/głębokości TCN odbywa się w ramach etapu 4.

Wykluczone z dalszego strojenia (pozostają w porównaniu na K w konfiguracji best-of-budget):
MLP, TRANSFORMER, LSTM, LINEAR NN.

## 5. Sygnał ostrzegawczy dla pytania Q1

Najlepszy model liniowy (Ridge RIDGE_DH, α = 1, cechy z ostatniej godziny) osiąga na T
**T-IC 0,1208**, czyli więcej niż najlepsza sieć (GRU 0,1164; różnica 0,0044 > δ). Flaga
`linear_competitive = true`. Zgodnie z protokołem nie zmienia to procedury (wybór finalistów
odbywa się wśród rodzin głębokich, a Ridge i momentum są benchmarkami w końcowej decyzji na K),
ale oznacza, że na K sieć będzie musiała wykazać przewagę statystyczną nad Ridge (test
nadrzędności, Holm), a w przeciwnym razie drabina prostoty wskaże model prostszy.

Wyjaśnienie zgodne z danymi: 8 kanałów reżimowych (perp) jest stałych w przekroju w danej
godzinie (odchylenie wewnątrzgodzinowe = 0), więc model liniowy rankingowy ich nie wykorzystuje,
a sieci mogą je wykorzystać tylko przez interakcje; cechy spot są już rangami przekrojowymi.
Przewaga nieliniowości jest więc z założenia ograniczona.

## 6. Dalsze kroki (zgodnie z protokołem)

1. Etap 4a: przeglądy po jednym wymiarze wokół konfiguracji finalistów (GRU: 9 wariantów,
   TCN: 10 wariantów; budżet 14 h) — kolejka `P4a_sweeps` (uruchomiona).
2. Etap 4b: kombinacje wymiarów poprawiających T-IC o ≥ δ/2; wybór A* regułą SEL_SIMPLE.
3. Długość sekwencji L ∈ {6, 12, 24, 48} na wspólnym nośniku L48.
4. Etap 5: straty L0–L3 i reprezentacje F0–F5 dla finalistów, interakcja.
5. Zamrożenie kandydatów (`CANDIDATES_FROZEN.json`) i potwierdzenie na K (5 ziaren).
