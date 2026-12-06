# FINAL_MODEL_SELECTION — THESIS-EXPERIMENTAL-STUDY

**Rekomendacja zamrożonej reguły: pozostawić dotychczasowy TCN (TCN_REF_F0) jako model końcowy systemu.**
Model końcowy nie został zmieniony; zastąpienie wymaga decyzji autora. Źródło decyzji:
`analysis/phase8_confirmation.json` (zapisany przed jakimkolwiek dostępem do 2026), reguła
`select.final_decision` (kod zamrożony 2026-12-05, `PROTOCOL_FREEZE.json`).

## 1. Reguła (zamrożona przed eksperymentami)

Metryka nadrzędna: godzinowy Rank IC na `execution_72h` (przekroje ≥ 20 aktywów), oceniany na foldach
potwierdzających K = w3–w5 (zaślepionych do `CANDIDATES_FROZEN.json`). Kandydat mniej lub równie złożony
od referencji musi wykazać non-inferiority (dolna granica 95 % ΔIC > −0,005; bootstrap blokowy 336 h,
2000 losowań, Holm) **oraz** spełnić bramkę Sharpe: Sharpe SLEEVE na K ≥ Sharpe referencji − 0,10.
Kandydat bardziej złożony musi wykazać wyższość (p Holma < 0,05, ΔIC > 0 w ≥ 2/3 foldach K) i tę samą
bramkę Sharpe. Spośród kwalifikujących się wygrywa najprostszy; brak kwalifikujących się → pozostawienie
TCN_REF. Złożoność = (klasa rodziny, liczba parametrów).

## 2. Kandydaci (wybrani wyłącznie na foldach T = w0–w2)

| Kandydat | Konfiguracja | Parametry | T-IC (3 ziarna) |
|---|---|---:|---:|
| CAND_GRU | GRU, hidden 16, 1 warstwa, głowa 16, dropout 0,1; F5 (spot + 2 cechy ETH, 15 kanałów); L = 6; strata L1 (RankNet standardowa); lr 1e-3; E* = 12 | 1 873 | 0,1306 |
| CAND_TCN | TCN, hidden 8, dylatacje [1, 2], k = 3, głowa 16, dropout 0,1; F1 (21 kanałów); L = 6; L1; lr 1e-3; E* = 12 | 1 137 | 0,1293 |
| RIDGE_BEST | Ridge na ostatnim kroku + różnicach (RIDGE_DH), α = 1; F1 | 22 | 0,1208 |
| TCN_REF_F0 (referencja) | TCN hidden 16, dylatacje [1, 2, 4], k = 3; F0 (22 kanały ze stałym); L = 24; L3 (weighted RankNet); epoki historyczne | 5 361 | — |

## 3. Wynik na K (w3–w5, 5 ziaren, `MODEL_COMPARISON_RESULTS.csv`)

| Model | K-IC | ΔIC vs TCN_REF [95 % CI] | foldy ΔIC > 0 | SLEEVE | bramka (≥ 2,199) | kwalifikuje |
|---|---:|---|---:|---:|---|---|
| TCN_REF_F0 | 0,0741 | — | — | 2,299 | — | — |
| CAND_GRU | 0,1067 | +0,0326 [0,0181; 0,0472] | 3/3 | 1,584 | nie | nie |
| CAND_TCN | 0,1082 | +0,0341 [0,0187; 0,0511] | 3/3 | 1,610 | nie | nie |
| RIDGE_BEST | 0,1004 | +0,0263 [0,0079; 0,0465] | 3/3 | 1,007 | nie | nie |

Wszyscy kandydaci mają istotnie wyższy IC niż TCN_REF (z dużym zapasem ponad margines non-inferiority),
ale żaden nie przechodzi bramki ekonomicznej. Reguła rekomenduje zatem TCN_REF_F0.

## 4. Druga rodzina testów potwierdzających (Holm osobno)

| Porównanie | ΔIC [95 % CI] | p Holma | Wniosek |
|---|---|---:|---|
| CAND_GRU vs RIDGE_BEST | +0,0063 [−0,0032; 0,0142] | 0,11 | brak dowodu wyższości modelu głębokiego nad Ridge (nie dowód równoważności) |
| CAND_GRU vs MOMENTUM 24 h | +0,134 [0,112; 0,153] | < 0,001 | wyższość |

## 5. Rozdzielenie rekomendacji (wymóg specyfikacji)

* **Najlepszy model głęboki pod względem predykcyjnym:** CAND_TCN / CAND_GRU (K-IC 0,108 / 0,107, różnica
  między nimi poniżej δ = 0,003). Przewaga nad Ridge nie jest statystycznie potwierdzona.
* **Najlepsze rozwiązanie ekonomiczne na K (opisowo):** CTRL_TRANSFORMER (Transformer M, F1, L24, L3, epoki
  historyczne; PRODUCT 2,174 vs TCN_REF 2,098). Różnica Sharpe PRODUCT +0,083 [−0,099; 0,297], SLEEVE
  +0,030 [−0,268; 0,316] — bez rozróżnialnej przewagi; TCN_REF pozostaje w grupie najlepszych
  ekonomicznie (`analysis/phase8_best_economic.json`).
* **Rekomendowany model systemu:** TCN_REF_F0 (bez zmian).

## 6. Uzasadnienie i zastrzeżenia

1. Między modelami na K IC i Sharpe są ujemnie powiązane (korelacja Spearmana −0,45 na 22 grupach).
   Modele z wysokim IC (wybór epok na IC: E* 1–4 lub strata L1) mają bardzo trwałe rangi (autokorelacja
   24 h 0,82–0,94); nieliniowe modele z epokami historycznymi (7–15) — rangi mniej trwałe (0,32–0,59) i wyższy
   Sharpe (korelacja trwałości z Sharpe −0,59; `analysis/phase8_score_persistence.csv`). Wyjątek: liniowy
   model z epokami historycznymi ma rangi trwałe (0,82) i Sharpe pośredni (1,90). Mechanizm
   (wiążący budżet obrotu w ~98 % godzin, persistence 72 h) jest hipotezą, nie wynikiem eksperymentu
   przyczynowego.
2. Metryka nadrzędna (IC) i bramka Sharpe zostały ustalone przed eksperymentami; wynik nie jest
   interpretowany jako dowód, że TCN_REF jest „najlepszą architekturą” — w przestrzeni badanej
   architektura nie jest czynnikiem decydującym o wyniku ekonomicznym (TCN, Transformer, GRU, MLP, LSTM
   z epokami historycznymi osiągają SLEEVE 2,10–2,32 na K).
3. Na foldach T różnica ekonomiczna CAND_GRU vs TCN_REF jest bliska zeru (SLEEVE −0,06 [−0,66; 0,53]);
   przewaga ekonomiczna TCN_REF wynika z foldów K (SLEEVE −0,81 [−1,73; 0,03] dla CAND_GRU).

## 7. Retrospektywa 2026 (po zamrożeniu, bez wpływu na wybór)

Trening w6 z E* i 5 ziarnami (`FINAL_FREEZE.json`), forma ENS5. W 2026 kandydaci mają wyższy IC
(CAND_GRU ENS5 0,135 vs TCN_REF ENS5 0,105; ΔIC +0,030 [0,015; 0,041]) i wyższy, ale nierozróżnialny
Sharpe SLEEVE (2,226 vs 1,891; +0,34 [−0,35; 0,96]). Zgodnie z protokołem wynik ten **nie zmienia**
rekomendacji; wskazuje natomiast, że niekorzystna dla kandydatów różnica ekonomiczna na K nie jest
stabilna w czasie. Rok 2026 był wcześniej analizowany — to retrospektywa, nie test niezależny.

## 8. Decyzja do podjęcia przez autora

Reguła formalnie rekomenduje pozostawienie TCN_REF_F0. Zastąpienie modelu (np. CAND_GRU lub CAND_TCN —
lepszy i stabilniejszy ranking, ~3–5× mniej parametrów, krótsza sekwencja L6) nie ma podstaw w zamrożonym
kryterium ekonomicznym na K, a dane 2026 nie mogą tej decyzji zmienić bez naruszenia protokołu. Model
końcowy systemu pozostaje bez zmian do decyzji autora.
