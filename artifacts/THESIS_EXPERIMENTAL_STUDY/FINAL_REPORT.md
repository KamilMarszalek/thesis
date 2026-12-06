# Raport końcowy — THESIS-EXPERIMENTAL-STUDY

Kompleksowe badania eksperymentalne modelu predykcyjnego systemu automatycznego handlu kontraktami
bezterminowymi na kryptowaluty (ranking przekrojowy, horyzont 72 h). Data: 2026-12-06.
Katalog: `artifacts/THESIS_EXPERIMENTAL_STUDY/`; kod: `research/thesis_experimental_study/`.
Każda liczba w raporcie ma źródło w pliku wskazanym w nawiasie kwadratowym lub w tabeli wynikowej.
Konwencja: **[F]** fakt implementacyjny, **[W]** wynik eksperymentu, **[I]** interpretacja.

---

## 1. Streszczenie wyników

* **Rekomendacja zamrożonej reguły: pozostawić dotychczasowy TCN** (hidden 16, dylatacje 1-2-4, 22 kanały,
  L = 24, weighted RankNet, epoki historyczne; 5 361 parametrów). Żaden kandydat nie przeszedł bramki
  ekonomicznej na foldach potwierdzających. Model końcowy nie został zmieniony [`FINAL_MODEL_SELECTION.md`].
* **Predykcyjnie istnieją wyraźnie lepsze konfiguracje.** Kandydaci GRU (1 873 parametry) i TCN (1 137)
  z krótką sekwencją L = 6 i standardową stratą RankNet mają na K Rank IC 0,107–0,108 wobec 0,074
  referencji (ΔIC +0,033 [0,018; 0,047], dodatnia w 3/3 foldach) [W, `MODEL_COMPARISON_RESULTS.csv`].
* **Ekonomicznie referencja jest lepsza na K** (Sharpe SLEEVE 2,30 vs 1,58–1,61), ale nie na foldach T
  (różnica ≈ 0) ani w retrospektywie 2026 (kandydaci 2,20–2,23 vs 1,89; różnica nierozróżnialna) [W].
* **IC i wynik ekonomiczny są między modelami ujemnie powiązane** (Spearman −0,45 na 22 grupach); silnie
  wiąże się z tym trwałość rang predykcji (−0,59) [W, `analysis/phase8_score_persistence.csv`]. Wysoki
  Rank IC nie przekłada się automatycznie na rentowność warstwy wykonawczej [I].
* **Głębokie uczenie vs prostsze metody:** wyższość nad momentum potwierdzona (p < 0,001); wyższość
  predykcyjna nad Ridge niepotwierdzona (ΔIC +0,006, p = 0,11); ekonomicznie TCN_REF przewyższa Ridge
  (SLEEVE na K −1,39 [−2,68; −0,17] dla Ridge) [W].
* **Ograniczenia:** retrospektywny charakter, 2026 analizowany wcześniej, ograniczona przestrzeń
  architektur (6 rodzin, budżet ≈ 11,3 h GPU), jedna metryka nadrzędna (IC), która okazała się słabo
  zgodna z celem ekonomicznym (sekcja 16).

## 2. Pytania i hipotezy badawcze

Protokół zamrożony 2026-12-05 przed treningami [`EXPERIMENT_PROTOCOL.md`, `PROTOCOL_FREEZE.json`].

| Pytanie | Hipoteza robocza | Mechanizm oczekiwany |
|---|---|---|
| Q1 | Model głęboki ma wyższy IC niż porównywalny benchmark liniowy i momentum | nieliniowe interakcje cech i historii |
| Q2 | Rodziny różnią się IC przy porównywalnym budżecie | różne indukcyjne obciążenia (splot, rekurencja, uwaga) |
| Q3 | Konfiguracja referencyjnego TCN nie jest zdominowana | dobór szerokości/głębokości do L = 24 |
| Q4 | Istnieje istotnie prostsza konfiguracja w granicy δ od najlepszej | nadmiarowa pojemność |
| Q5 | IC zależy od długości historii L ∈ {6, 12, 24, 48} | informacja w dłuższym kontekście |
| Q6 | Metryki rynku kontraktów (F1) poprawiają IC względem samych cech spot (F3) | dodatkowa informacja o pozycjonowaniu rynku |
| Q7 | Maski dostępności (F2) poprawiają IC | jawna informacja o brakach |
| Q8 | L3 > L2 > L1 > L0 | ranking > regresja; ważenie różnic i ogonów |
| Q9 | Persistence, B3 i TREND poprawiają Sharpe netto | wygładzenie sygnału, dywersyfikacja |
| Q10 | Wnioski stabilne między foldami, ziarnami i kosztami | — |

## 3. Metodyka eksperymentalna

**Dane [F].** Godzinowe przekroje kontraktów bezterminowych z historycznym uniwersum (bez zmian
względem systemu); 4 708 704 wierszy CV, 4 424 981 z kompletnym oknem L24. Wejścia: zamrożone tablice
(A: 13 cech spot + 8 metryk rynkowych + stały kanał `metrics_available`; B: bez stałego kanału;
C: B + 8 masek dostępności z opóźnieniem 48 h). Reprezentacje: F0 (22), F1 (21), F2 (29), F3 spot (13),
F4 spot + BTC (19), F5 spot + ETH (15). Żadna cecha nie była przeliczana.

**Etykiety [F].** Trening: `exec_train_raw` (72 h, jądro dostarczenia, minus mediana przekroju),
winsoryzowana P1/P99 na zbiorze treningowym danego foldu. Ewaluacja: `execution_72h`.

**Podziały [F].** Sześć foldów półrocznych (w0–w5, OOF 2022H2–2025H1) + w6 (trening do 2025-12-28,
retrospektywa sty–paź 2026). Przerwa 73 h (zmierzona 74 h) [`audit/audit_checks.json`]. Organizacja
zagnieżdżona: wszystkie decyzje na T = w0–w2; K = w3–w5 zaślepione kodem do zamrożenia kandydatów;
2026 dopiero po `FINAL_FREEZE.json`.

**Uczenie [F].** Wspólny plan porcji (całe przekroje godzinowe, 16 384 wierszy), AdamW (wd 1e-4), obcinanie
gradientu 1,0, float32, ziarna 1729 + w + 1000·k. Liczba epok: krzywe uczenia do 12 epok na T,
E* = pierwszy maksymalizator 3-punktowej średniej ruchomej krzywej IC uśrednionej po ziarnach i foldach;
na K i w6 trening przez dokładnie E* epok. Wewnętrzny early stopping odrzucono przed protokołem (wybierał
epokę 1 we wszystkich rodzinach) [`benchmark/`].

**Metryki [F].** Godzinowy Spearman (średnie rangi) na przekrojach z ≥ 20 etykietami (przekroje poniżej
progu pomijane i liczone). Agregacja: IC godzinowe → średnia w foldzie → średnia foldów (T-IC) lub średnia
godzinowa łączna (K). Dodatkowo mediana, odchylenie, ICIR, udział dodatnich, kwantyle, IC ogonów, spread
Q5−Q1 [`PREDICTIVE_RESULTS.csv`]. Ekonomia: zamrożony symulator TCN_L24_CAUSAL_EXECUTION_V1 (kwintyle,
persistence 72 h, sizing, blend 50/50 z B3, budżet obrotu, 15 pb, przyczynowy funding); warstwy
STANDALONE, SLEEVE, PRODUCT = 0,669608·SLEEVE + 0,330392·TREND; stały kapitał odniesienia (dzienne stopy
sumowane), CAGR tylko dla krzywej kapitalizowanej.

**Niepewność [F].** IC: sparowany bootstrap blokowy 336 h (2000 losowań); Sharpe: sparowany 20-dniowy
bootstrap blokowy w obrębie foldów. Testy potwierdzające: Holm w dwóch rodzinach; reszta eksploracyjna.

**Porównywalność [F].** Te same próbki (wspólne okna), etykiety, foldy, plan porcji i budżet strojenia dla
każdej rodziny; trzy pojemności (S ≈ 1,5–2,8 tys., M ≈ 5 tys. = TCN, L ≈ 18–20 tys. parametrów) i dwa lr
dla M; badanie długości na wspólnym nośniku L48.

## 4. Badania ablacyjne danych wejściowych

TCN referencyjny, przepis historyczny (epoki historyczne), 5 ziaren, wszystkie foldy
[`FEATURE_ABLATION_RESULTS.csv`, `analysis/phase2_T.csv`, `analysis/phase2_K.csv`; rys. f03, f04]:

| Reprezentacja | Kanały | IC T | SLEEVE T | PRODUCT T | IC K | SLEEVE K | PRODUCT K |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 bazowa (ze stałym kanałem) | 22 | 0,078 | 0,78 | 1,08 | 0,074 | 2,31 | 2,06 |
| F1 bez stałego kanału | 21 | 0,089 | 0,82 | 1,13 | 0,075 | 2,20 | 2,03 |
| F2 + maski dostępności | 29 | 0,065 | 1,12 | 0,95 | 0,064 | 2,11 | 1,85 |
| F3 tylko spot | 13 | **0,102** | 0,46 | 0,93 | **0,090** | 2,24 | **2,18** |
| F4 spot + BTC | 19 | 0,096 | 0,44 | 0,96 | 0,083 | 2,26 | 2,09 |
| F5 spot + ETH | 15 | 0,088 | 0,78 | 1,11 | 0,079 | 2,33 | 2,05 |

Powtórzenie u finalistów (A*, L6, strata L3, T, 3 ziarna) [`LOSS_ABLATION_RESULTS.csv`]: GRU F1 0,1113,
F0 0,1102, F2 0,1139, F3 0,1164, F4 0,1121, F5 0,1166; TCN F1 0,1152, F0 0,1152, F2 0,1162, F3 0,1150,
F4 0,1157, F5 0,1117.

[I] Usunięcie stałego kanału nie pogarsza wyników (IC T +0,011, K +0,001). Maski dostępności obniżają IC
TCN z przepisem historycznym; u finalistów efekt jest w granicy δ. Metryki rynku kontraktów nie
podnoszą IC — model na samych cechach spot ma najwyższy IC w obu częściach. Ekonomicznie różnice
między reprezentacjami są niespójne między T i K.

## 5. Porównanie architektur predykcyjnych

Przesiew (T, 3 ziarna, 22 konfiguracje, 4,28 h GPU) [`analysis/phase3_screening.csv`, rys. f01, f02].
Najlepsze konfiguracje każdej rodziny, 5 ziaren na T [`ARCHITECTURE_SHORTLIST.md`] i K [`MODEL_COMPARISON_RESULTS.csv`]:

| Rodzina | Konfiguracja | Parametry | E* | T-IC | K-IC | SLEEVE T | SLEEVE K | PRODUCT K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GRU | M, lr 1e-3 | 5 825 | 2 | 0,1164 | 0,1005 | 0,514 | 1,869 | 1,902 |
| TCN | S, lr 1e-3 | 1 537 | 3 | 0,1148 | 0,0976 | 0,471 | 1,834 | 1,845 |
| MLP | M, lr 3e-4 | 5 243 | 2 | 0,1101 | 0,0982 | 0,484 | 1,818 | 1,916 |
| Transformer | L, lr 1e-3 | 18 401 | 1 | 0,1100 | 0,0994 | 0,425 | 1,676 | 1,799 |
| LSTM | S, lr 1e-3 | 2 785 | 1 | 0,1091 | 0,0935 | 0,528 | 1,550 | 1,717 |
| LINEAR (sieć) | lr 3e-4 | 505 | 4 | 0,1081 | 0,0940 | 0,336 | 1,618 | 1,700 |
| Ridge RIDGE_DH | α 1 | 22 | — | 0,1208 | 0,1004 | 0,155 | 1,007 | 1,392 |
| Momentum 24 h | — | 0 | — | −0,0094 | −0,0276 | 0,678 | 0,995 | 1,244 |
| TCN referencyjny | M, epoki hist. | 5 361 | hist. | — | 0,0741 | 0,589* | 2,299 | 2,098 |

\* SLEEVE T referencji z `ECONOMIC_RESULTS.csv` (BASE, T). Kontrola: każda rodzina w tych samych warunkach
(„CTRL”: konfiguracja M, lr 1e-3, epoki historyczne) na K: Transformer 0,078 / SLEEVE 2,323, TCN 0,075 / 2,221,
MLP 0,068 / 2,099, GRU 0,065 / 2,144, LSTM 0,053 / 2,097, LINEAR 0,092 / 1,898.

[I] Rozpiętość T-IC najlepszych konfiguracji rodzin wynosi 0,008; Ridge jest w obrębie zakresu (najwyższy
T-IC). Największa pojemność (L) nie poprawia IC w żadnej rodzinie. Epoki historyczne obniżają IC (np. TCN M
0,086 vs 0,112 przy E*), ale podnoszą Sharpe.

## 6. Wybór architektur do dalszych badań

Reguła zamrożona: metryka nadrzędna 5-ziarnowy T-IC; remisy w granicy δ = 0,003 rozstrzyga Sharpe SLEEVE
na T, potem liczba parametrów; bramki: poprawność techniczna i IC > 0 we wszystkich foldach T; maks. 2
finalistów. Wybrano **GRU (0,1164)** i **TCN (0,1148)**; MLP (0,1101), Transformer (0,1100), LSTM (0,1091)
i LINEAR (0,1081) były poza δ od najlepszego. Ostrzeżenie `linear_competitive`: Ridge (0,1208) przewyższał
wszystkie sieci na T — dlatego Ridge pozostał pełnoprawnym kandydatem w fazie 8. [I] Gdyby kryterium
było Sharpe na T, finalistami byłyby LSTM i GRU; reguły nie zmieniono po fakcie.

## 7. Pogłębiona analiza wybranych architektur

Przeglądy jednowymiarowe (T, 3 ziarna, 2,08 h) [`ARCHITECTURE_TUNING_RESULTS.csv`, `TCN_ARCHITECTURE_RESULTS.csv`, rys. f05]:

* **GRU** (REF M: hidden 32, 1 warstwa, 0,1159): żaden wymiar nie poprawił IC; hidden 64/128 −0,007/−0,010,
  2–3 warstwy −0,006, dropout 0 −0,004. Zbiór bliski (δ): REF, head0, dropout 0,2, hidden 16, head 32 →
  A* = hidden 16 (2 161 parametrów, 0,1130).
* **TCN** (REF S: hidden 8, bloki 1-2-4, 0,1145): kernel 2 +0,0018 (w granicy δ); szerokość 16/32/64
  −0,002/−0,005/−0,005; 4 bloki −0,006; kernel 5 −0,006; dropout 0 −0,005. A* = 2 bloki (dylatacje [1, 2],
  1 137 parametrów, 0,1136).
* **Ograniczone badanie dotychczasowego TCN (Q3):** konfiguracja referencyjna (hidden 16, trzy bloki)
  przy E* ma T-IC 0,1124, a przy epokach historycznych 0,0864; mniejsze sieci (hidden 8) i mniej bloków są
  co najmniej równie dobre predykcyjnie. Pod względem IC konfiguracja nie jest uzasadniona; ekonomicznie
  referencja jest najlepsza lub bliska najlepszej na K.
* **Długość sekwencji (Q5)** (wspólny nośnik L48, 0,66 h) [rys. f06]:

| Finalista | L6 | L12 | L24 | L48 | L* |
|---|---:|---:|---:|---:|---|
| GRU hidden 16 | 0,1088 | 0,1064 | 0,1059 | 0,1099 | 6 (zbiór bliski: 6, 48) |
| TCN 2 bloki | 0,1134 | 0,1104 | 0,1087 | 0,1058 | 6 (zbiór bliski: 6, 12) |

Dłuższa historia nie poprawia IC; dla TCN pogarsza go monotonicznie.

## 8. Porównanie funkcji straty i reprezentacji wejściowej finalistów

Przy (A*, L6), T, 3 ziarna, krzywe 12 epok (0,95 h) [`LOSS_ABLATION_RESULTS.csv`, rys. f07]:

| Wariant | GRU | TCN |
|---|---:|---:|
| L3 weighted RankNet (strata systemu, F1) | 0,1113 | 0,1152 |
| L0 MSE | 0,1099 | 0,0916 |
| **L1 RankNet standardowa** | **0,1300** | **0,1293** |
| L2 RankNet ważona \|Δy\| | 0,1154 | 0,1159 |
| Interakcja (jedna na finalistę) | F5 × L1: 0,1306 (wybrana) | F2 × L1: 0,1289 |

[W] L1 daje największy efekt w badaniu (+0,019 GRU, +0,014 TCN względem L3), przy plateau krzywej od
epoki 3 (brak przeuczenia). Ważenie różnic (L2) i ogonów (L3) obniża IC i przyspiesza przeuczenie; MSE jest
najgorsza dla TCN. [I] Zależność architektura–reprezentacja jest słaba: różnice F0–F5 u finalistów mieszczą
się w ±0,005, wyjątek F5 dla TCN (−0,0035).

## 9. Ocena jakości predykcyjnej

Foldy K, 5 ziaren [`PREDICTIVE_RESULTS.csv`, `analysis/phase8_confirmation.json`, rys. f08, f09, f13]:

| Model | K-IC | mediana | ICIR godz. | udział > 0 | IC w3 / w4 / w5 |
|---|---:|---:|---:|---:|---|
| TCN_REF_F0 | 0,0741 | — | — | — | 0,054 / 0,078 / 0,091 |
| CAND_GRU | 0,1067 | 0,1075 | 0,613 | 0,735 | 0,101 / 0,112 / 0,108 |
| CAND_TCN | 0,1082 | — | — | — | 0,100 / 0,112 / 0,113 |
| RIDGE_BEST | 0,1004 | — | — | — | 0,090 / 0,101 / 0,110 |
| EXEC_RANK (wcześniejsze badania) | 0,1057 | — | — | — | 0,100 / 0,109 / 0,108 |

(Pełne statystyki, kwantyle, IC ogonów i spread Q5−Q1 per grupa, ziarno i fold: `PREDICTIVE_RESULTS.csv`.)

Porównania potwierdzające (Holm): kandydaci vs TCN_REF — ΔIC > 0 we wszystkich foldach, CI całkowicie
dodatnie; CAND_GRU vs Ridge — +0,0063 [−0,0032; 0,0142], p = 0,11 (brak dowodu wyższości, nie dowód
równoważności); CAND_GRU vs momentum — +0,134, p < 0,001. Rozrzut między ziarnami kandydatów jest mały
(SD Sharpe SLEEVE 0,015 dla CAND_GRU na w0–w5; `ECONOMIC_RESULTS.csv`). [I] Przewaga IC kandydatów jest
konsekwentna, nie wynika z pojedynczego okresu.

## 10. Ocena ekonomiczna

**Porównanie na K** (BASE, 15 pb) [`MODEL_COMPARISON_RESULTS.csv`, rys. f10]: TCN_REF SLEEVE 2,299 /
PRODUCT 2,098; CAND_GRU 1,584 / 1,786; CAND_TCN 1,610 / 1,834; Ridge 1,007 / 1,392; momentum 0,995 / 1,244.

**Komponenty strategii (Q9)** — wszystkie foldy CV w0–w5, Sharpe średniej dziennej z ziaren
[`ECONOMIC_RESULTS.csv`, rys. f19, f15, f16]:

| Komponent | TCN_REF_F0 | CAND_GRU* | RIDGE_BEST |
|---|---:|---:|---:|
| sygnał bez persistence (STANDALONE, okno 1 h) | 1,080 | 0,653 | 0,182 |
| + persistence 72 h (STANDALONE) | 1,096 | 0,704 | 0,300 |
| + B3 (SLEEVE) | 1,486 | 1,050 | 0,585 |
| + TREND (PRODUCT) | 1,661 | 1,469 | 1,104 |
| B3 samodzielnie | 0,778 | 0,778 | 0,778 |
| TREND samodzielnie | 0,836 | | |

\* CAND_GRU dołączony informacyjnie (rekomendacją jest sama referencja).

Kontrola skali: średnia ekspozycja brutto STANDALONE 0,75 (TCN) vs 0,89 (CAND_GRU, Ridge), SLEEVE 0,49 vs
0,54–0,55; obrót identyczny (≈ 23,6 kapitału rocznie — budżet wiąże w ~98 % godzin). Zwrot przy wyrównanej
zmienności 10 %: SLEEVE TCN 14,3 %, CAND_GRU 10,3 %, Ridge 5,9 %. [I] Przewaga TCN nie wynika z większej
dźwigni (ma najmniejszą ekspozycję brutto). Persistence prawie nie zmienia Sharpe; dywersyfikację dają B3
i TREND.

**Wrażliwość (ustalona z góry)** [rys. f17, f18]:

| Scenariusz | SLEEVE TCN | PRODUCT TCN | SLEEVE CAND_GRU | SLEEVE Ridge |
|---|---:|---:|---:|---:|
| koszt 0 / 7,5 / 15 / 22,5 / 30 / 45 pb | 1,90 / 1,69 / 1,49 / 1,28 / 1,07 / 0,66 | 1,95 / 1,80 / 1,66 / 1,52 / 1,38 / 1,09 | 1,39 / … / 1,05 / … / … / 0,38 | 0,91 / … / 0,59 / … / … / −0,06 |
| opóźnienie +1 / +2 / +6 h | 1,482 / 1,479 / 1,465 | 1,658 / 1,655 / 1,645 | 1,049 / 1,047 / 1,042 | 0,585 / 0,586 / 0,587 |
| budżet obrotu ×0,5 / ×1 / ×2 | 1,621 / 1,486 / 0,961 | 1,643 / 1,661 / 1,337 | 1,243 / 1,050 / 0,559 | 0,810 / 0,585 / 0,056 |

[I] Wynik jest odporny na opóźnienie (horyzont 72 h), wrażliwy na koszt i na budżet obrotu; mniejszy budżet
poprawia Sharpe SLEEVE wszystkich modeli. To wynik wrażliwości, nie podstawa zmiany zamrożonej strategii.

**Niepewność różnic Sharpe vs TCN_REF** [`analysis/phase7_sharpe_difference_ci.csv`]: CAND_GRU SLEEVE T −0,06
[−0,66; 0,53], K −0,81 [−1,73; 0,03]; Ridge SLEEVE K −1,39 [−2,68; −0,17].

Ograniczenia danych: niekompletna historia finansowania (kolumna `funding_unknown_gross` w rejestrach)
i świece bez transakcji są obsługiwane regułami V1 bez zmian.

## 11. Efektywność obliczeniowa

[`COMPUTATIONAL_EFFICIENCY.csv`, rys. f14; GPU RTX 5050 8 GB]

| Grupa (K) | Parametry | s / epoka | wiersze inferencji / s | szczyt pamięci GPU [GB] |
|---|---:|---:|---:|---:|
| LINEAR | 505 | 1,5 | 33,4 mln | 1,48 |
| MLP M | 5 243 | 1,6 | 25,8 mln | 1,48 |
| LSTM S | 2 785 | 2,9 | 6,3 mln | 1,83 |
| GRU M | 5 825 | 3,6 | 3,8 mln | 2,50 |
| TCN S | 1 537 | 3,4 | 4,5 mln | 1,69 |
| Transformer L | 18 401 | 33,5 | 0,31 mln | 3,41 |
| TCN referencyjny (CTRL_TCN, L24) | 5 345 | 5,4 | 2,1 mln | 1,91 |
| CAND_GRU (L6) | 1 873 | 1,5 | 16,2 mln | 0,85 |
| CAND_TCN (L6) | 1 137 | 1,9 | 15,6 mln | 0,96 |

Łączne zużycie GPU badania ≈ 11,3 h (P3 4,28; P4a 2,08; K 1,98; P2 1,14; P5 0,95; P4L 0,66; Ridge 0,06;
final 0,10) [`queue/*.ledger.jsonl`]. Żaden etap nie osiągnął limitu budżetu. [I] Kandydaci są 3–5×
mniejsi i ~3× szybsi w treningu oraz ~7× szybsi w inferencji niż referencja.

## 12. Weryfikacja przyczynowości

[`CAUSALITY_AND_REGRESSION_AUDIT.md`] 16/16 kontroli `audit.py` (integralność protokołu i kodu,
chronologia T → K → 2026, krzywe wyłącznie na T, ziarna, przerwa ≥ 73 h), 53 testy modeli badania
(skończoność, niezależność od porcji, checkpointy, przyczynowość czasowa RNN/TCN/Transformer), 63 + 26
istniejących testów przyczynowości i ablacji — wszystkie zaliczone przed i po badaniu. Regresja: istniejący
końcowy TCN odtwarza archiwalny rejestr V1 z różnicą 0,0; wariant ekonomiczny bazowy = zamrożone warstwy
(różnica 0,0). Jedna kontrola (przerwa w6) wymagała korekty definicji — opisana jawnie. Nieweryfikowalne:
rzeczywiste momenty publikacji metryk (konwencja 48 h), pełna historia finansowania.

## 13. Wybór końcowego modelu

[`FINAL_MODEL_SELECTION.md`] Reguła `final_decision` (zamrożona): kandydaci CAND_GRU, CAND_TCN i RIDGE_BEST
spełniają non-inferiority IC z dużym zapasem, ale nie spełniają bramki Sharpe SLEEVE (≥ 2,199 na K).
**Dotychczasowy TCN powinien pozostać końcowym modelem systemu według zamrożonego protokołu.** Nie ma
podstaw w zamrożonym kryterium do zastąpienia go inną architekturą. Najlepszy model głęboki predykcyjnie:
CAND_TCN/CAND_GRU; najlepsze rozwiązanie ekonomiczne na K (opisowo): Transformer z epokami historycznymi
(PRODUCT +0,08 [−0,10; 0,30] względem TCN_REF — nierozróżnialne).

## 14. Retrospektywna ewaluacja w 2026 roku

Po `FINAL_FREEZE.json`: trening w6 przez E* epok, 5 ziaren, forma ENS5 (średnia z-score); styczeń–październik
2026, zamrożony kod V1 [`eval/final_2026/final_2026_summary.json`, rys. f20]:

| Model | IC | SLEEVE | PRODUCT | zwrot SLEEVE (suma) | MDD SLEEVE |
|---|---:|---:|---:|---:|---:|
| TCN_REF_F0 ENS5 | 0,105 | 1,891 | 2,000 | | |
| istniejący końcowy TCN (A_1735) | 0,096 | 2,141 | 2,198 | 28,2 % | −7,5 % |
| TCN_REF_F1 ENS5 | 0,103 | 1,964 | 2,068 | | |
| CAND_GRU ENS5 | **0,135** | **2,226** | **2,288** | 30,3 % | −8,6 % |
| CAND_TCN ENS5 | 0,130 | 2,202 | 2,287 | 29,8 % | −8,4 % |
| Ridge (w6) | 0,129 | 1,855 | 2,018 | 22,5 % | −5,9 % |
| momentum 24 h | 0,017 | 1,353 | 1,332 | 14,0 % | −6,7 % |

Rozrzut ziaren: TCN_REF SLEEVE 1,74–2,14, CAND_GRU 2,19–2,27, CAND_TCN 2,13–2,25. Różnice względem TCN_REF ENS5
[`analysis/final_2026_differences_vs_TCN_REF_ENS5.json`]: CAND_GRU ΔIC +0,030 [0,015; 0,041], ΔSharpe SLEEVE
+0,34 [−0,35; 0,96]. [I] W 2026 kandydaci są lepsi predykcyjnie i liczbowo lepsi ekonomicznie (bez
rozróżnialności); wynik nie zmienia rekomendacji. Rok 2026 był wcześniej analizowany — nie jest testem
niezależnym.

## 15. Dyskusja wyników

1. **Rozbieżność IC–ekonomia.** Między modelami na K korelacja IC z Sharpe SLEEVE wynosi −0,45. Modele
   wybrane na IC (E* 1–4 lub strata L1) mają bardzo trwałe rangi (autokorelacja 24 h 0,82–0,94), a nieliniowe
   modele trenowane dłużej (epoki historyczne 7–15) — rangi mniej trwałe (0,32–0,59) i wyższy Sharpe
   (korelacja trwałości z Sharpe −0,59) [rys. f11]. Warstwa wykonawcza z persistence 72 h i wiążącym
   budżetem obrotu może premiować sygnał bardziej „świeży” niż ten, który maksymalizuje IC na
   `execution_72h`. To hipoteza; badanie nie zawierało eksperymentu przyczynowego (np. sztucznego wygładzania
   score'ów), który by ją potwierdził.
2. **Wybór metryki nadrzędnej.** IC jako kryterium wyboru epok, konfiguracji i straty systematycznie
   przesuwał wybór w stronę modeli o trwałych rangach. Wniosek nie unieważnia reguły (zamrożonej przed
   eksperymentami), ale wskazuje, że w przyszłych badaniach kryterium powinno uwzględniać cel
   ekonomiczny lub trwałość sygnału już na etapie strojenia.
3. **Niestabilność wyniku ekonomicznego w czasie.** Różnica Sharpe kandydat–referencja: T ≈ 0, K ≈ −0,8,
   2026 ≈ +0,3; żaden przedział nie wyklucza zera w sposób stabilny. Przewaga IC jest natomiast stabilna
   (K i 2026).
4. **Architektura ma drugorzędne znaczenie.** Najlepsze konfiguracje rodzin mieszczą się w 0,008 IC; Ridge
   jest konkurencyjny predykcyjnie. Większe znaczenie mają funkcja straty (L1 +0,014–0,019), liczba epok
   i długość sekwencji (L6).
5. **Hipotezy projektowe systemu niepotwierdzone predykcyjnie:** weighted RankNet z ogonami (L3) przegrywa
   ze standardową RankNet; L = 24 nie jest lepsze od L = 6; metryki rynku kontraktów i maski nie podnoszą IC.

## 16. Ograniczenia badań

* Retrospektywny charakter całej ewaluacji; brak handlu rzeczywistego.
* Rok 2026 był analizowany przed badaniem (ablacja reprezentacji, istniejący końcowy TCN) — retrospektywa
  2026 nie jest testem niezależnym.
* Ryzyko przeuczenia na poziomie wyboru konfiguracji: T-IC jest optymistycznie obciążony (wybór epok
  i konfiguracji na tych samych foldach); potwierdzenie na K ogranicza, ale nie usuwa tego problemu.
* Wielokrotność porównań: korekta Holma tylko w dwóch rodzinach potwierdzających; pozostałe wyniki
  eksploracyjne.
* Zależności czasowe: bootstrap blokowy (336 h, 20 dni) — przy 3 foldach K i ~13 tys. godzin moc testów
  różnic Sharpe jest niska.
* Ograniczona przestrzeń: 6 rodzin, 3 pojemności, przeglądy jednowymiarowe, jedna interakcja na finalistę;
  przesiew na 3 ziarnach mógł odrzucić perspektywiczny model (np. LSTM ekonomicznie najlepszy na T).
* Bramka Sharpe stosowała estymatę punktową; przy szerokich przedziałach decyzja jest wrażliwa na szum.
* Niepełna informacja o historycznej dostępności metryk (konwencja 48 h), niekompletna historia
  finansowania, świece bez transakcji, założenia realizacji (cena zamknięcia, opóźnienie 1 h).
* Zmienność warunków rynkowych (zmiana relacji IC–Sharpe między okresami).
* Niedeterminizm GPU (powtórzenia zgodne do ~1e-6 IC, nie bitowo).

## 17. Wnioski

| Pytanie | Wynik | Status hipotezy |
|---|---|---|
| Q1 DL vs prostsze | Wyższość nad momentum (p < 0,001); nad Ridge predykcyjnie brak dowodu (p = 0,11); ekonomicznie TCN_REF > Ridge na K | potwierdzona (momentum), **nierozstrzygnięta** (Ridge) |
| Q2 najlepsza rodzina | Różnice T-IC rodzin ≤ 0,008; GRU i TCN nieznacznie najlepsze; na K kolejność się zmienia | **nierozstrzygnięta** (różnice małe, niestabilne) |
| Q3 konfiguracja TCN | Predykcyjnie zdominowana przez mniejsze sieci i wcześniejsze zatrzymanie; ekonomicznie najlepsza/bliska najlepszej na K | **częściowo niepotwierdzona** (IC), potwierdzona ekonomicznie na K |
| Q4 kompromis | Konfiguracje 3–5× mniejsze w granicy δ (GRU 2 161, TCN 1 137 vs 5–6 tys.) | potwierdzona |
| Q5 długość sekwencji | L6 najlepsze; dłuższa historia nie poprawia IC | hipoteza zależności od L **niepotwierdzona** w kierunku dłuższej historii |
| Q6 metryki rynkowe | F3 (spot) ≥ F1 w IC; ekonomicznie niespójne | **niepotwierdzona** |
| Q7 maski | F2 < F1 dla TCN (przepis hist.), w granicy δ u finalistów | **niepotwierdzona** |
| Q8 weighted RankNet | L1 > L2 > L3 ≈ L0 (odwrotnie do hipotezy) | **odrzucona** w kierunku oczekiwanym |
| Q9 komponenty | B3 i TREND poprawiają Sharpe; persistence ~0 | potwierdzona dla B3/TREND, **niepotwierdzona** dla persistence |
| Q10 stabilność | IC stabilne między foldami, ziarnami i w 2026; ekonomia niestabilna między okresami; wynik dodatni do 45 pb | **częściowo potwierdzona** |

Rekomendacja końcowa: pozostawić TCN_REF_F0 (zgodnie z zamrożonym protokołem). Decyzję o ewentualnej
zmianie modelu na podstawie przewagi predykcyjnej kandydatów pozostawiono autorowi.

## Załącznik — wykresy rekomendowane do głównej treści pracy

f01 (przesiew rodzin), f03/f04 (ablacja reprezentacji), f06 (długość sekwencji), f07 (straty), f08 (IC per
fold K), f10 i f11 (IC vs Sharpe, trwałość rang), f13 (rozkład IC), f14 (koszt), f15 PRODUCT (krzywa
kapitału i obsunięcie), f17 (koszty), f19 (komponenty), f20 (2026). Pozostałe (f02, f05, f09, f12, f15
SLEEVE/STANDALONE, f16, f18) — załączniki. Dane źródłowe każdego wykresu: `figures/<nazwa>.csv`; kod:
`research/thesis_experimental_study/make_figures.py`.

---

## Uzupełnienie (2026-12-06) — PERSIST-1: test przyczynowy hipotezy trwałości rang

Protokół: `followup/PERSISTENCE_TEST_PROTOCOL.md`, zamrożony w `followup/PERSIST_FREEZE.json` (po zamrożeniu
FORWARD-SHADOW-1, przed jakąkolwiek symulacją). Badanie **eksploracyjne** na foldach w0–w5 (bez danych 2026);
nie zmienia decyzji o modelu końcowym. Kod: `research/thesis_experimental_study/persist.py`; wyniki:
`followup/persist/PERSISTENCE_RESULTS.csv`, `persist_verdict.json`, `persist_sharpe_difference_ci.csv`;
rys. `figures/f21_trwalosc_vs_sharpe_persist1`.

**Pytanie.** Sekcja 15 postawiła hipotezę, że ujemna zależność między trwałością rang a Sharpe (korelacja −0,59
między grupami modeli) jest mechanizmem: przy wiążącym budżecie obrotu trwały sygnał „marnuje” obrót. PERSIST-1
manipuluje wyłącznie trwałością score'ów tych samych modeli (TCN_REF_F0, CAND_GRU) przy zamrożonej warstwie V1.

**Bramka równoważności:** PASS — surowe score'y przez nowy kod odtwarzają rejestry fazy 7 bitowo (różnica 0,0).
Standaryzacja Z zmienia Sharpe SLEEVE minimalnie (TCN_REF 1,486 → 1,494; CAND_GRU 1,050 → 1,048).

**Wyniki (pooled w0–w5, Sharpe SLEEVE, średnia dzienna z ziaren; 540 symulacji):**

| Wariant | TCN_REF trwałość | TCN_REF IC | TCN_REF SLEEVE | GRU trwałość | GRU IC | GRU SLEEVE |
|---|---|---|---|---|---|---|
| Z | 0,578 | 0,076 | 1,494 | 0,894 | 0,119 | 1,048 |
| SMOOTH(6) | 0,690 | 0,079 | 1,481 | 0,935 | 0,118 | 1,062 |
| SMOOTH(24) | 0,878 | 0,086 | 1,510 | 0,977 | 0,115 | 1,095 |
| SMOOTH(72) | 0,965 | 0,093 | 1,561 | 0,992 | 0,112 | 1,163 |
| INNOV(0,5) | 0,273 | 0,064 | 1,496 | 0,744 | 0,115 | 1,037 |
| INNOV(1) | 0,085 | 0,053 | 1,505 | 0,561 | 0,108 | 1,044 |
| INNOV(2) | −0,087 | 0,039 | 1,459 | 0,255 | 0,091 | 1,051 |
| NOISE(0,5) | 0,413 | 0,066 | 1,503 | 0,688 | 0,106 | 1,061 |
| NOISE(1) | 0,249 | 0,051 | 1,525 | 0,422 | 0,084 | 1,080 |
| NOISE(2) | 0,104 | 0,033 | 1,543 | 0,167 | 0,053 | 1,096 |

* **P1 (wygładzanie TCN_REF obniża Sharpe): niespełnione.** Kierunek przeciwny: SMOOTH(72) > Z
  (+0,067, CI [−0,160; 0,299]); monotoniczny spadek tylko w 1 z 3 kroków. Trwałość rośnie zgodnie z manipulacją.
* **P2 (innowacja podnosi Sharpe CAND_GRU): niespełnione.** INNOV(1) − Z = −0,005, CI [−0,073; 0,067]; kierunek
  dodatni w 2 z 6 foldów; trwałość spada z 0,894 do 0,561.
* **P3 (informacja vs szum przy tej samej trwałości):** we wszystkich 3 punktach INNOV ma Sharpe **niższy** niż
  interpolowany NOISE.
* **Werdykt: NOT SUPPORTED.** Ramię PERSIST nie jest dodawane do FORWARD-SHADOW-1 (§7 tego protokołu).

**Mechanizm.** Budżet obrotu wiąże w 98,3 % godzin we wszystkich 20 kombinacjach; obrót roczny jest równy budżetowi
(23,6) niezależnie od wariantu, a średnia frakcja wypełnienia α ≈ 0,02. Luka śledzenia zmienia się nieznacznie
(TCN_REF 0,68–0,76; GRU 0,57–0,60) i nie w sposób przewidywany przez hipotezę. Wszystkie efekty transformacji na
Sharpe SLEEVE mieszczą się w ±0,12 przy przedziałach zawierających 0, podczas gdy różnica między modelami przy tej
samej transformacji Z wynosi 0,45 (1,494 vs 1,048).

**Interpretacja.** Przy zamrożonej warstwie V1 (persistence 72 h, mieszanka z B3, wiążący budżet) Sharpe jest
mało wrażliwy na trwałość score'ów wejściowych, a także — co pokazuje kontrola NOISE — na ich zawartość
informacyjną: zaszumienie obniżające IC CAND_GRU z 0,119 do 0,053 nie obniżyło Sharpe (1,048 → 1,096). Ujemna
korelacja trwałość–Sharpe między modelami (sekcja 15) **nie jest więc wyjaśniona samą trwałością**; bardziej
zgodna z danymi jest hipoteza konkurencyjna H_N (różnice między modelami innymi niż trwałość). Ten sam wynik
osłabia też związek między IC a ekonomią: przy tej warstwie wykonawczej ranking godzinowy jest przekształcany
w portfel w sposób, który w dużej mierze niweluje różnice w IC. Dodatkowa obserwacja opisowa: wygładzanie EMA
podnosi IC TCN_REF (0,076 → 0,093 przy h = 72), co jest zgodne z uśrednianiem szumu predykcji w czasie; dla
CAND_GRU obniża IC nieznacznie.

**Ograniczenia.** Foldy były już widziane (eksploracja); jedna warstwa wykonawcza; transformacje zmieniają też
rozkład wielkości score'ów. Wniosek dla pracy: w rozdziale 4 opisać hipotezę trwałości jako **sprawdzoną
i niepotwierdzoną**; rozbieżność IC–Sharpe pozostaje faktem empirycznym bez zidentyfikowanego mechanizmu,
a ocena modeli w tym systemie wymaga metryki ekonomicznej, nie samego IC.
