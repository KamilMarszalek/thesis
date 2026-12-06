# THESIS_UPDATE_GUIDE — instrukcja aktualizacji pracy dyplomowej

Podstawa: `FINAL_REPORT.md`, `FINAL_MODEL_SELECTION.md`. Pliki LaTeX nie były modyfikowane
(`OneDrive/Desktop/WUT_Thesis/tex/*.tex` — tylko odczyt). Numeracja według aktualnego `main.toc`.

## 0. Scenariusze

* **Scenariusz A (rekomendacja zamrożonego protokołu): TCN pozostaje modelem końcowym.** Opis architektury
  w 3.5 pozostaje poprawny; zmieniają się uzasadnienia wyborów projektowych i dochodzi rozdział
  eksperymentalny. Ten dokument opisuje przede wszystkim scenariusz A.
* **Scenariusz B (decyzja autora poza regułą): zastąpienie modelu kandydatem GRU lub TCN-L6.** Wymaga
  przepisania 3.4.5 i 3.5 (sekcja 4) oraz uczciwego opisu, że reguła zamrożona tego nie rekomendowała.

## 1. Rozdział 2 — podstawy teoretyczne

| Fragment | Status | Zmiana |
|---|---|---|
| 2.2 uczenie rankingowe, RankNet | poprawny | dodać: standardowa RankNet jako wariant porównawczy; wynik, że ważenie par nie poprawiło IC |
| 2.3 sieci do szeregów czasowych | poprawny, niepełny | dodać krótko GRU/LSTM, Transformer Encoder z maską przyczynową, MLP i Ridge jako benchmarki (wszystkie badane) |
| 2.4 przegląd badań | poprawny | dodać zdanie o rozbieżności metryk predykcyjnych i ekonomicznych (motywacja rozdziału 4) |

## 2. Podrozdziały rozdziału 3 (scenariusz A)

| Podrozdział | Pozostaje poprawne | Wymaga zmiany / uzupełnienia |
|---|---|---|
| 3.4.3 cechy sytuacji rynkowej | definicje 8 metryk, opóźnienie 48 h, konwencja dostępności | dodać wynik: metryki nie podnoszą IC (F3 spot ≥ F1), maski obniżają IC; stały kanał `metrics_available` nie wnosi informacji (F1 ≥ F0) — uzasadnić pozostawienie cech wynikiem ekonomicznym, nie IC; zaznaczyć konwencję 48 h jako założenie |
| 3.4.4 etykiety | definicja `exec_train_raw`, winsoryzacja per fold | dodać rozróżnienie etykiety treningowej i ewaluacyjnej `execution_72h` używanej w badaniu |
| 3.4.5 sekwencje | konstrukcja okien, warunek ciągłości (wiersz ~1812) | zdanie „przyjęto L = 24” (wiersz ~1580) uzupełnić o wynik badania długości: L6 ≥ L12 ≥ L24 ≥ L48 w IC dla TCN; L24 nie jest uzasadnione predykcyjnie |
| 3.5.1 architektura | definicja, 5 361 parametrów, tabela (wiersze ~2066–2614) | wiersz ~2625 („analizowano warianty…”) zastąpić odwołaniem do badania szerokości/głębokości (TCN h8/h16/h32/h64, 2–4 bloki, k 2/3/5): mniejsze sieci mają równy lub wyższy IC; konfigurację uzasadnia wynik ekonomiczny na K |
| 3.5.2 sploty i pole recepcyjne | bez zmian | — |
| 3.5.3 funkcja straty | definicje (wiersze ~3124–3360) | dodać wynik porównania L0–L3: standardowa RankNet ma wyższy IC (+0,014–0,019); ważenie ogonów nie jest uzasadnione predykcyjnie — nie przedstawiać go jako „ulepszenia” bez zastrzeżenia |
| 3.5.4 organizacja uczenia | plan porcji, ziarna, AdamW | liczba epok (mediana historycznych, wiersze ~4423–4468): dodać, że krzywe uczenia wskazują maksimum IC przy 1–4 epokach, a epoki historyczne obniżają IC, ale podnoszą Sharpe (sekcja 15 raportu) |
| 3.5.5 generowanie predykcji | bez zmian | — |
| 3.6 strategia (planowany) | — | wykorzystać wynik komponentów: persistence ≈ 0, B3 i TREND poprawiają Sharpe; budżet obrotu wiąże w ~98 % godzin; wrażliwość na koszt i budżet |

## 3. Rozdział implementacyjny i eksperymentalny

**Implementacja (nowe akapity):** izolowany pakiet `research/thesis_experimental_study/` (data, models, train,
evaluate, select, econ, confirm, final, audit), zamrożenie protokołu skrótami SHA, zaślepienie foldów K
kodem (`evaluate.guard`), kolejka zadań z budżetem (`orchestrate.py`), rejestr 974 przebiegów.

**Rekomendowana struktura rozdziału eksperymentalnego (~18–22 stron z 60–80):**

1. Cel i pytania badawcze (1 s.) — tabela Q1–Q10.
2. Protokół (3 s.) — podziały T/K/2026, krzywe uczenia i E*, metryki, bootstrap, reguła wyboru; tabela foldów.
3. Ablacja danych wejściowych (2 s.) — tabela F0–F5 (T i K), rys. f03/f04.
4. Porównanie rodzin modeli (3 s.) — tabela najlepszych konfiguracji (sekcja 5 raportu), rys. f01, f14.
5. Finaliści: architektura, długość, strata (3 s.) — rys. f06, f07; tabela przeglądów w załączniku.
6. Potwierdzenie na K i wybór modelu (3 s.) — tabela z `FINAL_MODEL_SELECTION.md` §3–4, rys. f08, f13.
7. Ocena ekonomiczna (3 s.) — komponenty (rys. f19), wrażliwość (rys. f17), krzywa kapitału (rys. f15 PRODUCT).
8. Rozbieżność IC–ekonomia (1,5 s.) — rys. f10, f11; jawnie jako hipoteza.
9. Retrospektywa 2026 (1,5 s.) — tabela §14 raportu, rys. f20; zastrzeżenie o wcześniejszej analizie 2026.
10. Audyt przyczynowości (1 s.) — podsumowanie `CAUSALITY_AND_REGRESSION_AUDIT.md`.
11. Ograniczenia i wnioski (1 s.) — tabela odpowiedzi Q1–Q10.

**Załączniki:** pełna tabela przesiewu (22 konfiguracje), przeglądy GRU/TCN (rys. f05), wyniki per ziarno
(rys. f09), parametry vs IC (f02, f12), krzywe SLEEVE/STANDALONE (f15), miesięczne wyniki (f16), opóźnienia
(f18), wycinek rejestru eksperymentów.

## 4. Podsumowanie i dalsze kierunki

Do dodania: (a) kryterium strojenia zgodne z celem ekonomicznym (lub kontrola trwałości sygnału);
(b) eksperyment przyczynowy dla hipotezy trwałości rang (np. wygładzanie score'ów kandydatów);
(c) test prospektywny (forward) bez wcześniejszego dostępu do danych; (d) mniejsze modele z L6 i standardową
RankNet jako kierunek uproszczenia systemu.

## 5. Scenariusz B — materiał do przepisania 3.5 (gdyby autor wybrał CAND_GRU)

* **Architektura [F, `research/thesis_experimental_study/models.py`]:** wejście x ∈ ℝ^{B×6×15} (L = 6 godzin,
  F5: 13 cech spot + 2 cechy ETH). Jednowarstwowy GRU (hidden 16, konwencja PyTorch `nn.GRU`):
  r_t = σ(W_ir x_t + b_ir + W_hr h_{t−1} + b_hr), z_t = σ(W_iz x_t + b_iz + W_hz h_{t−1} + b_hz),
  n_t = tanh(W_in x_t + b_in + r_t ⊙ (W_hn h_{t−1} + b_hn)), h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t−1}, h_0 = 0;
  wyjście h_6 ∈ ℝ^{16} → Dropout(0,1)
  → głowa Linear(16,16) → GELU → Dropout(0,1) → Linear(16,1) → score. Liczba parametrów: 1 873 (zapis `runs/K_CAND_GRU_s0/w3/fold.json`).
* **Uczenie:** standardowa RankNet (L1) na parach w przekroju godzinowym, AdamW lr 1e-3, wd 1e-4, obcinanie
  1,0, 12 epok (E* z krzywych T), plan porcji i ziarna jak w systemie.
* **Inferencja:** forma ENS5 (średnia z-score 5 ziaren per godzina), predykcje `runs/F_CAND_GRU_s*/w6/`.
* **Uzasadnienie i ograniczenia:** K-IC 0,107 vs 0,074; Sharpe SLEEVE na K 1,58 vs 2,30 (bramka niespełniona);
  2026: IC 0,135, SLEEVE 2,23 (retrospektywa). Ograniczenia: krótki kontekst (6 h), brak metryk BTC,
  rekurencja sekwencyjna.
* Analogiczny materiał dla CAND_TCN: TCN hidden 8, dylatacje [1, 2], k = 3, F1, L6, L1, 1 137 parametrów,
  pole recepcyjne 1 + 2·(3−1)·(1+2) = 13 ≥ L.
