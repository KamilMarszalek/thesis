# PERSIST-1 — protokół testu hipotezy trwałości rang (opcja 4)

Status: **PROJEKT — do akceptacji autora.** Po akceptacji: zapis `PERSIST_FREEZE.json` (SHA tego pliku i kodu),
**po** zamrożeniu FORWARD-SHADOW-1 i przed jakąkolwiek symulacją. Do tego momentu nic nie jest uruchamiane.

## 1. Status metodologiczny

Badanie **eksploracyjne**: foldy K (w3–w5) zostały odślepione w THESIS-EXPERIMENTAL-STUDY, a foldy T (w0–w2)
posłużyły do wyboru kandydatów. Wynik nie zmienia decyzji o modelu końcowym (pozostaje istniejący TCN) i trafia do
dyskusji raportu jako test wyjaśnienia rozbieżności IC–ekonomia. **Dane z 2026 r. nie są używane.**

## 2. Hipoteza

**H_P:** przy zamrożonej warstwie wykonawczej V1 (persistence 72 h, budżet obrotu wiążący w ~98 % godzin) i przy
niezmienionej informacji w sygnale, mniejsza trwałość rang wejściowych score'ów prowadzi do wyższego Sharpe
netto. Mechanizm postulowany: trwały sygnał zużywa budżet na doganianie celu, który zmienia się wolno (duża
luka śledzenia), podczas gdy sygnał „świeży” kieruje obrót w nowe informacje.

**Hipoteza konkurencyjna H_N:** zależność trwałość–Sharpe w badaniu wynika z innych różnic między modelami
(liczba epok, strata, architektura), a manipulacja samą trwałością nie zmienia Sharpe w przewidywanym kierunku.

## 3. Dane, modele i warstwa wykonawcza

* Foldy CV w0–w5 (2022H2–2025H1), etykieta `execution_72h`, przekroje ≥ 20 aktywów.
* Źródła (bez ponownego treningu): **TCN_REF_F0** (ablacja A, 5 ziaren, wszystkie foldy) i **CAND_GRU** (foldy T:
  przebiegi P5, 3 ziarna, epoka E* = 12; foldy K: przebiegi K, 5 ziaren) — dokładnie te same co w fazie 7.
* Symulacja: kompozycja zamrożonych bloków V1 jak w `econ.py` (persistence 72 h, opóźnienie 0, budżet ×1, koszt
  15 pb), warstwy STANDALONE i SLEEVE; PRODUCT = 0,669608·SLEEVE + 0,330392·TREND. Z rejestru godzinowego
  zapisywane są dodatkowo `tracking_error`, `desired_turnover`, `alpha` (frakcja wypełnienia).

## 4. Transformacje score'ów (przyczynowe, ustalone z góry)

Dla każdego źródła, foldu i ziarna, na predykcjach OOF foldu posortowanych po (symbol, czas):

* **Z (bazowa):** z_{t,s} = (score − średnia przekroju) / odchylenie przekroju (ddof = 1; odchylenie 0 → 1).
* **SMOOTH(h), h ∈ {6, 24, 72} h:** EMA per symbol na z: m_t = (1 − a)·m_{t−1} + a·z_t, a = 1 − 2^{−1/h};
  jeśli poprzednia obserwacja symbolu nie jest dokładnie z godziny t − 1, EMA startuje od z_t. Wynik ponownie
  z-scorowany w przekroju. Oczekiwanie: trwałość ↑.
* **INNOV(β), β ∈ {0,5; 1; 2}:** z'_t = z_t + β·(z_t − z_{t−24}), gdzie z_{t−24} to wartość tego samego symbolu
  dokładnie 24 h wcześniej w tym samym foldzie; przy braku — różnica = 0. Ponownie z-scorowany. Oczekiwanie:
  trwałość ↓ przy zachowaniu informacji bieżącej.
* **NOISE(σ), σ ∈ {0,5; 1; 2}:** z'_t = z_t + σ·ε, ε ~ N(0, 1) niezależne per wiersz (PCG64, ziarno
  20261206 + 100·fold + numer ziarna modelu). Ponownie z-scorowany. Kontrola: trwałość ↓ kosztem informacji.

Wszystkie transformacje używają wyłącznie bieżących i przeszłych wartości (przyczynowość). Razem 10 wariantów
(Z + 3 + 3 + 3) × 54 pary (źródło, ziarno, fold) = 540 symulacji.

## 5. Metryki (na wariant × model, pooled w0–w5 oraz per fold)

* **Trwałość:** średnia po godzinach korelacji Pearsona rang percentylowych przekroju w t i t − 24 h (symbole
  obecne w obu godzinach) — ta sama definicja co `analysis/phase8_score_persistence.csv`.
* **IC:** godzinowy Spearman z `execution_72h`.
* **Ekonomia:** Sharpe STANDALONE / SLEEVE / PRODUCT (średnia dziennych stóp z ziaren), zwrot roczny, MDD,
  ekspozycja brutto, obrót.
* **Mechanizm:** średni `tracking_error` (L1 odległość celu od pozycji), średnia frakcja wypełnienia `alpha`,
  udział godzin z wiążącym budżetem.

## 6. Kontrola równoważności (bramka przed analizą)

Wariant Z różni się od surowych score'ów tylko skalą w przekroju. Bramka: dla 1 źródła × 1 foldu symulacja
wariantu bez transformacji (surowe score'y przez nowy kod) musi odtworzyć dzienne stopy fazy 7 (BASE) z różnicą
0,0. Różnica Z vs surowe score'y jest raportowana (nie jest błędem — sizing może zależeć od wielkości score'a);
**punktem odniesienia wszystkich kontrastów jest Z**.

## 7. Przewidywania i werdykt (ustalone z góry)

Kontrasty liczone na Sharpe SLEEVE (pooled w0–w5, średnia dzienna z ziaren), CI: sparowany 20-dniowy bootstrap
blokowy w obrębie foldów (zamrożony helper replikacji).

* **P1 (wygładzanie TCN_REF):** Sharpe SLEEVE maleje wraz z h: Z > SMOOTH(6) > SMOOTH(24) > SMOOTH(72) — co
  najmniej Z > SMOOTH(72) oraz monotoniczność w ≥ 2 z 3 kroków; trwałość rośnie.
* **P2 (innowacja CAND_GRU):** INNOV(1) > Z w Sharpe SLEEVE; kierunek zgodny w ≥ 4 z 6 foldów; trwałość maleje.
* **P3 (informacja vs szum, wtórne):** dla CAND_GRU przy zbliżonej trwałości (interpolacja liniowa na osi
  trwałości) INNOV ma wyższy Sharpe SLEEVE niż NOISE.

**Werdykt:**
* **SUPPORTED** — P1 i P2 spełnione kierunkowo **oraz** CI kontrastu INNOV(1) − Z dla CAND_GRU ma dolną
  granicę > 0;
* **PARTIAL** — P1 i P2 spełnione kierunkowo, CI zawiera 0;
* **NOT SUPPORTED** — P1 lub P2 niespełnione kierunkowo (np. wygładzanie nie obniża Sharpe lub innowacja go
  nie podnosi).

P3 i metryki mechanizmu są raportowane niezależnie od werdyktu i pomagają odróżnić „świeżość informacji”
od „jakiejkolwiek zmiany”.

## 8. Reguła dla FORWARD-SHADOW-1 §7

Tylko przy werdykcie SUPPORTED: β* = wartość β ∈ {0,5; 1; 2} o najwyższym pooled Sharpe SLEEVE dla CAND_GRU na
w0–w5 (remis w granicy 0,02 → mniejsze β). Wariant CAND_GRU ENS5 · INNOV(β*) zostaje dodany do testu
prospektywnego jako ramię cienia bez prawa decyzji.

## 9. Zasoby i artefakty

* Wyłącznie CPU (bez GPU, bez treningu); szacunek: 540 symulacji × ~22 s / 6 procesów ≈ 35–60 min; limit
  3 h ściennego czasu.
* Kod: nowy moduł `research/thesis_experimental_study/persist.py` (zamrożone moduły badania bez zmian).
* Wyniki: `followup/persist/PERSISTENCE_RESULTS.csv`, `followup/persist/persist_verdict.json`, wykres trwałość–
  Sharpe (f21, PDF + SVG + CSV), sekcja dyskusji w `FINAL_REPORT.md` dopisana jako uzupełnienie z datą.

## 10. Ograniczenia

* Eksploracyjny charakter (foldy już widziane); brak korekty na wielokrotność poza jednym kontrastem werdyktu.
* Transformacje zmieniają też rozkład wielkości score'ów, co może wpływać na sizing niezależnie od trwałości —
  dlatego kontrola NOISE i metryki mechanizmu.
* Wynik dotyczy zamrożonej warstwy V1 (persistence 72 h, budżet); nie uogólnia się na inne mechanizmy wykonania.
