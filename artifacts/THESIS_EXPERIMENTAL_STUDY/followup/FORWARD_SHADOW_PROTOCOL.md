# FORWARD-SHADOW-1 — protokół testu prospektywnego (opcja 3)

Status: **PROJEKT — do akceptacji autora.** Po akceptacji: zapis `FORWARD_SHADOW_FREEZE.json` (SHA tego pliku,
checkpointów i kodu) **przed** pobraniem lub odczytem jakichkolwiek danych od 2026-11-01 oraz przed poznaniem
wyników PERSIST-1. Do tego momentu nic nie jest uruchamiane.

## 1. Cel i relacja do pracy dyplomowej

Rozstrzygnąć prospektywnie, na danych niewidzianych przez żaden model ani decyzję, czy kandydat o lepszym
rankingu (CAND_GRU) powinien zastąpić model końcowy systemu. Praca dyplomowa pozostaje przy decyzji
THESIS-EXPERIMENTAL-STUDY (model końcowy = istniejący TCN, opcja 1); FORWARD-SHADOW-1 jest opisany w pracy
jako trwający test / kierunek dalszych prac. Wynik testu jest rekomendacją; zamiana modelu wymaga decyzji autora.

## 2. Ramiona (zamrożone, bez ponownego trenowania)

| Rola | Ramię | Źródło | Identyfikacja |
|---|---|---|---|
| **Inkumbent** (decyzja) | istniejący końcowy TCN systemu (A_1735; F0, L24, L3, 9 epok) | `artifacts/tcn_l24_final_2026_equity1` | checkpoint SHA `a0202de5…` |
| **Pretendent** (decyzja) | CAND_GRU ENS5 (GRU h16, F5, L6, L1, 12 epok; średnia z-score 5 ziaren per godzina) | `runs/F_CAND_GRU_s0..s4/w6/model.pt` | SHA z `fold.json` (s0 `33bbd3cc…` … s4 `2590ff98…`) |
| cień (opisowo) | CAND_TCN ENS5 | `runs/F_CAND_TCN_s0..s4/w6` | SHA z `fold.json` |
| cień (opisowo) | TCN_REF_F0 ENS5 (5 ziaren ablacji A) | ablacja, `runs/final/A/s*` | SHA z manifestu ablacji |
| cień (opisowo) | Ridge w6 (RIDGE_DH, α 1) | `runs/RIDGE_DH_FINAL/w6` | SHA predykcji/współczynników |
| cień (opisowo) | momentum 24 h | — | — |
| cień (opisowo, warunkowo) | wariant PERSIST (patrz §7) | definiowany regułą PERSIST-1 | — |

Porównywane są formy wdrożeniowe: inkumbent to pojedynczy, faktycznie używany checkpoint systemu, pretendent to
zadeklarowana w `FINAL_FREEZE.json` forma ENS5. Różnica wynikająca z uśredniania ziaren jest więc częścią
porównania; TCN_REF_F0 ENS5 (cień) pozwala ją oddzielić opisowo.

Wszystkie checkpointy pochodzą z treningu w6 zakończonego 2025-12-28; w trakcie testu nie są ponownie trenowane
(starzenie się modeli jest częścią testu i jest raportowane).

## 3. Okres i harmonogram

* Okres testu: miesiące kalendarzowe od **2026-11** (dane godzinowe od 2026-11-01 nie zostały dotąd pobrane ani
  odczytane przez żaden model badania).
* Miesiąc M jest oceniany po udostępnieniu danych do 4. dnia miesiąca M+1 (etykieta `execution_72h` wymaga 72 h
  + 1 h).
* **Look 1 (opisowy, bez decyzji):** po 6 miesiącach (2026-11 … 2027-04).
* **Look 2 (decyzyjny):** po 12 miesiącach (2026-11 … 2027-10). Brak innych momentów decyzyjnych; brak
  wcześniejszego zatrzymania.

## 4. Procedura miesięczna (dwuetapowa, append-only)

1. Pobranie danych miesiąca (spot 1h, perp 1h, funding, metryki rynkowe Binance) — **każdorazowo po
   autoryzacji autora** (dostęp sieciowy).
2. Budowa wejść miesiąca (cechy spot, 8 metryk z opóźnieniem 48 h, okna L6/L24) z historią z poprzednich miesięcy.
3. **Predykcje wszystkich ramion** dla wszystkich godzin miesiąca → zapis niezmiennych plików z SHA w manifeście
   miesiąca, **przed** obliczeniem etykiet i ekonomii.
4. Etykiety `execution_72h`, IC godzinowy, zamrożony replay TCN_L24_CAUSAL_EXECUTION_V1 (ciągły od 2026-01-01;
  okres 2026-01…10 = rozbieg), warstwy STANDALONE/SLEEVE (+ PRODUCT, jeśli dostępny jest szereg TREND z
  potoku FORWARD-1).
5. Zapis stanu miesiąca (hash łańcuchowy z poprzednim); poprzednie miesiące nie są przeliczane.

## 5. Bramki infrastruktury (przed pierwszym miesiącem testu)

Potrzebny kod (jeszcze nie istnieje): budowniczy wejść miesięcznych dla trybu final, skrypt inferencji ramion,
ewaluator miesięczny. Każda bramka musi przejść **na danych do 2026-10-31** (już znanych), zanim zostanie
odczytany listopad:

| Bramka | Kryterium |
|---|---|
| G1 wejścia | odbudowane wejścia za 2026-01…10 = `final_source_values.npy` / okna (bitowo) |
| G2 inferencja | predykcje ramion za 2026-01…10 = predykcje z `eval/final_2026` (|Δ| ≤ 1e-6; ENS5 identycznym kodem) |
| G3 replay | rejestry 2026-01…10 = rejestry `eval/final_2026` (bitowo lub różnica ≤ 1e-12 z udokumentowaną przyczyną) |
| G4 etykiety | etykiety 2026-01…10 = `labels_2026()` (bitowo) |

Niespełnienie bramki → STOP i raport; tolerancje nie są zmieniane.

## 6. Reguła decyzyjna (Look 2; odpowiednik zamrożonej reguły badania)

Pretendent jest mniej złożony od inkumbenta (GRU 1 873 vs TCN 5 361 parametrów, ta sama klasa) → test
non-inferiority. **Rekomendacja zamiany** wtedy i tylko wtedy, gdy na 12 miesiącach testu:

* (a) ΔIC = IC(pretendent) − IC(inkumbent), sparowany godzinowo na wspólnych przekrojach (≥ 20 aktywów);
  bootstrap blokowy 336 h, 2000 losowań, ziarno 0: **dolna granica 95 % > −0,005**; oraz
* (b) **Sharpe SLEEVE pretendenta ≥ Sharpe SLEEVE inkumbenta − 0,10** (estymaty punktowe; dzienne stopy netto,
  koszt 15 pb, stały kapitał odniesienia).

W przeciwnym razie: rekomendacja pozostania przy inkumbencie. Jedno porównanie decyzyjne → brak korekty na
wielokrotność; wszystkie ramiona cienia są opisowe. Dodatkowo raportowane (bez wpływu na decyzję): sparowany
20-dniowy bootstrap różnicy Sharpe, wyniki miesięczne, rozrzut ziaren, ekspozycja, obrót, koszty, funding,
trwałość rang 24 h.

## 7. Miejsce na wariant z PERSIST-1 (zadeklarowane z góry)

Jeżeli PERSIST-1 zakończy się werdyktem **SUPPORTED** (według jego zamrożonego kryterium, wyłącznie na danych
sprzed 2026), do testu dodawane jest **jedno** ramię cienia: CAND_GRU ENS5 po transformacji INNOV(β*), gdzie β*
wybiera reguła PERSIST-1 §8. Ramię to: jest dodawane przed odczytem kolejnego miesiąca (miesiące już ocenione nie
są dla niego liczone wstecz — raportowane od pierwszego miesiąca po dodaniu), **nie może wywołać rekomendacji
zamiany** w tym protokole, raportowane jest opisowo. Przy innym werdykcie PERSIST-1 ramię nie jest dodawane.

## 8. Ograniczenia

* Moc niska: 12 miesięcy dziennych zwrotów nie rozróżnia różnic Sharpe rzędu 0,3–0,5; bramka (b) używa estymaty
  punktowej, tak jak reguła badania.
* Modele są coraz starsze (brak ponownego treningu); wynik dotyczy zamrożonych checkpointów.
* Luki danych (świece bez transakcji, brak archiwów, niepełny funding) są obsługiwane istniejącymi regułami V1
  i polityką uzupełniania z potoku FORWARD-1; każda decyzja o uzupełnieniu danych należy do autora i jest
  zapisywana.
* Test dotyczy warstwy SLEEVE zamrożonej strategii; PRODUCT zależy od dostępności szeregu TREND.

## 9. Czego protokół nie dopuszcza

Zmiany ramion, reguły lub okresu po zamrożeniu; ponownego trenowania; odczytu danych od 2026-11-01 przed
zapisem `FORWARD_SHADOW_FREEZE.json`; przeliczania zamkniętych miesięcy; użycia wyników testu do zmiany
decyzji w pracy dyplomowej bez jawnego opisu.
