# THESIS_INTEGRATION_GUIDE — jak opisać aplikację w pracy dyplomowej

Ten dokument podpowiada, które elementy aplikacji pokazać w pracy (60–80 stron), w jakim rozdziale
i z jakiego źródła. Sama praca (LaTeX) nie była modyfikowana. Wszystkie liczby poniżej pochodzą z
plików dowodowych w `paper_trading/docs/` — przy przenoszeniu do pracy warto cytować źródło, a nie przepisywać ręcznie.

## 1. Proponowane miejsce w strukturze pracy

| Rozdział pracy | Treść z aplikacji | Objętość |
|---|---|---|
| Metodologia — od modelu do decyzji | łańcuch cechy → TCN → ranga → trwałość 72 h → kwintyle → B3 → 12 rękawów → księga; zegary decyzji/wykonania | 2–3 s. |
| Implementacja systemu (nowy rozdział lub podrozdział) | architektura, cykl godzinowy, stany, przechowywanie stanu, API, frontend | 6–9 s. |
| Weryfikacja implementacji | zgodność z backtestem P1–P7, audyt przyczynowości, testy | 3–4 s. |
| Wyniki | wyłącznie wyniki backtestu V1 i — osobno, wyraźnie oznaczone — krótki okres paper tradingu live | 1–2 s. |
| Konfiguracja podziału kapitału | widok Configuration, zmiana od następnego dnia UTC (raport końcowy §13a) | 0,5 s. |
| Ograniczenia | dane live bez referencji, krótki horyzont live, symulacja wykonania | 1 s. |
| Załącznik | opis endpointów, schemat bazy, instrukcja uruchomienia | 2–3 s. |

## 2. Diagramy (Mermaid → SVG/PDF)

Źródła są w `ARCHITECTURE.md`. Eksport do grafiki wektorowej, np.:
`npx @mermaid-js/mermaid-cli -i diagram.mmd -o diagram.pdf` (każdy blok `mermaid` w osobnym pliku `.mmd`).

| Rysunek | Źródło | Proponowany podpis |
|---|---|---|
| Komponenty systemu | `ARCHITECTURE.md` §2 | Architektura aplikacji paper trading: źródła danych, backend, baza i interfejs |
| Przepływ danych | §3 | Przepływ danych od świec Binance do wyniku produktu |
| Sekwencja cyklu godzinowego | §4 | Godzinowy cykl decyzyjny: pobranie danych, decyzja i rozliczenie w jednej transakcji |
| Maszyna stanów | §5 | Stany aplikacji i przejścia między nimi |
| Schemat bazy | §6 | Model danych stanu aplikacji (SQLite) |
| Architektura fizyczna | §7 | Wdrożenie lokalne: procesy, porty i wolumeny |

## 3. Tabele

| Tabela | Źródło |
|---|---|
| Moduły i ich odpowiedzialności | `ARCHITECTURE.md` §1 |
| Zegary decyzji i wykonania | `CAUSALITY_AND_REGRESSION_AUDIT.md` §1 |
| Tolerancje i wyniki zgodności P1–P7 | `BACKTEST_LIVE_PARITY_REPORT.md` §1–2 |
| Pola manifestu pakietu modelu | `MODEL_INTEGRATION.md` §2 |
| Endpointy REST | `ARCHITECTURE.md` §10 |
| Testy (liczby i zakres) | `FINAL_IMPLEMENTATION_REPORT.md` §13 |
| Kryteria akceptacji i status | `FINAL_IMPLEMENTATION_REPORT.md` §19 |

## 4. Zrzuty ekranu

Rzeczywiste zrzuty (1440×900 @2x, pełna strona) są w `docs/screenshots/`:

* `replay-2026-10-*.png` — replay października 2026 (wyniki modelu liczone przez aplikację). W podpisie
  trzeba napisać „replay historyczny”, nie „paper trading”.
* `live-*.png` — sesja live od 2026-12-06 15:00 UTC, stan po pierwszym cyklu LIVE (2026-12-06 ok. 18:20 UTC; raport końcowy §17).
  Podpis: „sesja paper trading na danych bieżących, stan na <data>”.

Proponowany zestaw do pracy: Overview (stan, kapitał, krzywa wyniku), Ranking (tabela + historia rangi),
Portfolio (pozycje i cel), Performance (krzywa kapitału i obsunięcie), Model & system (pasek cykli, tożsamość pakietu,
cechy, jakość danych). Widok mobilny tylko jako ilustracja responsywności (opcjonalnie).

## 5. Zasady prezentacji wyników (ważne dla rzetelności)

1. **Backtest, replay i paper trading to trzy różne rzeczy.** Wyniki V1 (2026-01..10: produkt +21,70 %,
   Sharpe 2,20, max DD −5,50 %) to backtest. Replay października to odtworzenie historyczne tym samym
   kodem. Tylko sesja live jest paper tradingiem prospektywnym.
2. Wyniki replayu nie mogą być opisane jako wyniki paper tradingu.
3. Krótki okres live (godziny/dni) nie pozwala na wnioski statystyczne; aplikacja pokazuje Sharpe/Sortino
   jako „—” poniżej 30 dni — w pracy należy to uszanować.
4. Zgodność aplikacji z backtestem (P1–P7) jest argumentem za poprawnością implementacji, nie za
   skutecznością strategii.
5. Dane od 2026-11-01 są zarezerwowane dla protokołu forward_shadow; aplikacja przechowuje swoje dane
   live osobno i nie należy mieszać ich z wynikami tego protokołu.

## 6. Proponowane akapity (do redakcji)

* *Implementacja:* „Strategię wdrożono jako lokalną aplikację paper tradingową, która co godzinę pobiera
  publiczne dane Binance, oblicza cechy, wyznacza ranking zamrożonym modelem TCN i symuluje realizację
  portfela. Logika strategii nie została przepisana: aplikacja wywołuje te same moduły co badanie,
  przypięte sumami SHA-256, a różnice dotyczą wyłącznie zegara i źródła danych.”
* *Weryfikacja:* „Dla okresu styczeń–październik 2026 tensory wejściowe, sygnały, cele portfela i
  wszystkie kolumny księgi aplikacji są bitowo równe backtestowi; wyniki modelu liczone na CPU różnią się
  od zarchiwizowanych (GPU) o mniej niż 10⁻⁶ przy identycznym rankingu.”
* *Przyczynowość:* „Warstwa danych odmawia odczytu informacji późniejszej niż bieżący czas zegara
  (strażnik as-of), a cykl, który nie zdążył przed terminem, nie generuje transakcji.”

## 7. Materiał do rozdziału o projekcie i implementacji

**Architektura logiczna i fizyczna.** Logiczna: warstwy źródeł danych → akwizycja i magazyn → widok
rynku → cechy → model → sygnały/portfel → księga → rozliczenie produktu → trwałość → API → UI
(`ARCHITECTURE.md` §1–3). Fizyczna: jeden proces backendu (uvicorn + wątek harmonogramu), SQLite i
pliki Parquet na lokalnym dysku, frontend jako statyczna aplikacja za nginx lub Vite (§7).

**Modularność i abstrakcje.**

| Abstrakcja | Implementacje | Po co |
|---|---|---|
| `Clock` (`now`, `sleep_until`) | `SystemClock`, `ManualClock`, `ReplayClock` | ten sam orkiestrator w live, replayu i testach |
| `RankingModel` (kontrakt `[B,L,F] → [B]`) | `TorchRankingModel` + rejestr architektur (TCN, MLP, GRU) | wymienność modeli bez zmian strategii |
| `DirectoryMarketData` | archiwa ∪ magazyn live, opcjonalny strażnik as-of | jedno źródło dla kodu badawczego, niezależnie od pochodzenia danych |
| `BinanceClient` (wstrzykiwana sesja HTTP) | prawdziwa sesja `requests`, `FakeBinance` w testach | testy ponowień i limitów bez sieci |
| silniki strategii (`SignalEngine`, `PortfolioEngine`, `PaperBook`, `TrendEngine`) | stanowe opakowania funkcji badawczych | przetwarzanie przyrostowe godzina po godzinie z tym samym wynikiem co wsadowe |
| `Database` | tryb zapisu / tylko-do-odczytu | serwowanie baz replayu bez ryzyka zapisu |

**Zasady SOLID.** S — każdy moduł ma jedną odpowiedzialność (pobieranie ≠ magazyn ≠ cechy ≠ model ≠
księga ≠ API). O — nowa architektura modelu to rejestracja buildera, bez zmian w pipeline. L — każdy
zegar i każdy model spełniający kontrakt jest wymienny (testy wymienialności, testy na `ReplayClock`).
I — API strategii widzi tylko `score()`; frontend widzi tylko kopertę `{meta, data}`. D — orkiestrator
dostaje zegar, źródło danych, akwizycję i bazę z zewnątrz (wstrzykiwanie zależności), dzięki czemu
testy podstawiają rynek syntetyczny i zegar ręczny. Wzorce: adapter (układ tensora modelu, kod badawczy),
rejestr/fabryka (architektury), strategia (zegary), repozytorium (dostęp do SQLite), unit of work
(cykl = jedna transakcja), maszyna stanów (stany aplikacji), szablon cyklu (orkiestrator).

**Współdzielenie logiki backtest ↔ paper trading.** Aplikacja nie ma własnej wersji strategii: importuje
kod produkcyjny `crypto_quant` i `research.serving`, ten sam, którym liczony jest backtest. Silniki
przyrostowe, wołane godzina po godzinie, dają ten sam wynik co wsadowy przebieg `crypto_quant` tej samej
sesji (sygnały bitowo, księga z dokładnością 1e-12; P3–P4), a replay to dokładnie ten sam kod cyklu z innym zegarem.

**Trwałość stanu i obsługa awarii.** Jedna transakcja na cykl, deterministyczne klucze (idempotencja),
odtworzenie silników z bazy po wyjątku, wznowienie po restarcie bitowo równe pracy ciągłej, CATCH_UP bez
transakcji po terminie, przejście do ERROR po 3 kolejnych porażkach, blokada drugiego procesu zapisującego,
blokowanie zleceń bez ceny, zatrzymanie ryzyka. Każdy z tych mechanizmów ma test (`CAUSALITY_AND_REGRESSION_AUDIT.md` §5).

**Testowalność i weryfikacja.** Piramida: testy jednostkowe silników i klienta (bez sieci), integracyjne
(orkiestrator + SQLite + API na rynku syntetycznym), wymienialności modeli, zgodności na prawdziwych danych,
Vitest/RTL dla komponentów i Playwright w prawdziwym Chrome dla całej ścieżki UI ↔ API. Liczby: raport końcowy §14.

**Prezentacja wyników.** Wszystkie wartości pochodzą z API; brak wartości to „—”, nie 0; sesje replay i demo
są oznaczone w nagłówku; metryki zależne od długości próby (Sharpe, Sortino) pojawiają się dopiero po 30 dniach.

## 8. Słowniczek terminów użytych w UI i dokumentacji

| Termin | Znaczenie |
|---|---|
| rękaw A / B | sleeve A (TCN, godzinowy) i sleeve B (TREND, dzienny) |
| produkt | 0,669608·A + 0,330392·B na stałym kapitale referencyjnym |
| cykl / wiersz | jedna godzina `u`: decyzja i rozliczenie księgi |
| CATCH_UP | cykl wykonany po terminie, bez transakcji |
| zatrzymanie ryzyka | obsunięcie produktu poniżej −21,46 % → stan PAUSED |
| funding | płatności finansowania kontraktów perpetual, rozliczane zdarzeniowo |
