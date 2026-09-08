# decisions.md — Faza 0

Decyzje projektowe, które trzeba zamrozić przed napisaniem silnika. Każda sekcja ma
opcje, rekomendację z uzasadnieniem i pole **Decyzja** do wypełnienia. Rzeczy oznaczone
jako *parametr sweepu* i tak będziesz później skanować w Fazie 3 — tu ustalasz wartość
startową, nie ostateczną.

---

## 1. Strategia: predykcja → pozycja

**Kontekst.** Model daje jeden logit; po sigmoidzie masz `p = P(future_return > 0)` w horyzoncie `h`. Sekwencja wejściowa ma długość 168 (7 dni godzinowych). Trzeba zdefiniować, jak `p` staje się decyzją.

### 1a. Horyzont predykcji `h`

Musi być spójny z labelowaniem (`build_labels` liczy `future_return` na `shift(-h)`).

- **h = 1h** — bardzo trudny, blisko rzutu monetą, wysoki turnover (koszty zjadają wynik).
- **h = 24h** — więcej sygnału, mniej transakcji, sensowny kompromis.
- **h = 168h** — mocny sygnał, mało transakcji, ale mocne nakładanie się okien labeli.

> Rekomendacja: **h = 24h** jako podstawowy, reszta jako warianty w Fazie 3. Przy 1h koszty transakcyjne prawdopodobnie zabiją każdą przewagę.

**Decyzja (h):** 24h

### 1b. Mapowanie `p` → akcja (kup / sprzedaj / utrzymaj)

Praca wymaga trzech akcji, więc naturalne jest pasmo neutralne z dwoma progami:

- `p ≥ p_hi`  → **long** (wejdź / trzymaj long)
- `p ≤ p_lo`  → **flat** (zamknij / zostań poza rynkiem)
- `p_lo < p < p_hi` → **utrzymaj** obecną pozycję (brak zmiany)

Pasmo neutralne redukuje churn wokół `p ≈ 0.5`, co wprost obniża koszty.

> Rekomendacja: start `p_hi = 0.55`, `p_lo = 0.45`. To *parametry sweepu*.

**Decyzja (p_hi, p_lo):** (0.55, 0.45)

> **Faza 2 — doprecyzowanie i pomiar.** Granice pasma są **domknięte**: `p ≥ p_hi` → wejście,
> `p ≤ p_lo` → wyjście, pomiędzy → utrzymanie **poprzedniej pozycji** (histereza; egzekutor
> czyta `pos[i-1]`, a nie ostatnią intencję). Zmierzona wartość pasma na BTC: wyłączenie go
> (`p_lo = p_hi = 0.5`) podnosi turnover **111 → 1535** i zmienia wynik **+48,4 % → −79,3 %**
> przy praktycznie niezmienionej ekspozycji (0,706 → 0,711). Pasmo nie decyduje więc, ile
> czasu strategia siedzi w rynku, tylko jak często przewraca pozycję.
>
> **Progi stroi się na splicie walidacyjnym (2023), nie na testowym.** Przeglądanie siatki
> progów na teście i raportowanie najlepszego wyniku to wybór hiperparametru na zbiorze
> ewaluacyjnym: raportuje się wtedy maksimum z N zaszumionych losowań, a nie wartość
> oczekiwaną. Przy modelu bliskim rzutu monetą prawie cała rozpiętość między konfiguracjami
> to szum. CLI silnika ma `--test-end` właśnie po to, żeby dało się wyciąć sam 2023.
> Zaobserwowane wprost: `p_hi = 0.60` dało na teście ETH +291 %, a na walidacji BTC +2,4 % —
> **ostatnie miejsce z pięciu** sprawdzonych progów. Wynik główny pracy liczony jest na zamrożonych tu
> (0.55, 0.45), bo tylko te zostały wybrane **przed** zobaczeniem danych testowych.

### 1c. Kierunek

- **Long-only** (na rynku / w gotówce) — prostsze, brak kosztu pożyczki, uczciwe dla spota.
- **Long/short** — symetryczne, ale dochodzi koszt/logika shortu.

> Rekomendacja: **long-only** w rdzeniu, long/short jako wariant do dyskusji w pracy.

**Decyzja (kierunek):** long-only

### 1d. Sizing pozycji

- **Fixed 0/1** (all-in / all-out) — izoluje wartość samego sygnału, najczytelniejsze do oceny.
- **Skalowany pewnością** (`size ∝ p`) — płynniejszy, trudniejszy do interpretacji.
- **Volatility targeting** — zaawansowane, stabilizuje ryzyko, ale komplikuje wnioski.

> Rekomendacja: **fixed 0/1** w rdzeniu. Vol-targeting jako ewentualne rozszerzenie.

**Decyzja (sizing):** fixed 0/1

### 1e. Timing wykonania (kluczowe dla braku lookahead)

Decyzja liczona na zamknięciu świecy `t` **wyłącznie** z danych domkniętych do `t`;
realizacja na otwarciu `t+1`. Nigdy nie wchodź w pozycję na tej samej świecy, z której
liczysz sygnał.

> Rekomendacja: **sygnał na close(t), egzekucja na open(t+1)**. Zamroź to i trzymaj identycznie w backteście i w trybie live.

**Decyzja (timing):** **sygnał na close(t), egzekucja na open(t+1)**

> **Faza 2 — kształt egzekutora.** Pozycja na barze `i` pochodzi z `signals[i-1]`, jest
> obejmowana na `open(i)` i zarabia `open(i+1) / open(i) − 1`. Zwrot liczony jest od tej samej
> ceny, po której wchodzisz, więc nie ma ukrytego zysku z odcinka `close(i-1) → open(i)`,
> którego nikt nie zarobił.
>
> Konsekwencja: **ostatni bar danych jest niewykonywalny**, bo nie ma z czego policzyć jego
> zwrotu — zakres egzekucji kończy się na `n − 2`. Przesunięcie o jeden bar wykonuje
> **wyłącznie egzekutor**; żadna strategia go nie robi, więc żadna nie może go pominąć.
> To jest jedyne miejsce w silniku, które zna czas i pieniądze.

---

## 2. Model kosztów transakcyjnych

**Kontekst.** Dane pochodzą z globalnego Binance (data.binance.vision), więc realistyczny punkt odniesienia to bazowa stawka spot.

### 2a. Prowizja

- Bazowa stawka Binance spot dla zwykłych użytkowników: **0,10% na stronę** (maker = taker). Z BNB spada do 0,075%.
- Naliczasz od wartości transakcji przy **każdej zmianie pozycji** (turnover).

> Rekomendacja: **10 bps na stronę** (round-trip ~20 bps) jako domyślne. To *parametr sweepu* — w Fazie 3 przetestuj też wyższe wartości jako test odporności.

**Decyzja (prowizja):** **10 bps na stronę**

### 2b. Slippage

- **Pomiń w v1** i dodaj jako osobny parametr stresu, albo
- **Stały narzut** np. 5 bps na stronę na starcie.

> Rekomendacja: stały **5 bps** na stronę + uwzględnienie w sweepie kosztów. Prostsze niż modelowanie spreadu, wystarczające do wniosków.

**Decyzja (slippage):** stały **5 bps** na stronę + uwzględnienie w sweepie kosztów.

---

## 3. Miary wyników i ryzyka

**Kontekst.** Dane godzinowe → **8760 okresów rocznie** (24 × 365). Współczynnik anualizacji Sharpe'a = √8760 ≈ 93,6. Zakładasz stopę wolną od ryzyka `rf = 0` (zapisz to jako założenie). Metryki liczysz z krzywej kapitału (equity curve).

Minimalny zestaw:

- **Total return** i **CAGR**
- **Annualized volatility** (std zwrotów okresowych × √8760)
- **Sharpe** (mean/std × √8760, rf = 0)
- **Sortino** (jak Sharpe, ale downside deviation w mianowniku)
- **Max drawdown** i **Calmar** (CAGR / |maxDD|)
- **Win rate** i **profit factor** (suma zysków / suma strat)
- **Turnover**, **liczba transakcji**, **średni czas trzymania**
- **Exposure** (% czasu na rynku) — ważne przy long-only z pasmem neutralnym

> Decyzja do zamrożenia: zwroty do agregacji liczysz **prosto** (`equity_t / equity_{t-1} − 1`), nie logarytmicznie — max drawdown i tak wymaga ścieżki equity. Bądź konsekwentny.

> Notatka do Fazy 3 (Sharpe przy paśmie neutralnym): przy long-only z pasmem neutralnym dużo godzin będziesz **flat** (zwrot = 0). Anualizacja √8760 po godzinowych zwrotach z zerami zaniża zmienność i potrafi sztucznie podbić Sharpe. Do rozstrzygnięcia: liczysz metryki na zwrotach całej equity czy tylko okresów w rynku. Zanotowane, bo recenzent może to wyłapać.

**Decyzja (zestaw metryk + założenie rf):** zwroty do agregacji liczysz **prosto** (`equity_t / equity_{t-1} − 1`), nie logarytmicznie — max drawdown i tak wymaga ścieżki equity. Bądź konsekwentny.

> **Faza 2 — rozstrzygnięcie notatki o Sharpie.** Raportowane są **obie** liczby:
> `sharpe` po wszystkich barach zakresu (z zerami z okresów flat) oraz `sharpe_in_market`
> po barach z `pos > 0`. Zależność między nimi to `sharpe ≈ sharpe_in_market × √exposure`.
> **Do porównań z buy&hold używa się `sharpe`** — gotówka przy `rf = 0` jest częścią
> strategii, więc to ta liczba jest porównywalna; `sharpe_in_market` opisuje wyłącznie jakość
> okresów spędzonych w rynku i nie wolno go zestawiać z Sharpem strategii o pełnej ekspozycji.
>
> Przypadki nieoznaczone zwracają `null`, nie `NaN`/`inf`: brak transakcji → `win_rate`,
> `profit_factor`, `avg_holding_bars` puste; zerowa zmienność → `sharpe` puste; brak strat →
> `profit_factor` puste. `NaN` propagowałby się cicho przez porównania.
>
> `max_drawdown` liczony jest od szczytu obejmującego **kapitał początkowy**, więc obsunięcie
> w pierwszych barach nie znika. Okres do CAGR i anualizacji to liczba barów **faktycznie
> wykonanych**, a nie długość całego splitu — bary rozgrzewki nie wchodzą do żadnej metryki.

---

## 4. Baseliny do porównania

Wszystkie przechodzą przez **ten sam silnik**, ten sam model kosztów i te same metryki — inaczej porównanie jest nieuczciwe.

- **Buy & hold** (obowiązkowo) — kup na `t0`, trzymaj do końca, koszt wejścia raz. Główny benchmark.
- **SMA crossover** — long gdy fast > slow, flat gdy fast < slow. Start: fast = 24, slow = 168.
- **RSI threshold** — użyj istniejącej kolumny `rsi`; long przy wyjściu z wyprzedania (RSI < 30 rosnące), wyjście przy wykupieniu (RSI > 70). Start: 30 / 70.
- **(Opcjonalnie) sygnał losowy** dopasowany częstotliwością transakcji do strategii — test typu sanity check, czy przewaga nie bierze się z samego handlowania.

**Decyzja (lista baseline'ów + parametry):** buy&hold, SMA crossover (fast=24, slow=168), RSI threshold(30/70)

> **Faza 2 — doprecyzowanie RSI.** Zapis „long przy wyjściu z wyprzedania (RSI < 30 rosnące)"
> czytał się dwuznacznie: wejście na każdym barze poniżej 30, czy tylko na przecięciu?
> Zamrożone: **wejście na przecięciu progu w górę**, `rsi[t-1] < 30 ≤ rsi[t]` — jedno wejście
> na epizod wyprzedania. Wyjście przy `rsi[t] > 70`. Progi są **asymetryczne celowo**:
> 30 domyka przecięcie (wartość równa 30 liczy się jako wejście), 70 wymaga przekroczenia
> (wartość równa 70 to jeszcze nie wykupienie). Baseline czyta gotową kolumnę `rsi`
> z `data/labeled`, więc używa dokładnie tych samych średnich Wildera co pipeline Pythona —
> nie ma drugiej implementacji RSI, która mogłaby się rozjechać.

> **Faza 2 — wspólne okno wykonania.** Uczciwe porównanie wymaga nie tylko tego samego
> silnika, ale i **identycznych barów**. Każda strategia deklaruje `warmup_bars()`
> (LSTM 167, SMA(24/168) 167, RSI 1, buy&hold 0), runner bierze **maksimum** i od `max + 1`
> otwiera egzekucję dla wszystkich naraz. Bez tego buy&hold startowałby 7 dni wcześniej
> i wygrywał zakresem, nie jakością. Dla test splitu wypada to na barze 168 =
> `2024-01-08T00:00:00Z`, a `run` twardo odrzuca konfigurację, w której okno zaczyna się
> przed końcem rozgrzewki którejkolwiek strategii.
>
> Konsekwencja dla buy&hold, nieoczywista i łatwa do przeoczenia: **musi sygnalizować wejście
> na każdym barze**, nie tylko na pierwszym. Pojedynczy sygnał z bara 0 zostałby odczytany
> długo przed otwarciem wspólnego okna i strategia zostałaby trwale poza rynkiem, z wynikiem
> zerowym — czyli każda inna „pobiłaby" ją trywialnie. Powtarzanie sygnału jest darmowe,
> bo koszt nalicza się wyłącznie przy faktycznej zmianie pozycji.

---

## 5. Kontrakt artefaktu ONNX

**Kontekst.** Masz osobny model i scaler **per symbol** (BTC, ETH). Kontrakt to więc bundle na symbol: `{model.onnx, scaler.json, model_card.json}`.

### 5a. Wejście / wyjście

- Wejście: `float32` tensor kształtu `[1, 168, n_features]`, **oś batcha stała = 1** (dynamiczny batch łamie `tract` na zerowym stanie ukrytym — patrz Faza 1; jeśli potrzebujesz batcha dynamicznego → runtime `ort`).
- `n_features` = długość zamrożonej listy cech (patrz 5b).
- Wyjście: `[1]` **logit** (Twój model już robi `squeeze`). Sigmoid **nie** zapieczętowany w modelu — nakłada go Rust, tak jak w treningu.

**Decyzja (sigmoid w Ruście czy w eksporcie):** Rust

### 5b. Kolejność cech (zamrożona!)

To najczęstsze źródło cichego rozjazdu. Kolejność kolumn z `get_feature_columns()` jest **kontraktem** — Rust musi podać cechy w dokładnie tej kolejności.

- Zapisz listę do `scaler.json` razem ze scalerem.
- Dodaj **hash listy cech** do `model_card.json`; Rust weryfikuje go przy starcie.

**Decyzja (mechanizm wersjonowania cech):** feature_cols zapisana w scaler.json; features_hash = sha256(feature_cols) w model_card.json; serwujący (Rust/Python) liczy hash z listy, którą dostał, i porównuje przy starcie — rozjazd = hard fail, nie ciche złe wyniki. PIT jako twardy wymóg: cecha dla t wyłącznie z danych ≤ t.

> **Faza 2 — kontrakt kolejności działa teraz z obu stron.** `features_hash` pilnował dotąd
> wyłącznie bundla. Po stronie danych `MarketData` pamięta listę `feature_cols`, którą została
> wczytana, a strategia odrzuca rynek zbudowany z innej listy. Bez tego lista **tej samej
> długości w innej kolejności** przeszłaby bez wykrycia: `Scaler::apply` sprawdza wyłącznie
> szerokość wiersza, więc 21 wartości trafiłoby do 21 niewłaściwych wag, bez żadnego błędu.

### 5c. Pliki bundla

- `scaler.json`: `{ "feature_cols": [...], "mean": [...], "scale": [...] }` (z `StandardScaler.mean_` / `.scale_`).
- `model_card.json`: `symbol`, `seq_length`, `horizon`, `p_hi`, `p_lo`, daty okien train/val/test, hash cech, git commit, opset ONNX, wersje torch/onnx, data eksportu.
- Opset: ustaw np. **17+**; potwierdź, że wybrany runtime (`tract` / `ort`) wspiera operator LSTM z tym opsetem — to sprawdzasz w Fazie 1.

**Decyzja (opset + runtime):** opset 18, runtime tract (ort jako fallback dla dynamic batch / modeli nieeksportowalnych).

> **Potwierdzone empirycznie w Fazie 1.** Eksport: `torch.onnx.export(..., dynamo=True,
> external_data=False, opset_version=18)` **bez `dynamic_axes`** (stały batch = 1). Dynamiczny
> batch łamie `tract` na analizie kształtów zerowego stanu ukrytego (`MultiBroadcastTo` na
> `node_zeros`) — przy stałym ładuje się i liczy 1:1. `dynamo=True` wymaga pakietu `onnxscript`.
> Kanoniczny JSON dla `features_hash`: `serde_json::to_string` (Rust) daje identyczny ciąg co
> `json.dumps(separators=(",",":"), ensure_ascii=True)` (Python) — **dla nazw ASCII**;
> `verify_contract` w Ruście ma twardy guard odrzucający nazwy spoza ASCII.
> Realny kontrakt bundla: `parity_case.json` = `{raw_window, expected_logit, atol}`.

---

## 6. Struktura repo

> Rekomendacja: **monorepo**, organizowany **po komponentach/roli, nie po języku** — nazwa katalogu koduje intencję, a język jest szczegółem implementacyjnym w środku komponentu.

```
repo/
  contracts/                  # proto gRPC + schematy JSON (feature matrix, model card) — źródło prawdy
  research/                   # (Python) dane, cechy, modele, trening, eksport ONNX
  engine/                     # (Rust) backtest + inferencja — data plane
    src/
    tests/                    # w tym parity test (Faza 1)
  control-plane/              # (Kotlin) API, orkiestracja, dashboard
  sentiment/                  # (Python) pipeline Tavily → LLM jako źródło cech
  inference/                  # (Python) backend fallback (TFT, live)
  data/                       # dane pipeline'u (nie ML), współdzielone między komponentami
    raw/  processed/  labeled/
    features/                 # parquet z cechami (kontrakt feature matrix)
  artifacts/                  # wytwory ML, współdzielone między komponentami
    models/  scalers/         # checkpointy .pt + StandardScaler .joblib (trening)
    bundles/
      BTCUSDT/                # {model.onnx, scaler.json, model_card.json} — serving
      ETHUSDT/
    predictions/  reports/
    sentiment_cache/          # wyniki LLM keyed po (asset, timestamp)
    backtests/                # wyniki, equity curves (Faza 2+)
  deploy/                     # docker-compose, CI, observability (Faza 7)
  docs/
    decisions.md              # ten plik
    architecture.md
  README.md
```

**Decyzja (mono/multi-repo + ewentualne odstępstwa od drzewa):** monorepo

Każdy komponent trzyma własny build (`engine/Cargo.toml`, `research/pyproject.toml`,
`control-plane/build.gradle`), więc toolchainy są dalej odseparowane — komponentowe nazwy
zmieniają tylko semantykę, nie izolację. Korzeń per-język (`rust/`, `python/`) rozważ tylko,
gdyby urósł do *wielu* crateów Rusta pod jednym workspace'em Cargo lub wielu pakietów Pythona
pod wspólnym CI; przy tej skali wygrywa organizacja po komponentach.

---

## 7. Model zoo i rejestr

**Kontekst.** Twoja pętla treningu (`train_model`) już przyjmuje `nn.Module`, więc podmiana architektury nie rusza `dataset.py` ani `evaluate.py` — pod warunkiem trzymania kontraktu `[B,T,F] → logit`.

- **Architektury do przetestowania.** LSTM (masz) + które z: CNN-LSTM, Transformer encoder, TFT.
- **Mechanizm przełączania.** `build_model(name, config)` + config, zamiast edycji `train_lstm.py`.
- **Zgodność z kontraktem jednego wejścia.** LSTM / CNN-LSTM / Transformer — tak. TFT — nie (static / known-future / observed-past), więc idzie przez `Python service`.

> Rekomendacja: rejestr + config. Kolejność: LSTM → CNN-LSTM (najprostsze rozszerzenie) → Transformer → TFT (osobny przypadek).

**Decyzja (lista architektur + mechanizm rejestru):** rejestr build_model(name, config) (tani, bo train_model już bierze nn.Module); kolejność LSTM → CNN-LSTM → Transformer → TFT; TFT tylko jeśli czas pozwoli.

---

## 8. Kontrakt feature matrix

**Kontekst.** Pierwszy z trzech kontraktów. Każde źródło cech dokłada kolumny i nic poza tym.

- **Schema.** Zamrożona lista kolumn + kolejność + typy (spójna z sekcją 5b).
- **Wersjonowanie.** Hash schematu w `model_card.json`, sprawdzany przy starcie serwującego.
- **Polityka point-in-time.** Twardy wymóg: wartość cechy dla *t* używa wyłącznie danych `≤ t`.

**Decyzja (schema + wersjonowanie + reguła PIT):** jak w 5b (feature_cols w scaler.json + features_hash = sha256(feature_cols) w model_card.json; weryfikacja przy starcie = hard fail). Dodatkowo: **wszystkie cechy jako `float32`** — typ zamrożony, żeby uniknąć cichego rozjazdu float32/float64 Python↔Rust. PIT jako twardy wymóg: cecha dla t wyłącznie z danych ≤ t.

> **Faza 2 — stan faktyczny danych, zmierzony na `data/labeled/BTCUSDT-1h.parquet`
> (61 113 wierszy, 39 kolumn, `2019-01-08` → `2025-12-30`).** Dwa ustalenia, które trzeba
> opisać w pracy, bo zmieniają interpretację wyników:
>
> - **`is_missing_candle` jest martwą cechą.** Kolumna ma wartość `False` we **wszystkich**
>   61 113 wierszach, a scaler przypisuje jej `mean = 0`, `scale = 1`, więc model dostaje na
>   tym wejściu stałe `0.0`. LSTM jest efektywnie modelem na **20 cechach, nie 21**.
>   Przyczyna: `preprocessor.py` tworzy 59 świec syntetycznych i oznacza je flagą, ale
>   `enrich_technical_indicators` kończy na `dropna()`, a `add_taker_buy_ratio` produkuje
>   `NaN` przy `quote_volume == 0` — czyli dokładnie na tych świecach. Flaga jakości danych
>   kasuje wiersze, które miała opisywać. Naprawa wymaga przebudowy pipeline'u cech
>   i retreningu obu modeli, więc **poza Fazą 2**; do rozdziału o ograniczeniach.
>
> - **Index nie jest siatką co 1 h.** Te same 59 skasowanych wierszy zostawiły **21 luk**
>   (od 2 h do 11 h), wszystkie przed 2024; w test splicie luk nie ma. Walidacja stałego kroku
>   godzinowego odrzucałaby więc prawdziwy plik przy ładowaniu. Silnik waliduje wyłącznie
>   **ścisłą monotoniczność** timestampów i raportuje `n_time_gaps` w każdym raporcie, żeby
>   przeskok przez nieciągłość danych nie był cichy.
>
> Konsekwencja praktyczna: reguła „nie otwieraj pozycji na świecy syntetycznej" jest w tym
> zbiorze **nieosiągalna** i została z silnika wycięta — nie ma wierszy, na których mogłaby
> zadziałać.

---

## 9. Sentyment jako cecha (opcjonalnie)

**Kontekst.** LLM zasilany wyszukiwaniem (Tavily) zwraca skalar `llm_up_prob ∈ [0,1]` na znacznik czasu → kolejna kolumna feature matrix. To **cecha, nie model**.

- **Czy wchodzi w zakres.** Propozycja prowadzącego, ale opcjonalna — zdecyduj świadomie.
- **Offline vs live.** Offline cache do backtestu (Rust czyta gotową kolumnę); live przez `Python service` do paper tradingu.
- **Ziarno czasowe.** Co ile liczysz (godzinowo / dziennie) — koszt LLM rośnie z częstotliwością.
- **Wyjście LLM.** Pojedynczy skalar czy kilka (up_prob + intensywność + liczba źródeł).
- **Point-in-time (krytyczne).** Backtest: korpus newsów z `published_at` + filtr `≤ t`; live search **nie** nadaje się do historii. Plus prompt ograniczający LLM do dostarczonych fragmentów (i tak nie usunie wiedzy parametrycznej o przyszłości).
- **Cache / reprodukowalność.** Klucz cache zawiera wersję promptu i modelu LLM.

> Rekomendacja: osobny, wyraźnie zastrzeżony eksperyment; najczystszy w ścieżce live/forward. Do głównego backtestu tylko z timestampowanym korpusem.

**Decyzja (zakres + ziarno + PIT + cache):** poza rdzeniem pracy; opcjonalny eksperyment w ścieżce live/forward po Fazie 3; ziarno dzienne; pojedynczy skalar llm_up_prob; cache keyed (asset, day, prompt_ver, model_ver). Do głównego backtestu nie wchodzi bez timestampowanego korpusu.

---

## 10. Backend inferencji

**Kontekst.** Dwa backendy za tym samym kontraktem sygnału.

- **Reguła routingu.** Modele eksportowalne → `Rust + ONNX`; nieeksportowalne (TFT) + live sentiment → `Python service`.
- **Wybór backendu.** Pole `backend` w configu runu.
- **Protokół.** Oba za tym samym interfejsem gRPC (od Fazy 4), więc control plane nie widzi różnicy.

**Decyzja (reguła routingu + sposób wyboru):** eksportowalne → Rust+ONNX, nieeksportowalne/live → Python service, wybór przez pole backend w configu. (Realne dopiero w Fazie 4.)

---

## Checklist wyjścia z Fazy 0 ✅

- [x] Wszystkie pola **Decyzja** wypełnione.
- [x] Repo ma strukturę komponentową (`research/`, `engine/`, `data/`, `artifacts/`; `contracts/`, `control-plane/`, `sentiment/`, `inference/`, `deploy/` dochodzą w kolejnych fazach).
- [x] Trzy kontrakty (feature matrix / model I/O / signal) spisane.
- [x] `feature_cols` / schema feature matrix zamrożone i zahashowane — `features_hash` weryfikowany przy starcie w Ruście (hard fail), zgodność Python↔Rust potwierdzona empirycznie.
- [x] Reguła point-in-time zapisana jako twardy wymóg.
- [x] Reguła routingu backendu (Rust vs Python service) ustalona.
- [x] Sentyment: poza rdzeniem pracy; polityka point-in-time + cache opisana (sekcja 9).
- [x] Zapisane założenia: timing egzekucji, `rf = 0`, prosty vs log return do metryk, cechy `float32`, nazwy cech ASCII-only.

## Do rozstrzygnięcia w Fazie 2/3 (nie blokuje)

- [x] **Sharpe przy paśmie neutralnym** — rozstrzygnięte: raportowane są obie liczby,
  a porównywalna z buy&hold jest `sharpe` (sekcja 3).
- [x] **Ceny do egzekucji** — `data/labeled` zawiera pełne OHLCV. `NON_FEATURE_COLS`
  (`dataset.py`) filtruje wyłącznie *wybór cech*, a `build_labels` zapisuje całą ramkę,
  więc jeden `read_parquet` daje ceny, cechy i etykiety naraz — bez joinu po timestampie.
- [x] **Zakres backtestu** — odtworzone: **slice najpierw, okna potem**, tak jak
  `create_datasets_for_symbol`. Test split = `index ≥ 2024-01-01` (17 520 barów), pierwsza
  egzekucja na barze 168 = `2024-01-08T00:00:00Z`, ostatnia na `n − 2` =
  `2025-12-30T22:00:00Z` (17 351 barów wykonanych). Ceną zgodności z Pythonem jest utrata
  pierwszych 7 dni 2024 — okna nie mogą przechodzić przez granicę 2023/2024, bo liczyłyby się
  częściowo na danych walidacyjnych. Do opisania w pracy.
  Zgodność zweryfikowana niezależną implementacją buy&hold w numpy
  (`research/scripts/crosscheck_backtest.py`): rozbieżność `1e-14` na całej krzywej equity.
- [ ] **Proweniencja w `model_card`** — git commit, wersje torch/onnx, timestamp, `p_hi`/`p_lo`,
  daty splitów. Zaległość z Fazy 1, **nadal otwarta**. `write_model_card` zapisuje dziś tylko
  `symbol, seq_length, horizon, arch, feature_cols, features_hash, opset`. Do czasu naprawy
  progi i zakres okna trafiają do `config` w raporcie backtestu, a `features_hash` w tym samym
  raporcie wiąże wynik z konkretnym bundlem.

## Otwarte po Fazie 2 (wejście w Fazę 3)

- **Sweep `p_hi`/`p_lo` na splicie walidacyjnym** — procedura opisana w sekcji 1b, narzędzie
  gotowe (`--test-start 2023-01-01 --test-end 2024-01-01`), automatyzacji brak.
  Kryterium wyboru musi mieć **filtr minimalnej liczby transakcji lub ekspozycji**: przy
  `p_hi = 0.65` na BTC walidacja pokazuje Sharpe 1,712 przy ekspozycji 0,010 i **dwóch**
  transakcjach, czyli wybrałaby dwa szczęśliwe wejścia.
- **Split walidacyjny nie jest dziewiczy** — `train_lstm.py` używa go do early stoppingu.
  Do wyboru progów decyzyjnych to nadal nieporównanie lepsze niż test (inna wielkość), ale
  uczciwie jest to odnotować w pracy, zamiast czekać, aż zauważy recenzent.
- **Brak purge/embargo między splitami** — przy `h = 24` etykiety ostatnich 24 barów walidacji
  „widzą" ceny z testu. Backtestu to nie dotyczy (nie czyta `target` ani `future_return` —
  te kolumny nie są nawet wczytywane do pamięci), ale dotyczy early stoppingu. Jedno zdanie
  do pracy, nie zmiana kodu.

---

## Faza 3 — metodyka ewaluacji (zamrożona 2026-08-14, przed pierwszym przebiegiem)

**Wynik główny pracy to walk-forward.** Wynik Fazy 2 (BTC +48,4 %, ETH +82,6 % na jednym
oknie 2024-01-08 → 2025-12-30) wchodzi do rozdziału ewaluacyjnego jako punkt odniesienia
„jeden model, jedno okno", nie jako liczba nagłówkowa. Decyzja zapada **przed** uruchomieniem
walk-forwardu, żeby zamknąć drogę powrotu do korzystniejszej liczby.

### Schemat okien

Rolling z **ustaloną** długością treningu: train 36 mies. / val 6 mies. / test 6 mies.,
krok 6 mies., okna testowe **nienakładające się**. Expanding odrzucony: okno 6 miałoby dwa
razy większy zbiór treningowy niż okno 1 i różnicy nie dałoby się przypisać ani reżimowi,
ani rozmiarowi danych.

Reguła dopuszczenia: cały zakres `train` musi mieścić się w danych. Dane zaczynają się
2019-01-08, więc okno o teście 2022 H2 (wymagałoby treningu od 2019-01-01) jest **odrzucane
przez generator**, a nie naciągane o 7 dni. Zostaje 6 okien:

| # | `window_id` | train | val | test |
|---|---|---|---|---|
| 1 | `w1_2023H1` | 2019-07-01 → 2022-07-01 | 2022-07-01 → 2023-01-01 | 2023-01-01 → 2023-07-01 |
| 2 | `w2_2023H2` | 2020-01-01 → 2023-01-01 | 2023-01-01 → 2023-07-01 | 2023-07-01 → 2024-01-01 |
| 3 | `w3_2024H1` | 2020-07-01 → 2023-07-01 | 2023-07-01 → 2024-01-01 | 2024-01-01 → 2024-07-01 |
| 4 | `w4_2024H2` | 2021-01-01 → 2024-01-01 | 2024-01-01 → 2024-07-01 | 2024-07-01 → 2025-01-01 |
| 5 | `w5_2025H1` | 2021-07-01 → 2024-07-01 | 2024-07-01 → 2025-01-01 | 2025-01-01 → 2025-07-01 |
| 6 | `w6_2025H2` | 2022-01-01 → 2025-01-01 | 2025-01-01 → 2025-07-01 | 2025-07-01 → 2026-01-01 |

Granice półotwarte. Okno 6 kończy się faktycznie na `2025-12-30 23:00` (koniec danych) —
cięcie półotwarte zwraca po prostu mniej barów.

### Embargo

Przy `h = 24` etykieta bara `t` to `log(close[t+24] / close[t])`, więc etykiety ostatnich
24 barów każdego splitu zaglądają do splitu następnego. **24 bary ucinane z końca `train`
i z końca `val`.** Dotyczy wyłącznie strony treningowej — silnik nie czyta `target` ani
`future_return`.

### Trzy konsekwencje do opisania w pracy

1. **Każde okno testowe traci pierwsze 7 dni** na rozgrzewkę (168 barów; `max(warmup)` to
   SMA(168)). Przez 6 okien to 42 dni wobec 7 dni w Fazie 2 — walk-forward pokrywa 2024–25
   **rzadziej** niż pojedynczy przebieg Fazy 2.
2. **Okna 1–2 testują na 2023**, czyli na splicie walidacyjnym modelu z Fazy 2. Pod
   walk-forwardem bez znaczenia (każde okno ma własny model), ale zestawianie tych liczb
   z czymkolwiek z Fazy 2 byłoby błędem.
3. **Wyniki po oknach nie są niezależne.** BTC i ETH są skorelowane, a sąsiednie okna dzielą
   30 z 36 miesięcy treningu. Efektywne N to raczej 4–5 niż 12. Raportowana jest surowa tabela
   per okno i mediana — **nie** przedziały ufności ani testy istotności liczone jak przy N = 12.

### Wybór progów

Każde okno ma własną walidację, więc procedura „wybierz progi na val okna *k*, zastosuj na
test okna *k*" jest wykonalna i uczciwa. Raportowane **oba** warianty: główny na zamrożonych
globalnie (0,55 / 0,45), poboczny na progach wybieranych per okno. Zgodność obu jest sama
w sobie wynikiem — oznaczałaby, że progi nie niosą sygnału.

Skrypt selekcji progów czyta **wyłącznie** raporty z okien walidacyjnych. Powierzchnię sweepu
na teście wolno pokazywać, nie wolno z niej wybierać.

### Filtr istotności

Konfiguracja dopuszczalna, gdy `n_trades >= 10` **i** `exposure >= 0,05`. Próg 10: przy
10 transakcjach i win rate ~0,55 błąd standardowy win rate to ~0,16 — niżej nie ma czego
mierzyć. **Odrzucenie jest oznaczane (`admissible: false`), nie ciche** — dzięki temu widać,
że `p_hi = 0.65` na walidacji BTC dał Sharpe 1,712 przy ekspozycji 0,010 i dwóch transakcjach.

### Kryterium reżimu

Bloki miesięczne, nienakładające się. `r_m` = zwrot bloku z `close`, `σ` = odchylenie
standardowe `{r_m}` **po całym zakresie 2019–2025** (jedno etykietowanie na całą pracę).
`r_m > +σ` → hossa, `r_m < −σ` → bessa, inaczej konsolidacja. Zero magicznych stałych —
próg pochodzi z rozkładu próby.

Etykietowanie jest **post-hoc opisowe**: blok zna swój koniec, więc etykieta nie jest sygnałem
i nie może nim zostać. Droga jednokierunkowa — reżim nie dotyka decyzji strategii, wyboru
progów ani doboru okien.

Per reżim liczone: `n_bars`, zwrot anualizowany, zmienność, Sharpe, ekspozycja — oraz to samo
dla buy&hold, bo raportowana jest **różnica LSTM − buy&hold**; to ona odróżnia „efekt reżimu"
od „edge'u modelu". Świadomie **nieliczone** per reżim: `max_drawdown`, `cagr`, `calmar` —
na nieciągłym zbiorze barów nie mają sensu.

---

## Eksperymenty diagnostyczne po Fazie 3 (zadeklarowane 2026-08-22, przed uruchomieniem)

**Powód.** Analiza logów treningu z 14 przebiegów wykazała jednolity wzorzec: najlepsza strata
walidacyjna wypada **zawsze na epoce 1**, a `best_val` mieści się w 0,696–0,723, czyli nigdy
poniżej `ln 2 = 0,6931`. Strata treningowa spada w tym czasie z 0,68 do 0,27–0,43, a walidacyjna
rośnie do 0,82–1,60. Model ma nadmiar pojemności (55–59 tys. parametrów na ~26 tys. próbek,
2,2 parametru na próbkę), zapamiętuje zbiór treningowy i nie wynosi z niego nic przenoszalnego.
Praktyczny skutek: **każdy wyeksportowany model to sieć po jednym przejściu przez dane.**

Testowane są dwie hipotezy konkurencyjne wobec „dane nie niosą sygnału":

### E1 — problem optymalizacji, nie danych

`--learning-rate 1e-4 --patience 20` zamiast zamrożonych `1e-3` i `10`. Reszta bez zmian.

**Kryterium rozstrzygające, ustalone przed przebiegiem:** hipoteza zyskuje wsparcie tylko wtedy,
gdy najlepsza epoka przesunie się poza pierwszą **i** `best_val` zejdzie poniżej `ln 2`.
Samo wydłużenie treningu albo ładniejszy wykres straty niczego nie dowodzą.

### E2 — problem stosunku sygnału do szumu w etykiecie

`--threshold 0.01`: pozytywna jest tylko świeca, po której zwrot logarytmiczny w horyzoncie
24 h przekracza 1 %. Zamrożone `0.0` czyni pozytywną każdą, nawet o ułamek procenta.

**Zmiana klasy bazowej i jej konsekwencja.** Próg 1 % przesuwa udział klasy pozytywnej z 0,525
na **0,321 (BTC)** i **0,367 (ETH)**. Właściwym poziomem odniesienia przestaje być `ln 2`,
a staje się entropia klasy bazowej:

| wariant | base rate | H(p) | accuracy przy stałym zgadywaniu |
|---|---|---|---|
| zamrożony | 0,525 | 0,692 | 0,525 |
| próg 1 % — BTC | 0,321 | **0,627** | 0,679 |
| próg 1 % — ETH | 0,367 | **0,658** | 0,633 |

Strata walidacyjna 0,64 na BTC byłaby więc **gorsza** od stałego zgadywania, mimo że leży poniżej
`ln 2`. Accuracy przestaje być informatywna — model przewidujący zawsze zero osiąga 0,679.
Kryterium: `best_val` poniżej H(p) **dla właściwego symbolu**, nie poniżej `ln 2`.

Dodatkowo `BCEWithLogitsLoss` działa tu bez `pos_weight`, więc przechył ku klasie większościowej
jest oczekiwany i sam w sobie nie jest wynikiem.

### Zobowiązanie sprawozdawcze

**Oba eksperymenty trafiają do pracy niezależnie od wyniku**, razem z wariantem profilu wolumenu
z 2026-08-21. Deklaracja zapada przed uruchomieniem, bo trzy podejścia do tych samych sześciu
okien testowych bez takiego zobowiązania przestają być testem out-of-sample, a stają się
sweepem po zbiorze testowym rozłożonym w czasie.

Progi decyzyjne pozostają zamrożone na (0,55 / 0,45). Jeżeli przy progu etykiety 1 % ekspozycja
załamie się poniżej filtru dopuszczalności, **to jest wynik**, a nie powód do strojenia progów.

### Czego te eksperymenty nie rozstrzygną

Każdy wariant przebiega z jednym ziarnem, a przy różnej liczbie wejść inicjalizacja i tak się
różni. Przy rozrzucie wyników między oknami rzędu ±40 p.p. znaczna część różnic to szum
treningowy. Wniosek „E1/E2 pomaga" wymagałby kilku ziaren na wariant; wniosek „nie pomaga"
jest przy tym projekcie znacznie lepiej uzasadniony niż odwrotny.

---

## E3 — cechy order flow (zadeklarowane 2026-08-30, przed uruchomieniem)

**Przesłanka.** Literatura mikrostruktury wskazuje nierównowagę przepływu zleceń (order flow
imbalance) jako najbardziej odporny predyktor zwrotów w krótkim horyzoncie, a krypto raportuje
stronę agresora wprost zamiast estymować ją regułą tickową. Archiwa aggTrades zawierają
`is_buyer_maker` od początku projektu, ale pipeline profilu wolumenu używał wyłącznie ceny
i wolumenu — kierunek przepływu był odrzucany.

**Weryfikacja poprawności ekstrakcji.** Agregacja `is_buyer_maker` odtwarza `taker_buy_base_vol`
z klines Binance'a z maksymalną różnicą względną **2,2e-16** na 720 godzinach (czerwiec 2023),
przy tej samej zgodności wolumenu całkowitego. Semantyka agresora jest potwierdzona danymi,
nie założona.

**Siedem cech**, liczonych z pięciominutowych kubełków, wyłącznie z transakcji wewnątrz bara:
`of_ofi_1h`, `of_ofi_6h`, `of_ofi_24h`, `of_ofi_last5m`, `of_ofi_asymmetry`,
`of_intensity`, `of_size_ratio`.

**Konfiguracja:** `HORIZON = 1`, `SEQUENCE_LENGTH = 168`, `lr = 1e-4`, `patience = 20`.
Horyzont godzinny, bo tylko tam zmierzono jakikolwiek sygnał; sekwencja zamrożona, bo jej
długość okazała się bez znaczenia.

**Punkty odniesienia, ustalone przed przebiegiem** (12 przebiegów walk-forward każdy):

| model | zestaw cech | przewaga nad H(p) | t |
|---|---|---|---|
| LSTM | baseline (21) | +0,00040 | +0,42 |
| gradient boosting | baseline (21) | +0,00403 | +4,76 |
| random forest | baseline (21) | +0,00381 | +4,30 |

**Kryterium.** Cechy order flow uznaję za pomocne tylko wtedy, gdy przewaga LSTM przekroczy
`+0,00040` o więcej niż szerokość przedziału ufności odniesienia (±0,00184), czyli osiągnie
co najmniej **+0,0022**. Sama poprawa mediany albo lepszy wynik handlowy nie wystarczą —
przy ekspozycji bliskiej jedności widzieliśmy już zwrot 26 % bez żadnej przewagi predykcyjnej.

**Dodatkowo, poza pytaniem głównym:** ten sam zestaw cech oceniony drzewami, bo drzewa okazały
się instrumentem czulszym (`+0,00403` wobec `+0,00040`). Jeśli order flow niesie sygnał,
zobaczą go pierwsze.

**Zobowiązanie sprawozdawcze.** Wynik trafia do pracy niezależnie od znaku, razem z wariantem
profilu wolumenu, eksperymentami E1/E2, horyzontami 1/12/24, długościami sekwencji 1/168
i próbkowaniem 5-minutowym. To jedenaste podejście do tych samych sześciu okien testowych,
więc w rozdziale wynikowym należy podać poprawkę na wielokrotne porównania.

---

## Migracja opcyjna — ustalenia pomiarowe (2026-09-06, przed implementacją)

### 1. Semantyka godziny w Binance EOHSummary — ROZSTRZYGNIĘTE POMIAREM

Kolumna `underlying` w EOHSummary zawiera **symbol** bazowy (`BTCUSDT`), nie cenę, więc
wyrównanie czasowe ustalono **parytetem kupna-sprzedaży**: `S ≈ C − P + K` z mark price
kontraktów o TTE 1–20 dni, mediana po łańcuchu.

Wynik na 96 godzinach:

| porównanie | mediana \|błędu względnego\| |
|---|---|
| `implied_spot(h)` vs `open(h)` | 19,6 bps |
| **`implied_spot(h)` vs `close(h)`** | **2,0 bps** |
| `implied_spot(h)` vs `open(h+1)` | 2,0 bps |

**Zamrożone reguły:**

- `EOHSummary hour=h` to **migawka z końca godziny h**, nie z jej początku.
- Parujemy ją z barem spot o `open_time = h`, którego `close` przypada na koniec tej samej
  godziny.
- Sygnał powstaje na `close` tego bara — identycznie jak w ścieżce kierunkowej.
- **Nie wprowadzamy żadnego dodatkowego przesunięcia.** Egzekucja opcji następuje po
  kwotowaniach z tej samej migawki.

Uzasadnienie: dziesięciokrotna różnica błędu (2,0 vs 19,6 bps) jednoznacznie wskazuje koniec
godziny. Wariant `open(h+1)` daje identyczny wynik, bo to ten sam moment w czasie.

### 2. Rozdzielenie pojęć kosztu — korekta wcześniejszego zapisu

Wcześniejszy zapis „model musi bić rynek o 1,44 % zmienności" **był błędny** — zlepiał spread
wyrażony w procentach premii z błędem prognozy zmienności. Obowiązują trzy rozłączne pojęcia:

| nazwa | definicja | rząd wielkości (ATM, 8–37 d) |
|---|---|---|
| `spread_pct_of_premium` | `(ask − bid) / mid` straddle'a | 2,6–3,5 % |
| `straddle_premium_pct_of_underlying` | `mid / S` | 5,2–9,7 % |
| `entry_spread_cost_pct_of_underlying` | `(ask − mid) / S` | **7,6–11,7 bps** |

Realnym kosztem wejścia jest **trzeci wiersz**, wyrażony w cenie bazowej.

**Zakaz nazewniczy:** `straddle_premium / spot` **nie jest** „expected move". To rynkowy próg
opłacalności. W kodzie i dokumentacji: `straddle_cost_pct` albo `market_move_hurdle`.

### 3. Uniwersum terminów dla MVP — TYMCZASOWE

`MVP maturity universe: TTE 8–37 dni`. **Nie jest to jeszcze twarde założenie strategii** —
konkretny horyzont wybierany po eksperymentach z podziałem na przedziały i teście oracle.

### 4. Ograniczenie próby Binance — BLOKADA METODYCZNA

Okno 2023-05-18 → 2023-10-23 (147 dni) daje **20 wygasań tygodniowych, 6 miesięcznych**.
Wejścia godzinowe na ten sam termin są niemal identyczne, więc `n` liczone po godzinach jest
zawyżone o rząd wielkości.

W tym oknie BTC wzrósł o **24 %** (sam październik +25,7 %), przez co „kupuj zawsze straddle"
wychodzi dodatnio w 73 % przypadków dla terminów 30–37 dni — **sprzecznie z premią za ryzyko
zmienności**. To artefakt okresu, nie własność rynku.

**Konsekwencja:** dane Binance służą wyłącznie do **kalibracji spreadu i weryfikacji
architektury**. Materiałem do wniosków statystycznych musi być Deribit, ze spreadem przyjętym
z kalibracji Binance.

*(Korekta 2026-09-07. Pierwotny zapis brzmiał „Deribit (2021+, ~260 wygasań tygodniowych)".
Zakres 2021+ opisywał **istnienie** danych u dostawcy, a nie zakres **dostępny w ramach
subskrypcji**, którą realnie moglibyśmy kupić. Liczba ~260 wygasań tygodniowych była
ekstrapolacją, nie policzonym effective sample size. Rozróżnienie i zmierzony zasięg —
patrz sekcja „Zakres historii dostępny w ramach subskrypcji Tardis" na końcu dokumentu.
Werdykty forecastingowe pozostają bez zmian.)*

---

## Faza 1 — target zmienności: WYNIK PIERWOTNY (2026-09-06)

**Primary DoD: FAILED.**

Kryterium ustalone przed przebiegiem: „model bije persystencję `RV(t−h,t)` i EWMA na
walidacji". Wynik na 12 oknach walidacyjnych (BTC + ETH, h = 336 barów = 14 dni):

| model | MAE | RMSE | Spearman | QLIKE | bias |
|---|---|---|---|---|---|
| persystencja | 0,0296 | 0,0387 | 0,185 | −3,279 | +0,001 |
| **EWMA** | **0,0271** | **0,0348** | 0,213 | −3,326 | +0,001 |
| gbm(log RV) | 0,0316 | 0,0410 | 0,238 | −3,350 | +0,010 |
| gbm + past_rv | 0,0324 | 0,0427 | 0,243 | −3,342 | +0,011 |

- GBM **nie pobił** persystencji ani EWMA pod względem MAE/RMSE.
- **EWMA wygrywa 12/12 okien**, poprawa MAE o 8,5 % wobec persystencji.
- GBM bije persystencję w 3/12 okien; MAE gorsze o 10–13 %.

**Konsekwencja:** na tym etapie nie ma podstaw, żeby trenować droższy LSTM wyłącznie w celu
poprawy punktowej prognozy RV.

**Kryterium sukcesu NIE jest zmieniane po zobaczeniu wyników.** Lepszy Spearman GBM
(0,238–0,243 wobec 0,213 EWMA) zostaje odnotowany jako **nowa hipoteza eksploracyjna**,
testowana osobno, a nie jako przedefiniowanie DoD Fazy 1.

### Eksperyment RV — ZAMKNIĘTY (2026-09-06)

**Werdykt:**

- `RV point forecast hypothesis: REJECTED` — GBM nie pobił persystencji ani EWMA
  pod względem MAE/RMSE; EWMA wygrywa 12/12 okien.
- `RV ranking hypothesis for hold-to-expiry straddle: REJECTED` — górny decyl przewidywanej
  RV ma **mniejszy** `|terminal_return_14d|` niż średnia (lift −14,1 % dla GBM,
  −33,4 % dla EWMA, −41,4 % dla persystencji).
- `RV ranking itself: SUPPORTED` — model stabilnie rankuje przyszłą realized volatility:
  9/9 monotonicznych przejść między decylami, top-decyl lift +9,5 %, dodatni lift w **11/12**
  par okno-symbol. Ta informacja **nie przekłada się** na `|terminal_return|`.

**Diagnoza biasu (eksperyment 1).** `bias = mean(predicted − actual)`; GBM przeszacowuje
(+0,010). Przyczyną **nie jest** nierówność Jensena — ta działałaby w przeciwną stronę.
Przyczyną jest **dryf reżimu**: bias wynosi +0,022 w oknie w1_2023H1 i zanika monotonicznie
do −0,005 w w6_2025H2. Model uczy się poziomu z rozkładu treningowego (2020–2022, wysoka
zmienność) i nie potrafi go przenieść; persystencja i EWMA są adaptacyjne, więc poziom śledzą
automatycznie. Kalibracja skalarna dopasowana na wewnętrznej części train (mnożnik 0,9155)
redukuje bias o ⅓, ale nie usuwa go — stała nie śledzi dryfu.

**Interpretacja mechaniczna:** RV mierzy **długość ścieżki**, `|terminal_return|` mierzy
**przemieszczenie**. Straddle trzymany do wygaśnięcia płaci za przemieszczenie. Okresy wysokiej
RV to często ruchy w obie strony, które się znoszą — stąd ujemny lift.

**Zastrzeżenie o niezależności:** przy `h = 336` i walidacji ~4 380 barów efektywna liczba
niezależnych okresów to ~13 na okno. Tabele decylowe oparte na tysiącach wierszy opisują
~15,7 niezależnych okresów łącznie. Wniosek o rankingu RV jest mocny (11/12 okien);
wniosek o `|terminal_return|` słabszy statystycznie, choć spójny co do znaku we wszystkich
trzech modelach.

---

## Eksperyment terminal-move — DoD USTALONE PRZED URUCHOMIENIEM (2026-09-06)

**Cel:** rozstrzygnąć, czy problemem Fazy 1 był **zły model**, czy **zły target względem
payoffu opcji**.

**Target:** `terminal_move = |log(close[t+h] / close[t])|`, `h = 336` barów = 14 dni.
Dodawany **obok** RV; kod RV zostaje.

**Metodyka identyczna:** te same okna walk-forward, to samo embargo, te same splity,
parametry wyłącznie z train/walidacji, test nietknięty.

**Porównywane modele:** (1) persystencja terminal move, (2) EWMA/rolling na historycznych
`|zwrotach|`, (3) GBM na obecnych cechach, (4) GBM + `past_terminal_move`.

**Primary DoD — model musi wykazać JEDNOCZEŚNIE:**

1. lepszy Spearman niż najlepszy prosty baseline,
2. dodatni `top-decile lift` dla `|terminal_return_14d|`,
3. dodatni lift w większości par okno-symbol,
4. brak sytuacji, w której wynik globalny jest napędzany 1–2 okresami,
5. co najmniej sensowną kalibrację poziomu — **MAE nie jest jedynym kryterium**.

**Wymóg raportowania:** metryki podawane również na próbie **zde-overlapowanej** (co 336
barów). Tysiące nachodzących etykiet nie są niezależnymi obserwacjami.

**Jeżeli DoD nie zostanie spełnione:** zamykamy ścieżkę `long straddle hold-to-expiry` jako
słabo uzasadnioną dla ML i rozważamy EWMA/GARCH albo — w dalszych pracach — delta-hedged
straddle, gdzie RV jest metodologicznie właściwym targetem.

### Eksperyment terminal-move — ZAMKNIĘTY (2026-09-06)

Target: `terminal_move = |log(close[t+336] / close[t])|`, h = 14 dni. Metodyka identyczna
z eksperymentem RV: te same okna, embargo, splity; parametry wyłącznie z train/walidacji.
Ocena również na próbie **zde-overlapowanej** co 336 barów — **162 niezależne okresy** łącznie.

#### Cztery rozłączne werdykty

**`RV point forecast: REJECTED`**
GBM nie bije EWMA ani persystencji pod względem błędu poziomu (MAE 0,0316 vs 0,0271 EWMA;
EWMA wygrywa 12/12 okien).

**`RV ranking: SUPPORTED`**
GBM stabilnie rankuje przyszłą realized volatility:
- monotoniczność decyli: **9/9** przejść,
- top-decyl lift **+9,5 %**, dodatni w **11/12** par okno-symbol,
- efekt powtarzalny out-of-sample, nienapędzany pojedynczymi okresami.

**`terminal_move point forecast: REJECTED`**

**`terminal_move ranking: REJECTED`**
- Spearman na próbie zde-overlapowanej **nieodróżnialny od zera**: GBM +0,077 przy błędzie
  standardowym 0,079 (≈ 1 SE),
- top-decyl lift **niestabilny**: rozrzut par od −93 % do +230 %,
- top-20 % lift **praktycznie zanika**: 6/12 par dodatnich, +12,8 %,
- decyle **nie są monotoniczne**: 4/9 przejść, środek krzywej opada,
- wynik **wrażliwy na pojedyncze okna**.

#### Wniosek metodologiczny — sformułowanie ma znaczenie

**`terminal move predictability was not demonstrated under the tested setup`.**

**NIE** zapisujemy tego jako „terminal move is fundamentally unpredictable". Zbadano jeden
zestaw cech (21 baseline), jedną rodzinę modeli (gradient boosting), jeden horyzont (14 dni),
dwa symbole i sześć okien. Brak wykazanej przewidywalności w tym układzie nie jest dowodem
jej nieistnienia.

#### Werdykty strategiczne

**`long straddle hold-to-expiry ML path: CLOSED / NOT SUPPORTED`**
Payoff tej strategii zależy głównie od **terminal displacement**, a nie od **path realized
volatility**. Stabilna przewidywalność została wykazana wyłącznie dla RV. Model potrafi
rankować wielkość, za którą ta strategia nie płaci.

**`path-volatility forecasting: STILL SUPPORTED`**
Ranking RV pozostaje jedynym potwierdzonym wynikiem pozytywnym w całym projekcie obok
przewagi kierunkowej `+0,00702` przy h=1.

**`delta-hedged straddle: FUTURE WORK / CANDIDATE`**
Delta hedging zmienia ekonomię pozycji tak, że PnL jest znacznie silniej związany z realized
variance i ścieżką ceny niż z samym terminal displacement — czyli z wielkością, dla której
model wykazał stabilny ranking. **Nie jest to jednak rekomendacja do natychmiastowej
implementacji** — patrz ocena ścieżek A/B.

#### Mechanizm — dlaczego RV rankuje, a terminal move nie

RV mierzy **długość ścieżki**, terminal move — **przemieszczenie**. Przemieszczenie zawiera
składową kierunkową, a kierunek okazał się w tym projekcie przewidywalny jedynie marginalnie
(przewaga 3,3 p.p. przy h=1, poniżej progu kosztów). `|terminal_return|` dziedziczy tę
nieprzewidywalność; RV jej nie ma.

Potwierdzenie z drugiej strony: **EWMA ma ujemnego Spearmana (−0,070) dla terminal move**,
przy dodatnim (+0,213) dla RV. Estymatory oparte na zmienności **anty-rankują** przemieszczenie.

---

## Faza 1 — TABELA ZAMYKAJĄCA

| target | payoff, który opisuje | baseline | ML (GBM) | point forecast | ranking |
|---|---|---|---|---|---|
| **direction** (h=1) | pozycja kierunkowa spot | klasa bazowa `H(p)` | LSTM `+0,00702`, 12/12 okien | — | **SUPPORTED**, ale 3,3 p.p. < próg kosztów 30 bps |
| **RV** (h=14 d) | delta-hedged straddle | **EWMA wygrywa 12/12** | GBM MAE 0,0316 vs 0,0271 | **REJECTED** | **SUPPORTED** (9/9 decyli, 11/12 okien) |
| **terminal_move** (h=14 d) | long straddle hold-to-expiry | persystencja / EWMA | GBM Spearman +0,077 ≈ 1 SE | **REJECTED** | **REJECTED** |

**Odczyt tabeli:** jedyna wielkość ze stabilnym rankingiem (RV) opisuje payoff strategii,
której nie zaimplementowano (delta-hedged). Jedyna strategia zaimplementowana koncepcyjnie
(hold-to-expiry) zależy od wielkości bez wykazanego rankingu (terminal move). To rozejście
jest głównym wynikiem Fazy 1.

---

## Decyzja architektoniczna (2026-09-06)

**`Primary path: classical / ML realized-volatility forecasting`**

**`Delta-hedged options path: historical option microstructure and exchange-provided
Greeks are available through Tardis.dev; feasibility is now constrained by access,
storage and ingestion cost rather than data existence`**

*(Korekta 2026-09-06. Pierwotny zapis brzmiał „deferred due to insufficient long-horizon
historical option microstructure / Greeks data". Data-availability spike obalił to
założenie: Tardis.dev udostępnia `options_chain` Deribitu od 2019-03-30, z bid/ask, IV
oraz grekami dostarczanymi przez giełdę. Schemat zweryfikowany na darmowej próbce, nie
z dokumentacji. Werdykt forecastingowy — EWMA / HAR-RV / brak incremental value ML —
**pozostaje bez zmian i nie jest reinterpretowany**.)*

### Powód — rozróżnienie istotne dla pracy

**`delta hedging was not rejected on transaction-cost grounds; it was deferred on
data-quality / validation grounds`.**

Pomiar kosztu hedgingu na rzeczywistych grekach Binance (straddle ATM śledzony od `TTE ≈ 14 d`
do wygaśnięcia, 20 kolejnych dni):

| rebalans | koszt [% ceny spot] | [% premii] |
|---|---|---|
| co 1 h | 0,89 % | 14 % |
| co 4 h | 0,46 % | 7 % |
| co 12 h | 0,30 % | 5 % |
| **co 24 h** | **0,24 %** | **4 %** |

Turnover delty przy rebalansie godzinowym: 9,2 jednostki dla straddle'a przechodzącego od
delty +0,87 do −0,71. **Przy rebalansie dobowym hedging kosztuje mniej niż samo wejście
w opcje** (half-spread 2,6–3,5 % premii na stronę). Delta hedging **nie jest kosztowo zaporowy**.

### Właściwy powód odroczenia

Deribit — jedyne źródło o wieloletnim zasięgu — **nie udostępnia historycznych greków ani IV
per kontrakt**. Zbudowanie na nim backtestu delta-hedged wymagałoby dołożenia założeń
dotyczących: rekonstrukcji IV, modelu wyceny, rekonstrukcji delty, modelu spreadu oraz kosztów
hedgingu.

Każde z nich jest z osobna standardową praktyką. Problemem jest ich **kumulacja**: przy pięciu
warstwach założeń nie da się przypisać wyniku backtestu do **faktycznej jakości prognozy RV**,
a to jest pytanie badawcze tej pracy. Binance ma prawdziwe greki, ale 147 dni to około
**10 cykli 14-dniowych** — mniej niż liczba okien walk-forward.

**To nie jest ocena atrakcyjności strategii, tylko ocena możliwości jej uczciwej walidacji
na dostępnych danych.**

---

## Porównanie klasyczne vs ML — WERDYKT KOŃCOWY (2026-09-06)

Metodyka identyczna dla wszystkich modeli: te same 6 okien walk-forward × 2 symbole,
target RV(14 d) z barów 5-minutowych, embargo = horyzont, parametry wyłącznie z train.

### Trzy rozdzielne stwierdzenia

**`EWMA provides the best point forecast of realized volatility.`**

**`HAR-RV provides the best ranking of future volatility regimes.`**

**`Gradient boosting on the tested 21-feature set provides no incremental forecasting or
ranking information beyond the classical volatility models.`**

### Tabela

| model | MAE | QLIKE | Spearman | monoton. | top-10 lift | dodatnich | top-20 lift | bias |
|---|---|---|---|---|---|---|---|---|
| persystencja | 0,0296 | −3,279 | 0,185 | 5/9 | −2,2 % | 5/12 | 1,7 % | +0,001 |
| **EWMA** | **0,0271** | −3,326 | 0,213 | 5/9 | 6,0 % | 9/12 | 6,0 % | +0,001 |
| **HAR-RV** | 0,0307 | **−3,391** | **0,278** | 8/9 | **10,7 %** | **11/12** | **9,6 %** | **+0,0153** |
| GARCH dzienny | 0,0400 | −3,317 | 0,214 | 7/9 | 9,5 % | 9/12 | 8,7 % | +0,028 |
| *GARCH godzinowy* | *0,0798* | *−3,013* | *0,267* | *9/9* | *12,7 %* | *11/12* | *10,0 %* | *+0,078* |
| GBM | 0,0316 | −3,350 | 0,238 | 9/9 | 8,8 % | 11/12 | 7,8 % | +0,010 |

### `point forecasting: classical model wins`

Ranking MAE: **EWMA 0,0271** < HAR-RV 0,0307 < GBM 0,0316. EWMA pozostaje najlepszym modelem
poziomu RV.

### `ranking: HAR-RV wins`

| | HAR-RV | GBM |
|---|---|---|
| Spearman | **0,278** | 0,238 |
| top-10 lift | **+10,7 %** | +8,8 % |
| top-20 lift | **+9,6 %** | +7,8 % |
| dodatni lift | 11/12 | 11/12 |
| monotoniczność | 8/9 | **9/9** |

Jedyna przewaga GBM — 9/9 monotonicznych przejść wobec 8/9 — **nie rekompensuje** słabszego
Spearmana i obu liftów.

### `incremental ML value: NOT DEMONSTRATED`

GBM nie poprawia ani prognozy poziomu ponad EWMA, ani rankingu ponad HAR-RV. To zamyka
wcześniejszą hipotezę, że ML może wnosić dodatkową informację rankingową — hipoteza wydawała
się wspierana, dopóki porównywano GBM wyłącznie z persystencją i EWMA.

### `HAR-RV bias = +0,0153`

HAR-RV **systematycznie przeszacowuje poziom RV** (wobec +0,0009 dla EWMA). Nie należy więc
traktować go automatycznie jako najlepszego modelu do strategii long-vol — przeszacowanie
poziomu prowadziłoby do zbyt częstego kupowania zmienności.

**Rekomendacja rozdzielona według zastosowania:**
- potrzebny **skalibrowany poziom** prognozy → **EWMA**
- potrzebny **ranking okresów** zmienności → **HAR-RV**

Bias zostaje zachowany jako wynik eksperymentalny; nie kalibrujemy HAR-RV po to, by poprawić
tabelę.

### GARCH

**`hourly GARCH(1,1) level forecast: rejected due to unstable long-horizon multi-step
recursion`** — 336-krokowa rekursja godzinowa przy trwałości `α+β` w zakresie 0,985–0,9995
daje MAE 0,0798. Wynik zachowany w tabeli **kursywą, jako diagnostyczny**, nieużywany
w rankingu prognoz poziomu.

**`daily GARCH(1,1): valid baseline, but inferior to EWMA/HAR-RV`** — przejście na dane dzienne
(14 kroków zamiast 336) poprawia MAE dwukrotnie, do 0,0400, co potwierdza diagnozę.

Uwaga metodyczna: **ranking GARCH-a godzinowego pozostał dobry mimo zepsutej skali**
(Spearman 0,267). Oba wymiary są rozłączne — model może mylić poziom i poprawnie porządkować.

---

## Interpretacja końcowa eksperymentu volatility

1. **Realized volatility jest przewidywalna.**
2. **Proste modele adaptacyjne przewidują jej poziom bardzo dobrze** — EWMA, jednoparametrowa,
   wygrywa 12/12 okien z persystencją i bije wszystkie pozostałe modele na MAE.
3. **HAR-RV najlepiej identyfikuje przyszłe reżimy wysokiej zmienności** — Spearman 0,278,
   top-decyl lift +10,7 %, powtarzalny w 11/12 par okno-symbol.
4. **GBM wykorzystujący 21 cech technicznych nie wnosi przewagi ponad klasyczne modele** —
   ani w prognozie poziomu, ani w rankingu.
5. **Wynik nie uzasadnia dalszego trenowania LSTM wyłącznie dla forecastingu RV.**

To jest **ważny wynik negatywny dla ML, ale pozytywny metodologicznie**: klasyczne benchmarki
wystarczyły do wyjaśnienia przewidywalnej części sygnału. Bez ich kompletu (persystencja,
EWMA, GARCH, HAR-RV) postawiono by błędny wniosek o przyrostowej wartości ML.

---

## Rekonstrukcja IV i greków z darmowych danych — feasibility experiment (2026-09-07)

Hipoteza: historycznych greków nie trzeba kupować, jeśli mamy cenę opcji, strike, termin,
typ i forward. Zweryfikowana na darmowej próbce Tardis `deribit/options_chain/2020/03/01`
(10,8 mln wierszy) — greki i `mark_iv` z próbki **nie były używane jako wejście**, wyłącznie
jako wartość odniesienia.

### Cztery niezależne werdykty

**`IV reconstruction: GO`**
**`Greeks reconstruction: GO`**
**`Forward reconstruction: GO`**
**`Free historical Deribit quote density: NO-GO`**

### Model Deribitu — zidentyfikowany empirycznie, nie z dokumentacji

```
mark_price [BTC] = Black76_USD(F, K, T, sigma) / F
```

Mediana błędu odtworzenia ceny: **0,003 %**. Konkurencyjne konwencje odrzucone
(`/K` → 18 % błędu, brak konwersji → 8,7·10⁵ %).

**Jednostki i konwencje, wszystkie zweryfikowane liczbowo:**

| element | ustalenie |
|---|---|
| `F` | `underlying_price` **jest forwardem dla danego terminu** (65 % `SYN.*` interpolowany, 35 % realny kontrakt futures) |
| `T` | act/365, w latach |
| `r` | 0 — brak dyskonta w kwotowaniu opcji inverse |
| `sigma` | `mark_iv / 100` (giełda podaje w procentach) |
| cena opcji | w BTC, jako ułamek 1 BTC |
| **delta** | standardowa `N(d1)` na forwardzie |
| **vega** | raportowana **na 1 punkt zmienności** (÷100) |
| **theta** | raportowana **dziennie** (÷365) |

### Wyniki walidacji liczbowej (6 382 kontrakty, IV odzyskane w 100 %)

| wielkość | MAE | mediana | p90 | błąd względny |
|---|---|---|---|---|
| **IV** | 0,023 vol-pt | **0,0029** | **0,0096** | **0,0038 %** |
| **delta** | 2,3e-05 | **3,0e-06** | **8,4e-06** | — |
| gamma | 2,5e-06 | 2,5e-06 | 4,5e-06 | 1,63 % |
| vega | 2,0e-04 | 1,6e-05 | 1,4e-04 | 0,0007 % |
| theta | 1,40 | 5,3e-05 | 0,095 | 0,0012 % |

Błąd delty jest o **pięć rzędów wielkości** mniejszy niż zakres, w którym delta straddle'a
się porusza — dla hedgingu nieistotny. Rozbicie: ATM (0,95–1,05) MAE 4,6e-05; TTE 7–21 d
MAE 8e-06.

### Forward z parytetu kupna-sprzedaży — bez danych futures

Dla opcji inverse: `F = K / (1 − C_btc + P_btc)`

Na **986 477** parach call/put w tej samej chwili:

| miara | wartość |
|---|---|
| mediana błędu względnego | **0,00196 %** (0,2 bps) |
| p90 | 0,0122 % |
| **p99** | **0,0389 %** |
| udział < 0,1 % | **99,95 %** |

**Nie są potrzebne dane futures ani interpolacja terminów.** To usuwa całą warstwę założeń
o mapowaniu terminów opcji na kontrakty futures, która była wcześniej uznana za blokadę.

### Blokada — precyzyjnie

**`Historical TradingView candles are trade-driven rather than continuous quote snapshots.`**

Dla uniwersum opcji **ATM** pokrycie jest zbyt małe do prowadzenia ciągłego delta hedge:

| rok | pokrycie godzinowe | pokrycie dobowe |
|---|---|---|
| 2021 | 15 % | 21 % |
| 2022 | 8 % | 21 % |
| 2023 | 100 % | 107 % |
| 2024 | 21 % | 29 % |
| 2025 | 7 % | 14 % |

- około **14–29 % dni** w większości badanych lat,
- call i put muszą być dostępne **jednocześnie** (parytet), więc pokrycie spada do minimum
  z dwóch,
- do hedgingu potrzebny jest **ciągły szereg wyceny pozycji**, nie tylko punkty wejścia.

**Zakaz metodologiczny:** nie imputować brakujących cen ani nie forward-fillować ich przez
wiele dni. Stworzyłoby to syntetyczny rynek i zafałszowało PnL.

### Reinterpretacja wartości Tardis

**NIE:** `Tardis is needed for historical Greeks.`

**TAK:** `Tardis is primarily needed for continuous historical quote-state reconstruction.`

Płatna wartość polega na: ciągłym bid/ask; cenie mark również wtedy, gdy nie było transakcji;
stanie łańcucha w każdej chwili; egzekwowalnych kwotowaniach do wejścia i rebalansu.
**Greki są dodatkiem, który potrafimy odtworzyć i zweryfikować samodzielnie.**

### Status ścieżek

**`Free multi-year Deribit reconstruction path: NO-GO`**
**`Paid continuous-quote path (Tardis / equivalent): FEASIBLE`**
**`Main thesis forecasting path: unchanged`** — EWMA najlepszy point forecast RV,
HAR-RV najlepszy ranking, GBM bez incremental value. Bez zmian i bez reinterpretacji.

---

## Świeża próbka Tardis 2026 — jakość danych dla strategii (2026-09-07)

Zmierzone na darmowej próbce `deribit/options_chain/2026/03/01` (prefiks 85,8 % doby,
161 mln wierszy). **Trial nie był potrzebny** — próbki z pierwszych dni miesiąca są darmowe
także dla 2026.

### Kluczowy wynik: executable ATM coverage

Reguła: dla każdej godziny wybierz termin o TTE najbliższym 14 dniom (tolerancja 10–18 d),
potem najbliższy strike ATM. `executable` = `bid > 0` ∧ `ask > 0` ∧ spread ≤ 25 % mid
∧ delta dostępna ∧ forward dostępny.

| miara | wynik (21 godzin) |
|---|---|
| ATM call executable | **100,0 %** |
| ATM put executable | **100,0 %** |
| **ATM straddle executable** | **100,0 %** |
| mediana spreadu ATM | call 3,47 %, put 3,82 % |
| strike'ów w wybranym terminie | mediana 18 |

**Korekta wcześniejszej interpretacji:** raportowane wcześniej 28 % brakujących kwotowań
dotyczyło **całego przefiltrowanego uniwersum** (TTE 7–21 d × moneyness 0,8–1,2), w tym
kontraktów daleko od ATM, których strategia i tak nie dotyka. **Globalny missing bid/ask rate
nie przekłada się na uniwersum ATM.** Dla kontraktów faktycznie handlowanych pokrycie jest
pełne.

Spread ATM (3,47–3,82 %) zgadza się z niezależną kalibracją z Binance EOHSummary (2,6–3,5 %),
co wzajemnie potwierdza oba pomiary.

### Rekonstrukcja delty na świeżych danych

| dane | mediana błędu | p90 |
|---|---|---|
| 2020-03-01 | 3,0e-06 | 8,4e-06 |
| **2026-03-01** | **2,7e-05** | **1,1e-04** |

Rząd wielkości gorzej niż w 2020, nadal **cztery rzędy poniżej istotności dla hedgingu**.
Metoda działa w innym reżimie rynkowym i przy pięciokrotnie większym łańcuchu.

**Wniosek:** techniczna jakość danych Tardis dla tej strategii jest wystarczająca.

### Zrewidowany koszt ingestu

| rok | .gz/dobę | wierszy/dobę | kontraktów BTC | udział BTC | ingest |
|---|---|---|---|---|---|
| 2020 | 0,54 GB | 10,8 mln | 320 | 50,0 % | ~30 s |
| 2024 | 1,87 GB | 39,2 mln | 1 132 | 58,7 % | 104 s |
| **2026** | **9,16 GB** | **188 mln** | 1 050 | 21,8 % | **486 s** |

Pięciokrotny wzrost w dwa lata; spadek udziału BTC wynika z przyrostu opcji na altcoiny.

**Wcześniejsza estymacja 3,6 TB dla 4 lat była zaniżona**, bo ekstrapolowała z 2024.
Zrewidowana wartość to **~5,8 TB — `order-of-magnitude estimate`**, nie liczba dokładna:
opiera się na czterech punktach czasowych i zakłada ~4 GB/dobę średnio przy silnie
nieliniowym wzroście. Ingest dla 4 lat: **~100 h jednowątkowo**. Parquet końcowy: ~150 MB.

### Polityka darmowych próbek — ustalona empirycznie

Darmowe są **wyłącznie pierwsze dni miesiąca** (HTTP 200). Wszystkie pozostałe dni zwracają
**HTTP 401**. Zweryfikowane na 2026/03/02, 03/03, 03/05, 03/15, 2026/02/28, 2024/01/02.

### Pozostałe cele trialu — zawężone do dwóch

Trial **nie jest już potrzebny** do: schematu, coverage ATM, jakości greków ani wielkości
pojedynczego dnia — wszystko to zmierzono na darmowych próbkach.

Pozostają **dwa cele, niewykonalne bez kolejnych dni pod rząd**:

1. **Continuity test** — dla jednego straddle'a ATM przy TTE ≈ 14 d: dostępność mark price,
   bid/ask, delty i forwardu przez całe życie pozycji; maksymalna luka; liczba poprawnych
   24-godzinnych timestampów hedge'u. **Bez forward-fillowania przez długie okresy** — luki
   raportowane jawnie.
2. **Oracle sanity check** — na 1–2 pełnych cyklach:
   `option_pnl + hedge_pnl − option_entry_cost − hedge_costs − fees`, wejście po ask,
   hedge co 24 h deltą dostępną w chwili rebalansu, hold do wygaśnięcia, plus realized RV
   w tym samym okresie. **To nie jest test statystyczny związku RV → PnL**, tylko
   `mechanism/accounting sanity check`: znak i skala PnL, czy hedge ogranicza ekspozycję
   kierunkową, czy gamma PnL zachowuje się zgodnie z realized volatility, czy koszty nie
   dominują wyniku.

### Wyczerpanie ścieżki darmowej — stan zamknięty (2026-09-07)

**`free Tardis samples: insufficient for continuity/oracle`**
**`trial required for the next decision gate`**

**Fakty:**

- Darmowe próbki obejmują **wyłącznie pierwszy dzień miesiąca** (HTTP 200).
- Pozostałe dni wymagają autoryzacji (HTTP 401). Zweryfikowane na 2026/03/02, 03/03, 03/05,
  03/15, 2026/02/28, 2024/01/02.
- Bez kolejnych dni pod rząd **nie da się wykonać**:
  - continuity test łańcucha ATM,
  - pełnego 14-dniowego cyklu delta-hedged,
  - oracle RV → hedged PnL.
- **Darmowa ścieżka została wyczerpana bez imputacji i bez tworzenia syntetycznych
  kwotowań.** Braków nie uzupełniano ani forward-fillem, ani modelem — zgodnie z zasadą,
  że syntetyczny rynek zafałszowałby PnL.

**Status trialu:** `last free decision gate before any paid historical-data commitment`.
Uruchomienie trialu wymaga rejestracji konta i pozostaje decyzją oraz działaniem autora.

**Priorytet po uruchomieniu trialu:**

1. continuity łańcucha ATM przez cały dostępny okres,
2. kompletność 24-godzinnych timestampów hedge'u,
3. jeden pełny cykl delta-hedged — **tylko jeśli** zakres trialu obejmie wygaśnięcie,
4. accounting sanity check,
5. oracle RV → hedged PnL jako **mechanistic check, nie test statystyczny**.

**Zastrzeżenia wiążące:**

- Z 1–2 cykli **nie wyciąga się wniosków o alfie**.
- Jeżeli trial nie pozwoli wskazać okna i nie obejmie pełnego wygaśnięcia: wykonać wyłącznie
  continuity test, **nie domykać cyklu sztucznie**, oznaczyć oracle jako **`UNRESOLVED`**.
- Rekomendacja co do wieloletniego płatnego zbioru powstaje **dopiero** po wykazaniu wysokiej
  ciągłości, pełnych timestampów hedge'u, poprawnego księgowania i kosztów niedominujących
  mechanizmu. W przeciwnym razie: **`NO-GO`** dla pełnej ścieżki delta-hedged.


---

## Zakres historii dostępny w ramach subskrypcji Tardis (2026-09-07)

Ustalone przez **operacje wyłącznie odczytowe** Tardis Account API (`GET /v1/account`,
`GET /v1/account/plans`, `GET /v1/account/subscriptions`), po uwierzytelnieniu
agent-oriented flow z `auth.md`. Nie wykonano żadnej operacji billingowej, trialowej
ani subskrypcyjnej.

**Ta sekcja koryguje wyłącznie ocenę realnie dostępnego zakresu historycznych danych
opcyjnych. Nie zmienia żadnego wcześniejszego wyniku forecastingowego ani werdyktu** —
EWMA jako najlepszy point forecast RV, HAR-RV jako najlepszy ranking, brak incremental
value GBM, `RV point forecast hypothesis: REJECTED`, `long straddle hold-to-expiry ML path:
CLOSED` pozostają bez zmian i bez reinterpretacji.

### Rozróżnienie, którego wcześniej w dokumencie nie było

**`data exists historically`** ≠ **`history accessible under selected subscription`**

| stwierdzenie | status |
|---|---|
| Tardis przechowuje `options_chain` Deribitu od **2019-03-30** | **prawda** — zweryfikowane na darmowej próbce `2020/03/01` |
| Subskrypcja daje dostęp do całej tej historii | **FAŁSZ dla wszystkich planów poza `business yearly`** |

Głębokość historii jest **atrybutem planu billingowego**, nie właściwością zbioru danych.
Pole `backHistoryMonths` w `GET /v1/account/plans` ogranicza, jak daleko wstecz sięga
dostęp, liczone od momentu zakupu.

### Stan na dzień sprawdzenia: 2026-09-07

Ceny i parametry planów **mogą się zmienić**. Poniższe wartości są zrzutem z Account API
z tego dnia i **nie należy przeliczać ich na bezdatowy „koszt projektu"**.

**`Tardis Academic yearly`:**

- plan danych: **options** (Deribit, bybit-options, binance-european-options, okex-options,
  huobi-dm-options, bullish)
- **48 months back history** (`fullHistory: false`)
- **downloadable CSV files: TAK**
- **Data Feed API: NIE**
- **Tardis Machine Replay: NIE**
- Instrument Metadata API: NIE; `dataApiKeyLimit: 1`; support 120 h; connectivity `standard`
- limit transferu: 240 TB (niewiążący wobec szacunku ~5,8 TB dla 4 lat)
- **zakres przy zakupie obecnie: około 2022-09 → 2026-09**
- **nie jest to pełna historia od 2019 ani od 2021**

**Cennik Academic / options, stan na 2026-09-07:**

| interwał | cena | back history | limit transferu |
|---|---|---|---|
| quarterly | **$1050** | **12 months** | 60 TB |
| yearly | **$4200** | **48 months** | 240 TB |

Dla porównania (ten sam dzień): `derivatives` academic $1350 / $5400, `all-exchanges`
academic $1950 / $7800. Pełna historia (`fullHistory: true`) występuje **wyłącznie**
w planie `business yearly` — dla `options` $36 000/rok, poza zakresem pracy.

### Ocena ścieżki B — zaktualizowana

**`48 months of continuous Deribit option-chain data would be sufficient for a materially
stronger economic validation than the currently available free datasets.`**

Zastrzeżenia wiążące, wypowiadane razem z powyższym zdaniem:

- To **około czterech lat, nie pełna historia rynku.** Okres przed 2022-09 pozostaje
  niedostępny w tym planie.
- Zakres obejmuje **kilka różnych reżimów rynkowych** (bessa 2022, odbicie 2023–24,
  rynek 2025–26), co jest istotną poprawą wobec 147 dni Binance'a zdominowanych przez
  jeden rajd — patrz „Ograniczenie próby Binance".
- **Efektywną liczbę niezależnych cykli trzeba policzyć z realnych expiry po filtrach
  płynności**, na pobranych danych. Nie z kalendarza.
- **~210 wygasań tygodniowych to szacunek kalendarzowy, NIE effective sample size**
  i nie wolno go tak zapisywać ani cytować. Ta sama pomyłka — mylenie liczby wierszy
  z liczbą niezależnych zdarzeń — była już raz zdiagnozowana przy próbie Binance.

### Status trialu

**`trial eligibility/status cannot be determined by read-only Account API; activation
requires POST /v1/account/trials`**

Fakty ustalone odczytem:

- Konto istnieje, `status: active`, rola `owner`, `dataAccess: []`, brak subskrypcji.
- `GET /v1/account/data-api-usage` → HTTP 403 (`code 632`, „Active data access is required").
- W `openapi.json` **nie ma** endpointu sprawdzającego uprawnienie do trialu. Pusta
  `dataAccess` dowodzi tylko, że żaden trial **nie jest aktywny teraz** — nie rozróżnia
  „nigdy nieużyty" od „wykorzystany i wygasły".
- `POST /v1/account/trials` przyjmuje **wyłącznie** pole `dataPlan`
  (`perpetuals` | `spot` | `options` | `derivatives` | `all-exchanges`).
- `dataAccess.from`, `dataAccess.to` i `expiresAt` występują **tylko w odpowiedzi**.

**Konsekwencja planistyczna:** **okna trialu nie można wskazać w request body.** Nie wolno
zakładać, że przydzielony zakres obejmie pełne 14 dni do wygaśnięcia. Jeżeli nie obejmie —
obowiązuje zapis z sekcji poprzedniej: wykonać wyłącznie continuity test, **nie domykać
cyklu sztucznie**, oznaczyć oracle jako **`UNRESOLVED`**.

**Trial pozostaje decision gate uruchamianym dopiero wtedy, gdy jesteśmy gotowi natychmiast
wykorzystać przydzielone okno** do wykonania, w tej kolejności:

1. continuity test,
2. hedge timestamp completeness,
3. pełny cykl delta-hedged — **tylko jeśli** okno obejmie wygaśnięcie,
4. accounting sanity check,
5. oracle mechanism check (mechanistic, **nie** test statystyczny).

Powód zwłoki jest jawny: trial jest prawdopodobnie jednorazowy dla konta, a jego okno jest
przydzielane przez serwer. Uruchomienie go „na próbę", bez gotowego pipeline'u ingestu,
spaliłoby jedyną darmową bramkę weryfikacyjną przed zobowiązaniem płatnym.

---

## Free-data PoC delta-hedged straddle — Deribit (2026-09-07)

**`FREE DERIBIT POC: GO WITH LIMITATIONS`**

Cel był wyłącznie mechaniczny: `option data -> IV/Greeks -> delta hedge -> PnL`, plus
sprawdzenie, czy implementacja zachowuje się ekonomicznie sensownie. **Nie był to test
rentowności ani alfy** i wynik nie jest tak interpretowany. Żadne dane nie zostały kupione.

### Ustalenie o naturze darmowych danych

`get_tradingview_chart_data` zwraca **100 % znaczników godzinowych**, ale bary bez transakcji
są płaskie: `O = H = L = C` równe poprzedniemu zamknięciu (zweryfikowane: 76/76 barów
zerowych na kontrakcie testowym). Pokrycie znacznikami jest więc złudne — **jedyną uczciwą
miarą obserwacji jest `volume > 0`**. Wszystkie poniższe liczby używają tej definicji.

### Rozkład ciągłości — 156 piątkowych wygasań, 2023-01 → 2025-12

Wybór kontraktu **wyłącznie techniczny**: strike najbliższy spotowi w chwili wejścia
(mediana `|K−S|/S` = 0,26 %), kalendarz wygasań. Bez użycia przyszłego PnL ani RV.

Udział godzin ze świeżą obserwacją na **obu** nogach jednocześnie:

| horyzont | p10 | p25 | mediana | p75 | p90 |
|---|---|---|---|---|---|
| 1 d | 0,0 % | 4,0 % | 16,0 % | 40,0 % | 72,0 % |
| 3 d | 1,4 % | 5,5 % | 15,1 % | 41,1 % | 56,2 % |
| 7 d | 2,4 % | 5,9 % | 15,4 % | 31,4 % | 45,0 % |
| 14 d | 4,7 % | 11,3 % | 20,2 % | 27,6 % | 36,8 % |

**Głównym źródłem straty pokrycia jest wymaganie jednoczesności nóg**: w oknie 14-dniowym
mediana świeżych godzin to 144 dla calla i 154 dla puta, ale tylko **68 dla obu naraz**
(z 337). Nogi handlują o różnych porach.

Pokrycie godzinowe nie jest jednak właściwym kryterium dla hedge'u co 24 h. Metryką decyzyjną
jest wypełnialność siatki rebalansu przy regule **"ostatnia rzeczywista transakcja o znaczniku
<= t, nie starsza niż X godzin", wyłącznie wstecz**:

| horyzont | kompletna siatka, stale <= 6 h | <= 12 h | <= 24 h |
|---|---|---|---|
| 1 d | 37 % | 58 % | 85 % |
| 3 d | 22 % | 42 % | 74 % |
| 7 d | 11 % | 21 % | **54 %** |
| 14 d | 3 % | 12 % | 38 % |

### Progi wyboru — ustalone PO zobaczeniu rozkładu, przed policzeniem jakiegokolwiek PnL

| # | kryterium | wartość |
|---|---|---|
| T1 | ATM | `abs(K − S(t0))/S <= 1 %` |
| T2 | TTE | 7 dni |
| T3 | świeżość wejścia | obie nogi z transakcją <= 2 h przed `t0` |
| T4 | siatka rebalansu | 100 % punktów 24 h wypełnialnych przy `stale <= 12 h` |
| T5 | obserwowalność | `fresh_both >= 25 %` godzin okna |

**Przeszło 27 ze 156 kontraktów.** Odrzucenia: T4 — 124, T5 — 104, T3 — 41, T1 — 1.

### Wynik mechaniczny — to jest właściwy rezultat PoC

Księgowanie w USD, hedge w spocie BTC, rozliczenie po **oficjalnej cenie delivery Deribitu**
(nie po spocie Binance — noga opcyjna i hedge muszą patrzeć na ten sam rynek terminalny).

| sprawdzenie | wynik |
|---|---|
| reszta księgowa `total − suma składników` | **0,00e+00 dokładnie**, we wszystkich 123 przebiegach |
| `abs(portfolio_delta)` po każdym rebalansie | **0,00e+00 dokładnie** |
| `abs(portfolio_delta)` PRZED rebalansem | mediana **0,656**, max **1,787** |

Trzeci wiersz jest istotny: gdyby delta nie dryfowała między rebalansami, zerowanie po
rebalansie byłoby twierdzeniem pustym. Dryf rzędu 0,66 pokazuje, że hedge realnie koryguje
ekspozycję kierunkową.

Odtworzenie forwardu z parytetu daje `IV_call = IV_put` **tożsamościowo** — parytet jest
narzucony konstrukcją, więc zgodność IV obu nóg **nie jest niezależnym testem** i nie wolno
jej tak raportować.

### Sensowność ekonomiczna — kontrola mechanizmu, NIE test statystyczny

| korelacja | grupa A (n=27) | wszystkie ATM (n=107) | oczekiwanie |
|---|---|---|---|
| hedged PnL ~ (RV − IV) | **+0,477** | **+0,497** | dodatnia — mechanizm gamma |
| hedged PnL ~ znak ruchu | −0,144 | +0,129 | bliska zera — delta-neutralność |
| unhedged PnL ~ abs(ruch) | +0,650 | +0,685 | dodatnia — straddle bez hedge'u |

Warunkowo, na pełnym zbiorze ATM: gdy `RV > IV` (n=41) mediana PnL **+3,6 %** premii; gdy
`RV <= IV` (n=66) mediana **−21,8 %**. Mediana `RV − IV` wynosi **−4,3 punktu**, czyli premia
za ryzyko zmienności jest w danych obecna — zgodnie z literaturą i z tym, że wynik hedged
long straddle jest w większości ujemny.

**Zastrzeżenie do "78 % zgodności znaku PnL ze znakiem (RV − IV)":** ta liczba jest zawyżona
przez klasę bazową, bo większość obserwacji ma jednocześnie `RV < IV` i ujemny PnL. Nośnikiem
informacji jest **różnica median warunkowych (~25 p.p.)**, nie sam odsetek zgodności.

### Wrażliwość na jedyne nieobserwowane założenie

Darmowe dane zawierają **wyłącznie transakcje** — brak bid/ask, mark price, IV i greków.
Spread wejścia jest więc **założeniem** przeniesionym z kalibracji Binance (3,1 % premii),
a nie obserwacją. Mediana PnL grupy A jako % premii:

| half-spread | hedge 0 bps | 15 bps | 30 bps |
|---|---|---|---|
| 0 % | −22,0 % | −29,9 % | −37,8 % |
| 1,55 % | −23,5 % | −31,4 % | −39,3 % |
| 3,10 % | −25,1 % | −33,0 % | −40,9 % |

**Założenie o spreadzie nie jest czynnikiem dominującym** (~1,6 p.p. na 1,55 % half-spreadu);
koszt hedge'u waży więcej (~8 p.p. na 15 bps). Nawet przy zerowych kosztach mediana wynosi
−22 %, więc ujemny wynik pochodzi z `RV < IV` w próbie, a nie z przyjętych kosztów.

### Wariant synthetic-continuity — diagnostyka, nie wnioskowanie

Na 96 kontraktach odrzuconych przez T4 (243 luki łącznie) braki wyceniono modelem Black-76
z **ostatniego zaobserwowanego IV**, przyczynowo, w marszu do przodu; każdy punkt oznaczony
`synthetic`. Mediana PnL: observed-only −12,8 %, synthetic-continuity −14,3 %. **Mediana
różnicy bezwzględnej na tym samym kontrakcie: 2,0 %, maksimum 38,1 %.**

Interpretacja: rekonstrukcja modelowa nie przesuwa wyniku systematycznie, ale w pojedynczych
przypadkach zmienia go o kilkadziesiąt punktów procentowych — **nie nadaje się do wniosków
o rentowności**, nadaje się do badania wrażliwości na braki.

### Odpowiedzi na pytania kontrolne

- **Czy da się pokazać poprawne księgowanie?** **TAK.** Tożsamość księgowa domyka się do zera
  bitowo w każdym przebiegu, wsparta 19 testami jednostkowymi
  (`research/tests/options/test_delta_hedge.py`), w tym na przenoszeniu hedge'u przez lukę
  i na koszcie jego likwidacji.
- **Czy da się pokazać delta-neutralization?** **TAK.** `portfolio_delta` po rebalansie jest
  zerem dokładnym przy niezerowym dryfie przed rebalansem (mediana 0,656).
- **Czy da się pokazać pełny trade lifecycle?** **TAK**, dla 27 kontraktów przy TTE 7 dni:
  wejście → 7 rebalansów co 24 h → likwidacja hedge'u → rozliczenie po oficjalnej cenie
  delivery. Horyzont 14 dni pozostaje niedostępny (tylko 12 % kontraktów ma kompletną siatkę).
- **Czy próba pozwala na jakikolwiek wniosek statystyczny?** **NIE.** 27 kontraktów, selekcja
  po płynności (a więc nielosowa), nakładające się reżimy rynkowe, spread przyjęty a nie
  zmierzony. Żaden wynik PnL z tego PoC nie może być cytowany jako oszacowanie rentowności.

### Konsekwencja dla podziału ról źródeł

Warunek z briefu ("jeżeli Deribit pozostaje zbyt rzadki nawet dla PoC, użyj Binance jako
głównego źródła demonstracji") **nie został spełniony** — darmowy Deribit wystarczył do
pełnego cyklu przy TTE 7 dni. Binance EOHSummary pozostaje potrzebny do jednej rzeczy,
której darmowy Deribit nie daje: **obserwowanego bid/ask**, czyli zamiany założenia
o spreadzie na pomiar. Podział ról bez zmian:

| rola | źródło |
|---|---|
| metodyka rekonstrukcji + sparse PoC | **Deribit (darmowy)** — wykonane |
| kalibracja spreadu i opłat | **Binance EOHSummary** |
| wieloletnia walidacja ekonomiczna | **Tardis** — nadal nierozstrzygnięte |

### Co PoC zmienia, a czego nie zmienia

**Zmienia:** ryzyko implementacyjne ścieżki delta-hedged jest **zamknięte**. Księgowanie,
neutralizacja delty, rekonstrukcja IV i greków oraz pełny cykl życia pozycji zostały wykazane
na rzeczywistych danych, a nie założone.

**Nie zmienia:** `Main thesis forecasting path: unchanged` — EWMA najlepszy point forecast RV,
HAR-RV najlepszy ranking, GBM bez incremental value. `long straddle hold-to-expiry ML path:
CLOSED`. Werdykty Fazy 1 pozostają bez zmian i bez reinterpretacji.

Kod: `research/options/delta_hedge.py` (silnik księgowy, bez I/O) oraz
`research/options/deribit_pricing.py` (wycena). Skrypty pobierania i skanu pozostają
eksperymentalne, poza repozytorium.

### Zamrożony werdykt PoC (2026-09-07)

**`FREE DERIBIT DELTA-HEDGED POC: GO WITH LIMITATIONS`**

Sformułowanie obowiązujące w kodzie i dokumentacji:

> **`The observed results are consistent with the expected economic mechanics of a
> delta-hedged straddle.`**

Zakazane sformułowania dla tego wyniku: `the strategy is profitable`,
`the mechanism is statistically proven`.

**Co PoC potwierdził:**

- pełny lifecycle pozycji da się policzyć na darmowych danych,
- delta-neutralization działa poprawnie,
- księgowanie PnL jest spójne,
- hedged PnL wykazuje dodatni związek z `RV − IV`,
- unhedged PnL zachowuje się zgodnie z terminal displacement,
- darmowe dane wystarczają do demonstracji mechanizmu.

**Czego PoC NIE potwierdził:**

- statystycznie wiarygodnej rentowności,
- alpha,
- stabilności w wielu reżimach,
- wyników dla docelowego horyzontu 14 d,
- realistycznego historycznego spreadu Deribit,
- przewagi HAR-RV / EWMA w faktycznym tradingu.

**`27 qualifying 7d contracts are an illustrative sample, not an inference sample.`**

### Horyzont 7 d wobec głównego targetu 14 d — nie mieszać

Główny tor prognostyczny pracy operuje na `RV_14d`. PoC jest siedmiodniowy i **wyniki tych
dwóch rzeczy nie są porównywalne ani łączone**.

> **`The 7-day horizon was selected for the free-data proof of concept because quote-density
> constraints made the 14-day lifecycle insufficiently observable.`**

Podstawa liczbowa tej decyzji: kompletną siatkę rebalansu 24 h przy `stale <= 12 h` ma **21 %**
kontraktów na 7 dniach wobec **12 %** na 14 dniach, a przy `stale <= 24 h` odpowiednio 54 %
i 38 %. Po zastosowaniu progów T1–T5 na 14 dniach pozostałaby garść kontraktów — zbyt mało
nawet na demonstrację mechaniki.

**To jest decyzja techniczna dla demonstracji, nie zmiana głównego targetu badawczego.**
`RV_14d` pozostaje targetem toru prognostycznego, a werdykty Fazy 1 (EWMA najlepszy point
forecast, HAR-RV najlepszy ranking, GBM bez incremental value) obowiązują bez zmian.

### Uzupełnienie modelu opłat po review (2026-09-07)

Review przed commitem wykrył trzy usterki, poprawione przed zamrożeniem wyniku:

1. **Opłata wejściowa** była liczona od premii podzielonej po równo na nogi. Cap 12,5 %
   obowiązuje per noga, od jej własnej premii — a call i put nie są równo wyceniane poza
   pieniądzem. Teraz każda noga jest liczona osobno.
2. **Opłata rozliczeniowa** była naliczana raz, z capem od pełnej premii wejściowej.
   Rozliczeniu podlega wyłącznie noga kończąca in-the-money, a cap dotyczy jej wartości
   wewnętrznej. Straddle ma dokładnie jedną taką nogę; przy rozliczeniu dokładnie na strike'u
   opłata wynosi zero.
3. **Rozdzielenie numéraire od ceny hedge'u.** `Quote` ma teraz osobne `spot_usd` (cena
   egzekucji hedge'u, jedyna, wobec której hedge się wycenia) i `index_usd` (indeks giełdy
   opcyjnej, jedyny, którym przeliczana jest premia z BTC na USD). Przy braku `index_usd`
   używany jest `spot_usd` — to przybliżenie warte kilku punktów bazowych, teraz jawne
   zamiast ukrytego.

Wpływ na wyniki: **żadna liczba nagłówkowa się nie zmieniła** (mediana grupy A −31,4 %,
grupy B −12,8 % / −14,3 %, mediana różnicy wariantów 2,0 %). Jedyna zmiana to
`unhedged PnL ~ abs(ruch)` na pełnym zbiorze: +0,684 → **+0,685**. Opłata delivery jest
o dwa rzędy wielkości mniejsza od premii, więc jej model nie jest czynnikiem wynikowym.

Pokrycie testami po review: **60 testów** w `research/tests/options/` (26 wyceny,
34 księgowania), obejmujące otwarcie hedge'u z pozycji zerowej, kolejne rebalanse i przenoszenie
pozycji, formułę kosztu transakcyjnego, likwidację na wygaśnięciu, obie nogi osobno, znaki PnL,
zachowanie przy brakującym punkcie, zerowanie delty po rebalansie oraz rozdzielność czterech
cen (index / spot / forward / settlement).
