# MODEL_INTEGRATION — kontrakt modelu i pakiety modeli

Aplikacja nie jest związana z TCN. Model jest dostarczany jako **wersjonowany pakiet** (katalog), a
inferencja, cechy i strategia rozmawiają z nim wyłącznie przez wspólny kontrakt. Domyślny pakiet to
`model_packages/tcn_l24_repaired_final_pre2026` — rzeczywisty, finalny model pracy (bez ponownego
treningu, bez zmiany hiperparametrów; checkpoint skopiowany bajt w bajt, SHA-256 zgodny z oryginałem).

## 1. Kontrakt (`backend/paper_trading/model/contract.py`)

| Element | Wymaganie |
|---|---|
| Wejście | `float32` `[batch, sequence_length, num_features]`; cechy w kolejności z manifestu |
| Wyjście | `float64` `[batch]`, jedna skończona wartość na próbkę, ta sama kolejność |
| Orientacja | wyższy wynik = lepszy **względny** oczekiwany wynik w przekroju jednej godziny |
| Semantyka | nieskalibrowany wynik rankingowy, nie prognoza stopy zwrotu; strategia używa tylko rang i wartości centrowanych w przekroju |
| Determinizm | `eval()`, `inference_mode`, CPU, 1 wątek; ten sam wejściowy tensor → ten sam wynik |
| Błędy | zły kształt, dtype, liczba cech, NaN/inf w wyjściu → `ModelContractError`; żadna decyzja nie powstaje z takiego wyniku |

Różnice układu tensora (TCN chce kanałów na pierwszej osi) są ukryte w adapterze
`TorchRankingModel` (`architectures.py`): rejestr zwraca parę `(nn.Module, layout)`, gdzie
`layout ∈ {"BLF", "BFL"}`. Ani pipeline inferencji, ani strategia nie mają gałęzi zależnych od architektury.

## 2. Format pakietu

```
model_packages/<pakiet>/
  manifest.json     # tożsamość, architektura, cechy, okno, preprocessing, trening, proweniencja
  checkpoint.pt     # torch state_dict (ładowany weights_only=True, strict=True)
  strategy.json     # zapisane parametry zatwierdzonej strategii (tylko do porównania, nie do strojenia)
```

Pola `manifest.json` (walidacja pydantic `ModelManifest`):

| Pole | Znaczenie (wartość dla TCN) |
|---|---|
| `format_version` | wersja formatu pakietu (`1.0`; inne są odrzucane) |
| `model_id`, `model_version`, `display_name` | `TCN_L24_REPAIRED_FINAL_PRE2026`, `1.0.0` |
| `architecture.type`, `.config` | `tcn_ranknet`; 22 kanały, hidden 16, L=24, dylatacje [1,2,4], dropout 0,1, 5361 parametrów, pole recepcyjne 29 |
| `checkpoint.path`, `.sha256`, `.format`, `.original_path` | `checkpoint.pt`, `a0202de5…7ffcc2`, `torch_state_dict`, ścieżka artefaktu badawczego |
| `sequence_length` | 24 |
| `features` | 22 nazwy: 13 rang przekrojowych + 8 cech reżimu BTC/ETH + `metrics_available` |
| `feature_pipeline` | `sp550_tcn_inputs@1.0` (`research.serving.tcn_features`; jedyny pipeline) |
| `preprocessing` | float32, opóźnienie reżimu 48 h, min. przekrój 20, reguła okna (24 kolejne godziny tego samego aktywa, bez uzupełniania), normalizacja rangowa |
| `normalisation` | `cross_sectional_rank` (brak dopasowanych parametrów) |
| `score` | `higher_is_better`, nieskalibrowany, wymagana skończoność |
| `training` | okno 2023-01-01 – 2025-12-28 (ostatnia etykieta 2025-12-31 23:00), seed 1735, 9 epok, `trained: true`, SHA protokołu |
| `synthetic` | `false` (modele testowe: `true`) |
| `provenance` | protokół treningu, SHA źródła architektury, predykcje referencyjne, wariant wykonania V1 |

## 3. Ładowanie i weryfikacja

`load_package()` odrzuca pakiet, gdy: brak manifestu, manifest niepoprawny, nieobsługiwany format,
zduplikowane cechy, niezarejestrowana architektura, brak checkpointu, **SHA-256 checkpointu ≠
manifest**, brak `strategy.json`. `build_model()` buduje architekturę z rejestru, ładuje wagi z
`strict=True` (checkpoint o innym kształcie → błąd) i wykonuje test dymny kontraktu na zerowym wejściu.
`FeaturePipeline` sprawdza, że pipeline z manifestu to `sp550_tcn_inputs@1.0`, a cechy i długość okna są dokładnie jego (22 cechy w kolejności, L = 24).
`verify_strategy()` porównuje `strategy.json` ze stałymi i regułami `crypto_quant` — różnica odrzuca sesję
(pakiet nie może „przemycić” innej strategii).

Tożsamość pakietu (`model_id`, wersja, architektura, SHA checkpointu i manifestu, L, liczba cech,
pipeline, `synthetic`) jest zapisywana w sesji. Wznowienie sesji innym pakietem jest odmawiane
(`test_session_refuses_another_model_package`), a nowy pakiet wymaga nowej sesji (`PT_SESSION_ID` pusty, nowa baza lub nowa sesja).

## 4. Jak uruchomić inny model

1. Zarejestruj architekturę (jeśli nowa) w `backend/paper_trading/model/architectures.py`:

   ```python
   @register("moja_architektura")
   def build_moja(config, sequence_length, num_features):
       return MojaSiec(num_features, **config), "BLF"   # albo "BFL" dla kanałów najpierw
   ```
2. Przygotuj katalog pakietu: `checkpoint.pt` (`torch.save(model.state_dict(), ...)`), `manifest.json`
   (SHA-256 checkpointu, `sequence_length` = 24, 22 cechy pipeline'u `sp550_tcn_inputs` w jego kolejności),
   `strategy.json` skopiowany z pakietu TCN (strategia się nie zmienia).
3. Zweryfikuj pakiet:

   ```powershell
   cd paper_trading\backend; .venv\Scripts\python.exe -m paper_trading verify-model ..\model_packages\<pakiet>
   ```
4. Uruchom z `PT_MODEL_PACKAGE=<ścieżka>` i nową bazą (`PT_VAR_DIR` lub `PT_DB_PATH`). Okno historii,
   rozgrzewanie i kolejność cech wynikają z pipeline'u.

Ograniczenia: aplikacja serwuje jeden pipeline cech (`sp550_tcn_inputs@1.0`, wspólny z `research.serving`); model
wymagający innych cech lub innej długości okna potrzebuje nowego pipeline'u w kodzie produkcyjnym, nie w aplikacji. Format checkpointu: `torch_state_dict`.

## 5. Modele syntetyczne (testy wymienialności)

`paper_trading/model/testing.py::create_synthetic_package` tworzy pakiety z **losowo
zainicjalizowanymi, nietrenowanymi** sieciami (`synthetic: true`, `training.trained: false`,
`model_version: 0.0.1-test`, nazwa „untrained, test only”). Służą wyłącznie do dowodu, że aplikacja
uruchamia każdą zgodną architekturę i odrzuca niezgodne (warstwa modelu przyjmuje dowolne L i układ cech; pipeline cech tylko własny); nigdy nie są przedstawiane jako modele wytrenowane,
a UI oznacza je jako modele testowe.

| Test (`backend/tests/test_exchangeability.py`) | Co dowodzi |
|---|---|
| `test_synthetic_packages_satisfy_the_contract[mlp_ranker L12, 9 cech]` | inna architektura, krótsze okno, podzbiór cech, układ BLF |
| `test_synthetic_packages_satisfy_the_contract[gru_ranker L36, odwrócony katalog]` | rekurencyjna sieć, dłuższe okno, permutacja cech |
| `test_synthetic_packages_satisfy_the_contract[tcn_ranknet L24]` | ta sama rodzina co model finalny, inna konfiguracja, układ BFL |
| `test_the_pipeline_serves_a_synthetic_package_of_its_own_layout` | pipeline cech przyjmuje pakiet o swoim układzie, odrzuca inną długość okna |
| `test_a_checkpoint_from_another_shape_is_refused` | niezgodny checkpoint/manifest → `ModelContractError` |

Dodatkowo każdy test sprawdza deterministyczność inferencji oraz odrzucenie wejścia o innej długości okna i innej liczbie cech.
Testy orkiestratora (`test_orchestrator.py`) uruchamiają pełne cykle na syntetycznym rynku z tożsamością pakietu TCN i podstawionymi wynikami; `test_session_refuses_another_model_package` sprawdza, że sesja założona z TCN odmawia wznowienia syntetycznym pakietem MLP.
