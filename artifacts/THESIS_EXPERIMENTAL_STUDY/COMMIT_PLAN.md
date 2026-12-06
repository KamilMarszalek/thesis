# Plan commitów — THESIS-EXPERIMENTAL-STUDY

**Wykonany 2026-12-06** za zgodą autora (commity conventional, jednolinijkowe, bez push) na gałęzi
`research/thesis-experimental-study`: C1 6e609fca, C2 487ded98, C3 0b1512ab, C4 f32ba070, C5 (ten plik).
Odstępstwo od planu: zamiast `.gitattributes` per katalog jeden plik w katalogu głównym (dodany w C1).
Wrześniowe modyfikacje 10 śledzonych plików pozostały niezacommitowane.

## 1. Cel i zasady

* **Cel:** zachować w historii gita kod i małe artefakty badania, żeby wynik pracy dało się odtworzyć i
  zacytować (hash commita). To jest **zapis badawczy**, nie integracja z produktem.
* **Nie integrować teraz z `main`.** `main` ma własną, zintegrowaną ścieżkę TCN (5a889eab „integrate
  cross-sectional TCN and scenario evaluation”), a model końcowy się nie zmienia. Kod badania odwołuje się do
  ścieżek bezwzględnych i ma pliki zamrożone hashem, sprawdzane w trakcie testu forward. Każdy refaktor pod
  `main` przed Look 2 (po 2027-10) złamałby te kontrole.
* **Pliki zamrożone zostają bajt w bajt.** Ich hashe są zapisane w stanach testu:
  * `forward_shadow.py` — sha a78717735f3c…, w `PIPELINE_FREEZE.json` i `states/S_*.json`;
  * `persist.py` — sha edd3b841…, w `PERSIST_FREEZE.json`;
  * moduły objęte `PROTOCOL_FREEZE.json`, sprawdzane przez `train.check_protocol`.

  Commit niczego w nich nie zmienia, ale nie wolno przy tej okazji ich formatować, lintować ani poprawiać
  końców linii.
* **Bez danych i ciężkich wyników w gicie:** parquet, pt, npy, `runs/` (14 GB), cache PERSIST.

## 2. Stan wyjściowy (zmierzony)

| Element | Stan |
|---|---|
| bieżąca gałąź | `research/forecasting-future-returns` @ d9bc8213 (ostatni commit 2026-09-08) |
| rozjazd z `main` | 22 commity tylko na gałęzi, 14 tylko na `main` |
| zmodyfikowane pliki śledzone (10) | `.gitignore`, `docs/decisions.md`, `pyproject.toml`, `uv.lock`, `research/analysis/windows.py`, `research/features/labels.py`, `research/models/dataset.py` + 3 testy. Daty 2026-09-08…09-30, sprzed badania, **nie należą do tego planu** (zob. pkt 7) |
| domknięcie importów kodu badania | 76 plików `research/**` (z importami kodu forward z worktree 50b8), z czego śledzone tylko 3 (`research/__init__.py`, `research/data/__init__.py`, `research/data/constants.py`). Lista: załącznik A |
| `research/tests/xsec/__init__.py` | nieśledzony, potrzebny testom |
| kod zewnętrzny (worktree Codexa, wizualizacje) | wszystkie pliki **nieśledzone** także w swoich worktree, więc dziś nie ma ich w żadnym commicie. Lista: pkt 4 |
| artefakty badania (`artifacts/THESIS_EXPERIMENTAL_STUDY`) | md/json/csv/jsonl/txt/log ≈ 6,5 MB; pdf/svg ≈ 2,3 MB; 3193 parquet + 17 pt (już ignorowane globalnie); 2 duże `.npy` w `benchmark/`; `runs/` 14 GB |

## 3. Gałąź

Proponuję osobną gałąź od bieżącego HEAD, bez przełączania plików roboczych:

```powershell
git switch -c research/thesis-experimental-study
```

`git switch -c` zostawia wszystkie niezacommitowane zmiany w katalogu roboczym, w tym 10 wrześniowych
modyfikacji. Do commitów trafia tylko to, co jawnie dodasz ścieżkami. **Nie używaj `git add -A` ani `git add .`**:
w katalogu jest dużo nieśledzonego kodu innych programów, na przykład `research/alloc`, `research/meta_tb`,
`paper_trading/`.

Alternatywa: commitować na `research/forecasting-future-returns`. Odradzam, bo ta gałąź ma inny temat
(wrześniowe prace nad etykietami/oknami).

## 4. Commity (kolejność)

Każdy commit dodaje pliki wyłącznie ścieżkami. Kolejność jest taka, że po każdym commicie importy już
zacommitowanych modułów rozwiązują się w repozytorium.

### C1 — moduły bazowe xsec, z których korzysta badanie

Pliki z załącznika A spoza `research/thesis_experimental_study`, `research/tests/xsec` i
`research/tcn_*` (34 pliki):

* `research/xsec/` (19);
* `research/xsec_ranking/` (3);
* `research/alloc/` (3);
* `research/funding_aware/` (3);
* `research/port_opt/` (2);
* `research/scripts/{build_xsec4_targets,freeze_final0,run_xsec2,run_xsec3}.py`.

Uwaga: wchodzą tylko pliki z domknięcia, a nie całe katalogi `research/alloc` itd. Pozostałe pliki tych
programów nie są potrzebne badaniu i zostają nieśledzone. To osobna decyzja.

Komunikat: `chore(research): add xsec modules required by the thesis experimental study`

### C2 — warstwa TCN L24 (ablacja wejść i model końcowy 2026)

`research/tcn_input_ablation/{__init__,common,evaluate,variants}.py`,
`research/tcn_l24_final_2026/{backtest,causal_execution,evaluate_causal_execution,prepare,regime}.py`.

`research/tcn_l24_final_2026/__init__.py` nie istnieje (pakiet przestrzeni nazw), więc go nie dodawaj.

Komunikat: `chore(research): add TCN L24 ablation and final-2026 modules used by the study`

### C3 — kod zewnętrzny jako kopia referencyjna (vendoring z manifestem SHA)

Kopie do nowego katalogu `research/vendor_frozen/`. Kod badania **nadal ładuje oryginały** spod ścieżek
bezwzględnych i nie jest przepinany, bo pliki zamrożone. Kopie służą tylko jako zapis, który da się porównać
hashem.

| Źródło | Plik | sha256 (prefiks) |
|---|---|---|
| `.codex/worktrees/tcn_history_ablation/.../xsec_tcn_history_ablation/` | `models.py` | 6cba152c02273966 |
| j.w. | `losses.py` | 43a92b7b4a938b95 |
| `.codex/worktrees/xsec-tcn-l24-causal-sequence-repair1/.../xsec_tcn_l24_causal_sequence_repair1/` | `sequences.py` | 06ae267002363660 |
| `.codex/visualizations/2026/10/20/.../xsec_tcn_l24_control_completion_replication1/` (kod) | `economic_helpers.py` | dd0ade73532f44d7 |
| `.codex/worktrees/50b8/thesis/forward/` | `run_forward.py`, `download_forward.py`, `monthly_scores/*.py`, `append_only/*.py` (15 plików, 163 KB) | do policzenia przy kopiowaniu |

W katalogu dodaj `MANIFEST.json`: ścieżka źródłowa, sha256 pełny, data kopii. Dodaj też krótkie `README.md`
mówiące, że to zapis, a nie kod wykonywany.

Komunikat: `chore(research): vendor frozen external sources referenced by the thesis study`

Wariant oszczędny: zamiast kopii tylko `MANIFEST.json` z hashami. Słabszy, bo worktree Codexa i katalog
`visualizations` mogą zniknąć, a wtedy hash nie wystarczy do odtworzenia.

### C4 — pakiet badania i testy

* `research/thesis_experimental_study/*.py` (27 plików, bez `__pycache__`);
* `research/tests/xsec/__init__.py`;
* `research/tests/xsec/test_thesis_experimental_study.py`;
* `research/tests/xsec/test_thesis_persist.py`;
* `research/tests/xsec/test_forward_shadow.py`.

Pozostałe testy w `research/tests/xsec/` należą do innych programów i nie wchodzą.

Komunikat: `feat(research): add thesis experimental study pipeline (phases 0-9, PERSIST-1, FORWARD-SHADOW-1)`

### C5 — małe artefakty badania

Najpierw zagnieżdżony `.gitignore` w `artifacts/THESIS_EXPERIMENTAL_STUDY/`. Nie zmieniaj root `.gitignore`:
ma niezacommitowane zmiany z września, które pomieszałyby się z tym commitem.

```gitignore
# wyniki ciężkie i odtwarzalne; *.parquet i *.pt są już ignorowane globalnie
runs/
*.npy
followup/persist/cache/
__pycache__/
```

Potem dodaj katalog `artifacts/THESIS_EXPERIMENTAL_STUDY` ścieżką. Git pominie ignorowane pliki. Wejdzie
≈ 9 MB:

* 22 dokumenty i rejestry z poziomu głównego;
* `specs/`, `queue/*.ledger.jsonl`, `analysis/`, `audit/`, `inputs/`, `preflight/`;
* `figures/` (pdf/svg/csv);
* `eval/` i `benchmark/` bez parquet/npy;
* `followup/` (protokoły, FREEZE, runbook, bramki G1–G4, `states/`, `authorizations/`, PERSIST csv/json);
* `logs/`, `logs_*.txt`.

Ten `COMMIT_PLAN.md` też może wejść.

Komunikat: `docs(research): add thesis experimental study artifacts (reports, registry, figures, freezes)`

Opcjonalnie wyłącz z commita `logs/` i `logs_*.txt` (≈ 0,5 MB). Są dowodem przebiegu, ale bez wartości
merytorycznej.

### Późniejsze commity (miesięczne, opcjonalnie)

Test forward jest append-only. Po każdym zapieczętowanym miesiącu dochodzą nowe pliki json i csv
(`months/<M>/*.json`, `states/S_<M>.json`, `authorizations/<M>.json`), a istniejące się nie zmieniają. Pasuje
to do gita: jeden commit na miesiąc,
`docs(research): seal forward-shadow month <M>`.

Predykcje miesięczne (parquet) zostają poza gitem. Ich sha256 są w stanach, więc commit stanu wiąże je
kryptograficznie.

## 5. Czego nie commitować

* `artifacts/THESIS_EXPERIMENTAL_STUDY/runs/` — 14 GB checkpointów, predykcji i krzywych.
* Wszystkie parquet: ≈ 0,6 GB w `eval/`, `followup/`, `benchmark/`. Kopię bezpieczeństwa (np. dysk zewnętrzny
  albo release asset) zrób osobno. Hashe parquet z `followup/forward_shadow/` są w stanach.
* `data/raw`, `data/processed` — już ignorowane.
* Artefakty zewnętrzne, do których kod sięga po ścieżce:
  * replikacja 2,6 GB w `.codex/visualizations/...`;
  * `50b8/artifacts/forward1`, `forward_monthly_score_builder0`, `forward_append_only_semantics_repair0`;
  * oryginalny plik regime w worktree `tcn_ranknet`.

  Ich SHA są w plikach FREEZE badania. W gicie wystarczy wzmianka w `vendor_frozen/README.md`.
* Inne nieśledzone programy z katalogu roboczego (`research/meta_tb`, `research/ohlcv_*`, `paper_trading/`,
  `.w0f/`, `.w0t/`, `ANTIGRAVITY_*` itd.).
* Ścieżka `SCRATCH` w `forward_shadow.py`: wskazuje katalog tymczasowy sesji i jest używana tylko w trybie
  `--dry`. Zostaje bez zmian (plik zamrożony). Odnotuj to w README.

## 6. Kontrola przed każdym commitem

```powershell
.venv\Scripts\python.exe -m pytest research/tests/xsec/test_thesis_experimental_study.py research/tests/xsec/test_thesis_persist.py research/tests/xsec/test_forward_shadow.py -q
```

Oczekiwane: 70 passed.

```powershell
git diff --cached --stat
```

Sprawdź, że wchodzą wyłącznie pliki z danego kroku i że nie ma w nich `.env` ani plików > 1 MB.

```powershell
git diff --cached --name-only | Select-String -Pattern "\.(parquet|pt|npy|zip)$|\.env"
```

Oczekiwane: brak wyników.

```powershell
(Get-FileHash research/thesis_experimental_study/forward_shadow.py).Hash.Substring(0,12).ToLower()
```

Oczekiwane: `a78717735f3c`.

**Końce linii (ważne dla hashy).** Pliki mają CRLF, a repozytorium ma `core.autocrlf=true`. Git zapisze je
z LF. Checkout na Windows odda CRLF i ten sam hash, ale checkout na Linux/WSL da LF i **inny hash** niż zapisany
w FREEZE i stanach. Dlatego w C4 dodaj `research/thesis_experimental_study/.gitattributes` z linią `*.py -text`.
Analogicznie dodaj `.gitattributes` w `research/vendor_frozen/` (C3). Wtedy bajty w gicie są identyczne z
zamrożonymi. Moduły z C1/C2 też są objęte hashami (`PROTOCOL_FREEZE.json`, `module_at(..., expected_sha)`).
Dla nich najprościej dodać na górze tych commitów root-level `.gitattributes` z wpisami ścieżek
(`research/xsec/*.py -text` itd.); to nowy plik, nie koliduje z wrześniowymi zmianami.

Po C5 sprawdź jeszcze świeży checkout gałęzi (np. `git worktree add` w katalogu tymczasowym): czy pakiet się
importuje i testy przechodzą. Testy nie czytają danych, więc powinny przejść bez `data/`.

## 7. Decyzje dla Ciebie

1. **Wykonanie:** wykonujesz komendy sam albo znosisz ograniczenie „bez git add/commit” dla kroków C1–C5,
   wtedy wykonam je ja, bez `push`.
2. **Nazwa gałęzi:** `research/thesis-experimental-study` (propozycja) albo inna.
3. **Vendoring (C3):** pełne kopie (zalecane) albo tylko manifest SHA.
4. **Wrześniowe modyfikacje 10 śledzonych plików:** zostawić niezacommitowane (domyślnie), zacommitować
   osobno na `research/forecasting-future-returns` albo porzucić. Nie są częścią badania. Badanie nie
   importuje `research/analysis/windows.py`, `research/features/labels.py` ani `research/models/dataset.py`
   (nie ma ich w domknięciu importów).
5. **Logi** w C5: tak (domyślnie) albo nie.
6. **Push:** nie jest częścią planu. Ewentualnie osobno, gdy zdecydujesz, że gałąź ma trafić na zdalne
   repozytorium.
7. **Integracja z `main`:** po Look 2 (≈ 2027-11), jeśli w ogóle. Wtedy osobny PR z refaktorem: usunięcie
   ścieżek bezwzględnych, przepięcie na `research/vendor_frozen` albo moduły `main`.

## Załącznik A — domknięcie importów (76 plików; T = śledzony, U = nieśledzony)

Wygenerowane statycznie (AST) z ziaren: `research/thesis_experimental_study/*.py`, 3 testy badania oraz kod
`forward/` z worktree 50b8. Ten kod jest ładowany przez `sys.path`, a jego importy `research.*` rozwiązują się
w tym repozytorium. Moduły ładowane dynamicznie (`module_at`, `spec_from_file_location`) są w pkt 4 (C3).

```text
T research/__init__.py
U research/alloc/__init__.py
U research/alloc/mapping.py
U research/alloc/target_contract.py
T research/data/__init__.py
T research/data/constants.py
U research/funding_aware/__init__.py
U research/funding_aware/contract.py
U research/funding_aware/features.py
U research/port_opt/__init__.py
U research/port_opt/engine.py
U research/scripts/build_xsec4_targets.py
U research/scripts/freeze_final0.py
U research/scripts/run_xsec2.py
U research/scripts/run_xsec3.py
U research/tcn_input_ablation/__init__.py
U research/tcn_input_ablation/common.py
U research/tcn_input_ablation/evaluate.py
U research/tcn_input_ablation/variants.py
U research/tcn_l24_final_2026/backtest.py
U research/tcn_l24_final_2026/causal_execution.py
U research/tcn_l24_final_2026/evaluate_causal_execution.py
U research/tcn_l24_final_2026/prepare.py
U research/tcn_l24_final_2026/regime.py
U research/tests/xsec/test_forward_shadow.py
U research/tests/xsec/test_thesis_experimental_study.py
U research/tests/xsec/test_thesis_persist.py
U research/thesis_experimental_study/__init__.py
U research/thesis_experimental_study/analysis.py
U research/thesis_experimental_study/audit.py
U research/thesis_experimental_study/build_inputs.py
U research/thesis_experimental_study/common.py
U research/thesis_experimental_study/compare.py
U research/thesis_experimental_study/confirm.py
U research/thesis_experimental_study/data.py
U research/thesis_experimental_study/econ.py
U research/thesis_experimental_study/evaluate.py
U research/thesis_experimental_study/figures.py
U research/thesis_experimental_study/final.py
U research/thesis_experimental_study/forward_shadow.py
U research/thesis_experimental_study/freeze.py
U research/thesis_experimental_study/labels.py
U research/thesis_experimental_study/losses.py
U research/thesis_experimental_study/make_figures.py
U research/thesis_experimental_study/models.py
U research/thesis_experimental_study/orchestrate.py
U research/thesis_experimental_study/persist.py
U research/thesis_experimental_study/phase7.py
U research/thesis_experimental_study/plan.py
U research/thesis_experimental_study/registry.py
U research/thesis_experimental_study/ridge.py
U research/thesis_experimental_study/select.py
U research/thesis_experimental_study/tables.py
U research/thesis_experimental_study/train.py
U research/xsec/__init__.py
U research/xsec/blend.py
U research/xsec/bookprobe.py
U research/xsec/contract.py
U research/xsec/deployment.py
U research/xsec/economics.py
U research/xsec/funding_events.py
U research/xsec/futures.py
U research/xsec/holdout.py
U research/xsec/klines.py
U research/xsec/magnitude.py
U research/xsec/metrics.py
U research/xsec/panel.py
U research/xsec/persistence.py
U research/xsec/sizing.py
U research/xsec/slow.py
U research/xsec/tracking.py
U research/xsec/universe.py
U research/xsec/vision.py
U research/xsec_ranking/__init__.py
U research/xsec_ranking/batcher.py
U research/xsec_ranking/contract.py
U research/tests/xsec/__init__.py   (dodany ręcznie: pakiet testów)
```
