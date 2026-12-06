# FORWARD-SHADOW-1 — instrukcja miesięczna (runbook)

Protokół: `FORWARD_SHADOW_PROTOCOL.md` (zamrożony: `FORWARD_SHADOW_FREEZE.json`).
Kod: `research/thesis_experimental_study/forward_shadow.py` (zamrożony: `forward_shadow/PIPELINE_FREEZE.json`).
Wyniki: `followup/forward_shadow/` (bramki `gates/`, stan startowy `bootstrap/` + `states/S_2026-10.json`,
miesiące `months/<M>/`, stany `states/S_<M>.json`, looki `LOOK_1.json`, `LOOK_2.json`).
Wszystkie pliki są tworzone wyłącznie raz (exclusive create); żaden zapieczętowany miesiąc nie jest przeliczany.

## Kolejność dla miesiąca M (od 2026-11)

Miesiąc M jest oceniany dopiero po zapieczętowaniu predykcji M+1, bo etykiety M (`execution_72h`) wymagają
danych do 4. dnia M+1. Każdy krok sieciowy i każdy odczyt danych M wymaga **jawnej autoryzacji autora** dla M.

| Krok | Polecenie (z `C:\Users\kamil\thesis`, `.venv`) | Warunek |
|---|---|---|
| 1. pobranie spot/perp/funding M | `python C:/Users/kamil/.codex/worktrees/50b8/thesis/forward/download_forward.py M` | autoryzacja M; sieć (Bash bez sandboxa) |
| 2. pobranie metryk BTC/ETH M | `python -m research.thesis_experimental_study.forward_shadow download-metrics M --authorized M` | autoryzacja M; sieć |
| 3. etap 1 miesiąca M | `python -m research.thesis_experimental_study.forward_shadow predict M --authorized <lista do M>` | etap 1 miesiąca M−1 (lub S_2026-10) |
| 4. etap 2 miesiąca M−1 | `python -m research.thesis_experimental_study.forward_shadow evaluate M-1 --authorized <lista do M>` | etap 1 M i M−1, stan S_(M−2) |

`--authorized` to lista wszystkich miesięcy od 2026-11 do najnowszego odczytywanego (np. `2026-11,2026-12`).

Przykład: po zakończeniu listopada → kroki 1–3 dla 2026-11. Po zakończeniu grudnia → kroki 1–3 dla 2026-12, potem
krok 4 dla 2026-11 (S_2026-11). Ostatni miesiąc testu (2027-10) wymaga danych 2027-11 tylko do etykiet.

Look 1 (opisowy) po zapieczętowaniu 2027-04: `... forward_shadow decide 1`.
Look 2 (decyzyjny) po zapieczętowaniu 2027-10: `... forward_shadow decide 2` → reguła (a) dolna granica ΔIC > −0,005
(bootstrap 336 h, 2000, ziarno 0) i (b) Sharpe SLEEVE pretendenta ≥ inkumbent − 0,10; wynik jest rekomendacją,
decyzja o zamianie modelu należy do autora.

## Co robi kod (skrót)

* **Wejścia M:** uniwersum `holdout.universe_members` (z kontrolą skrótu części deweloperskiej), cechy spot
  `holdout.build_panel` z rozbiegiem 1464 h, metryki rynkowe `regime.engineer` (prefiks < 2026-11 musi być bitowo
  równy zamrożonemu plikowi), wiersz u − 48 h, okna `sequences.build_windows` (zweryfikowany plik), `input_ready`
  = VALID i ≥ 20 aktywów w godzinie.
* **Predykcje M:** wszystkie ramiona z checkpointów sprawdzanych z `FORWARD_SHADOW_FREEZE.json`; ENS5 = średnia
  z-score 5 ziaren w godzinie; Ridge — współczynniki odtworzone z zamrożonych danych treningowych w6 (G2 dowodzi
  bitowej zgodności z zamrożonymi predykcjami).
* **Ocena M:** etykiety `execution_72h` (dane do M_end + 4 dni), IC godzinowy (≥ 20 aktywów), replay V1 ciągły od
  2026-01-01 do M_end (okres 2026-01…10 = rozbieg), dzienne stopy SLEEVE/STANDALONE, porównanie widoku
  wcześniejszych miesięcy z zapieczętowanymi (raport, bez przeliczania), TREND z segmentów FORWARD-1, jeśli dostępny.

## Znane własności (z bramek i próby generalnej)

* Bramki G1–G4 na 2026-01…10: wejścia, predykcje, replay i etykiety odtworzone bitowo (różnica 0,0).
* Wydłużenie replayu o miesiąc zmienia wcześniejsze stopy dzienne o ≤ 1e-17 (szum ULP) — miesiące są
  pieczętowane, więc nie wpływa to na wynik testu.
* Próba generalna na scratch (start udawany 2026-09): predykcje ramion budowane miesięcznie różnią się od
  predykcji z jednego przebiegu o ≤ 3e-7 (float32 na GPU zależy od składu partii), IC godzinowy identyczny, stopy
  dzienne ≤ 7,7e-12. To jest szum numeryczny, nie różnica metodologiczna.
* Luki danych (brak archiwum dnia metryk, brak świec): kod zatrzymuje się, jeśli brak pliku nie jest zapisany
  w manifeście pobrania jako brak u dostawcy (HTTP 404); decyzję o uzupełnieniu (np. REST) podejmuje autor.
