# IMPLEMENTATION_PROGRESS

Specyfikacja: `C:\Users\kamil\OneDrive\Desktop\PAPER_TRADING_APP_TASK.md`. Plan: `docs/IMPLEMENTATION_PLAN.md`. Audyt: `docs/EXISTING_SYSTEM_AUDIT.md`.
**Wznowienie po przerwie:** przeczytaj specyfikację, plan, ten plik (sekcja „Następny krok”), potem kontynuuj.
Zasady: bez `git add/commit/push`; nie modyfikować `research/*`, artefaktów, worktree Codex ani współdzielonego `.venv`.
Backend ma własne środowisko `paper_trading/backend/.venv` (uv, torch CPU). Sieć (Binance, npm) wymaga Basha z `dangerouslyDisableSandbox`.

## Dziennik

| Data (UTC) | Etap | Stan | Dowód |
|---|---|---|---|
| 2026-12-06 | Faza 0: audyt, plan, migawka chronionych plików | DONE | `docs/EXISTING_SYSTEM_AUDIT.md`, `docs/evidence/protected_snapshot_before.json` |
| 2026-12-06 | Vendor (5 plików, pin SHA-256), pakiet modelu, kontrakt, rejestr architektur | DONE | `backend/paper_trading/vendor`, `model/`, `model_packages/tcn_l24_repaired_final_pre2026` |
| 2026-12-06 | Feature Pipeline: tensory 1 godziny bitowo = archiwum `final_source_values.npy` | VERIFIED | skrypt próbny (68 originów, ready i tensory identyczne) |
| 2026-12-06 | P2: CPU vs archiwalne wyniki GPU, 5 dni × 24 h | VERIFIED | max abs 6.0e-7, min korelacja rang 1.0 (tol. 1e-4 / 0.9999) |
| 2026-12-06 | P3/P4: SignalEngine + PortfolioEngine + PaperBook godzina po godzinie vs V1 (I–X 2026) | VERIFIED bitowo | 194 517 wag blended, cel, 23 kolumny ledgera — wszystko bitowo równe |
| 2026-12-06 | P6/P7: TREND (`causal_trend.replay`) i produkt | VERIFIED | TREND max 1.0e-16, prefiks 8.7e-19; produkt max 1.3e-16, +21,70 % |
| 2026-12-06 | Klient Binance (REST+Vision), store, akwizycja, jakość danych | IMPLEMENTED; smoke test sieciowy OK | REST spot 1h 2026-10-15 = archiwum Vision bitowo; Vision metrics D-1 opublikowane do 13:00 D |
| 2026-12-06 | SQLite (migracje), orkiestrator, replay, runtime/scheduler, API FastAPI | IMPLEMENTED | — |
| 2026-12-06 | P5a: pełny silnik aplikacji (replay, wyniki archiwalne) vs `causal.simulate`, 168 h | VERIFIED | ledger max 3.3e-16 (kolejność rejestru symboli), liczniki identyczne |
| 2026-12-06 | Wydajność: reindex ms vs ns w MarketReader | FIXED | 8.7 s → 0.36 s na cykl |
| 2026-12-06 | Frontend: Vite+React+TS, TanStack Query/Table v9, Router, Tailwind v4, komponenty shadcn, ECharts, typy z OpenAPI, 6 widoków PL | IMPLEMENTED (tsc + build OK) | `frontend/src` |
| 2026-12-06 | Testy backendu (pytest): silniki, orkiestrator (restart = bieg ciągły bitowo, CATCH_UP, halt→PAUSED, idempotencja), API (tylko GET, 405, null zamiast 0), Binance (fałszywa sesja: paginacja, 429/5xx, 400 bez ponowień, throttling), store, akwizycja, scheduler, wymienność modelu, parytet na archiwach | VERIFIED | 64 passed (`backend/tests`) |
| 2026-12-06 | Naprawione błędy wykryte testami: atomowość cyklu (odtworzenie silników z SQLite po wyjątku), restore po haltcie, krawędź `causal_trend.replay` (start+MonthBegin == end → pusty segment; crash w ostatnim dniu miesiąca), `missing_prices` w świecie syntetycznym | FIXED | testy regresyjne w `test_engines.py`, `test_infrastructure.py`, `test_orchestrator.py` |
| 2026-12-06 | Replay października 2026 (model CPU) i na ocenach archiwalnych; `replay --resume` | DONE | `var/replay/replay_2026-10_{model,archive}.sqlite3` |
| 2026-12-06 | Parytet P1–P7 (`python -m paper_trading parity`) | P1–P4, P5a, P6, P7 PASS; P5b raportowany | `docs/evidence/parity.json` |
| 2026-12-06 | Frontend: Vitest/RTL 23 testy; Playwright 8 testów e2e w Chrome (desktop + mobile 390 px, brak przepełnienia) | VERIFIED | `frontend/src/**/*.test.tsx`, `frontend/e2e` |
| 2026-12-06 | Weryfikacja w przeglądarce (dane października): poprawione — klik wiersza rankingu, przepełnienie tabel Portfela, oznaczenie bazy replay (harmonogram wyłączony), konfiguracja architektury, etykiety PL zdarzeń/cech, sortowanie null, mobile | VERIFIED | zrzuty `docs/screenshots/replay-2026-10-*.png` |
| 2026-12-06 | Strażnik as-of: testy (rynek syntetyczny + prawdziwy pipeline cech: zegar 11:00 buduje, 10:59 → FutureReadError) | VERIFIED | `test_market.py::test_as_of_guard_refuses_reads_past_the_clock`, `test_reference_parity.py::test_as_of_guard_on_the_real_feature_pipeline` |
| 2026-12-06 | Docker: `docker compose config` OK; demon Docker Desktop nie działa — kontenerów nie uruchomiono (nie startowano Docker Desktop, by nie zabierać RAM równoległym eksperymentom) | BLOCKED (uruchomienie) | brak potoku `dockerDesktopLinuxEngine` |
| 2026-12-06 | Sesja live `S20261206T15Z-…` uruchomiona: sync spot 1d/1h, perp 1h, 73 archiwa metrics; rozgrzewanie czeka na zamknięcie świecy 14:00 | W TOKU | `var/live`, `/api/v1/system/status` |
| 2026-12-06 | Migawka chronionych plików `--verify`: 97 plików, 0 zmian; zmiany śledzone przez git = stan sprzed pracy | VERIFIED | `docs/evidence/protected_snapshot_verify.txt` |
| 2026-12-06 | Dokumentacja: ARCHITECTURE, MODEL_INTEGRATION, BACKTEST_LIVE_PARITY_REPORT, CAUSALITY_AND_REGRESSION_AUDIT, THESIS_INTEGRATION_GUIDE, README (główny i frontend) | DONE | `docs/`, `README.md`, `frontend/README.md` |
| 2026-12-06 | Pełne testy: pytest 66 passed, tsc 0 błędów, Vitest 25, Playwright 8; `live_check.py` + CLI `live-check` (nieuruchomione — brak predykcji live); FINAL_IMPLEMENTATION_REPORT (bez wyników live) | DONE | `var/pytest_full.log`, `docs/FINAL_IMPLEMENTATION_REPORT.md` |
| 2026-12-06 | Serwery podglądu zatrzymane przez aplikację o 15:16 UTC (przed pierwszym cyklem live). Rozgrzewanie zakończone 15:02 (READY). Restart 17:53: wznowienie sesji, cykle 15:00 i 16:00 jako CATCH_UP bez transakcji (po terminie), 22 zlecenia PENDING na wiersz 17:00 | VERIFIED (odtworzenie po restarcie na żywo) | `/api/v1/system/status`, `/api/v1/orders` |
| 2026-12-06 | **Pierwszy cykl LIVE** (świeca 17:00) wykonany automatycznie 18:01:42–18:01:49 UTC: uniwersum 53, ocenione 52, 22 zlecenia (wszystkie PARTIAL — budżet obrotu), kapitał 9 999,97 USDT; DEGRADED z powodu odrzuconej partii `SNDKBUSDT` (skrócona świeca Binance 2026-11-20 00:00) | VERIFIED | `/api/v1/system/status`, zrzuty `docs/screenshots/live-*.png` |
| 2026-12-06 | `live-check`: 76 godzin (WARMUP 73, CATCH_UP 2, PROSPECTIVE 1), origins identyczne, wyniki bitowo, 0/5 362 788 spóźnionych wierszy | PASS | `docs/evidence/live_check.json` |
| 2026-12-06 | UI przełączony na angielski i uproszczony (prośba użytkownika): panel boczny = logo + tytuł; nagłówek = tytuł widoku + jedna linia stanu (live: stan, ostatni cykl, odliczanie; replay/demo: znacznik i zakres zapisu); pasek cykli z legendą przeniesiony do Model & system; usunięte objaśnienia pod tytułami; trasy `/portfolio`, `/trades`, `/performance`, `/system` (`/model` → przekierowanie); format liczb en-US, daty „06 Dec 2026 17:00 UTC” | VERIFIED | tsc OK, Vitest 26 passed, Playwright 8 passed |
| 2026-12-06 | Poprawki czytelności po przeglądzie zrzutów: kolor znaku tylko dla wartości widocznie ≠ 0, etykiety osi bez „-0.0%”, ekspozycja z 1 miejscem po przecinku, „Last cycle” = czas zakończenia, etykiety osi wykresów nieprzycinane (margines + `containLabel`, `hideOverlap`); Playwright z `--bypass-lock` (blokada podglądu Vite 8) | VERIFIED | tsc 0, oxlint 0 błędów / 7 ostrzeżeń, Vitest 28, Playwright 8 (23,3 s), zrzuty live-* i replay-2026-10-* ponowione |
| 2026-12-06 | Pełny pytest po dodaniu `live_check.py` | PASS — 66 passed (230,4 s) | `backend/tests` |
| 2026-12-06 | Docker Compose (użytkownik uruchomił Docker Desktop): obrazy zbudowane (backend 3,24 GB, frontend 94,9 MB), stos na portach 8001/8080 (`PT_API_PORT` — port 8000 zajęty przez lokalną sesję); healthcheck healthy, uid 10001, nginx: zapisy 403, SPA 200; własna sesja live kontenera w wolumenie `paper-var`; rozgrzewanie zakończyło się o 19:04 UTC (73 h ocenione, stan `READY`, `/ready` 200; pierwszy cykl sesji kontenera wypada o 20:01:30 UTC); | VERIFIED | `docker compose ps`, FINAL_IMPLEMENTATION_REPORT §18 |
| 2026-12-06 | Podział kapitału TCN/TREND (prośba użytkownika; decyzje: edycja w UI, zmiana od następnego dnia UTC): migracja 2 `allocations`, `strategy/allocation.py`, orkiestrator liczy produkt i kwoty USDT podziałem danego dnia, `GET`/`PUT /api/v1/config/allocation` (409 dla bazy tylko do odczytu, 422 poza [0, 1]), nginx PUT tylko dla tego adresu, widok Configuration | VERIFIED | pytest 70 (w tym `test_allocation.py` 4), Vitest 30, Playwright 9; zapis/anulowanie/przecinek/zakres ręcznie na `tests.e2e_server --writable`; zrzuty `*-configuration.png` |
| 2026-12-06 | Wdrożenie na sesji live: restart 18:46, migracja 2, podział domyślny; drugi cykl LIVE 19:02:03 (52 ocenione, 22 zlecenia PARTIAL); `live-check` 77 h PASS (bitowo, 0/5 436 662 spóźnionych). Zapis podziału na sesji live NIE był testowany (odmowa uprawnień; sesja pozostaje na podziale domyślnym) | VERIFIED | `docs/evidence/live_check.json` |
| 2026-12-06 | FINAL_IMPLEMENTATION_REPORT §14/§17/§19/§20, BACKTEST_LIVE_PARITY_REPORT §5, CAUSALITY_AND_REGRESSION_AUDIT §9 uzupełnione o wyniki live | DONE | `docs/` |
| 2026-12-07 | Backend przeniesiony na `crypto_quant` + `research.serving` (prośba użytkownika: na main jedna wersja kodu): nowe punkty wejścia live w `crypto_quant` (uniwersum, `ObservedFunding`, godzina C13, replay TREND), usunięte kopie `research/*` i `vendor/`; referencją parity jest batch `crypto_quant`, V1 raportowany | VERIFIED | pytest backend 68, kanoniczne 566 (+2 skip), Vitest 30, build Docker; parity P1–P4, P5a, P6, P7 PASS (`docs/evidence/parity.json`) |

## W toku

- Sesja live działa dalej (cykl co godzinę o hh:01:30 UTC) — to proces ciągły, nie zadanie otwarte.

## Następny krok

Wszystkie 20 kryteriów akceptacji zweryfikowanych (łącznie z Docker Compose). Opcjonalnie: po kilku dniach
sesji ponowić `python -m paper_trading live-check` i zrzuty `live-*`.
