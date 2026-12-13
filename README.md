# Praca inżynierska — System automatycznego handlu kryptowalutami (Deep Learning)

Prototypowy system wspomagania decyzji inwestycyjnych na rynku kryptowalut łączący przekrojowy model głębokiego uczenia (**TCN-RankNet**) z sygnałem tygodniowego momentum oraz dziennym sleevem trend-following, wraz z aplikacją **paper trading** (FastAPI + React).

## Struktura repozytorium

- [`quant/`](quant/) — bezstanowa biblioteka ilościowa (uniwersum, cechy TCN, model PyTorch, sygnały, wykonanie, funding, metryki).
- [`tests/`](tests/) — testy jednostkowe i niezmienników dla pakietu `quant/`.
- [`paper_trading/`](paper_trading/) — aplikacja paper trading live/replay (backend FastAPI + SQLite, frontend React, Docker Compose, zamrożony pakiet modelu).
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — mapa architektury, przepływ danych i opis każdego modułu.

*(Historyczne skrypty badawczo-audytowe W9 / C00–C17 są zachowane w historii gita pod tagiem `archive/w9-verification`.)*

## Szybki start

### Testy i jakość kodu (`quant`)

```powershell
uv sync --locked --dev
uv run ruff check quant tests
uv run ruff format --check quant tests
uv run ty check quant tests
uv run pytest -v tests
```

### Aplikacja Paper Trading

Szczegóły w [`paper_trading/README.md`](paper_trading/README.md):

```powershell
cd paper_trading
docker compose up --build
```
