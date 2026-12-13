# Paper trading — TCN_L24

Symulowany handel (paper trading) strategią TCN_L24 na publicznych danych Binance. Backend FastAPI
(`backend/`), frontend React (`frontend/`), zamrożony pakiet modelu (`model_packages/`). Strategię liczy
pakiet `quant`; aplikacja nie składa zleceń i nie przyjmuje kluczy API. Symulator operuje na ciągłych
wagach portfelowych względem stałego kapitału odniesienia i nie wymusza giełdowych limitów minimalnego
nominału (`minNotional`) ani kroku wielkości zlecenia, więc nie gwarantuje wykonalności wszystkich
symulowanych transakcji w rzeczywistych warunkach giełdowych.

## Uruchomienie

```powershell
cd paper_trading; docker compose up --build
```

UI: <http://127.0.0.1:8080>, API: <http://127.0.0.1:8000/docs>; inne porty hosta: `PT_API_PORT`, `PT_WEB_PORT`.

Bez Dockera (Python 3.14 + uv, Node.js 22+):

```powershell
cd paper_trading\backend; uv sync; $env:PT_VAR_DIR = "..\var\live"; .venv\Scripts\python.exe -m paper_trading serve --port 8000
```

```powershell
cd paper_trading\frontend; npm ci; npm run build; npx vite preview --host 127.0.0.1 --port 4173
```

Historia startuje z archiwów w `data/raw` (katalog wskazuje `PT_DATA_ROOT`), resztę pobiera publiczne REST
Binance. Ustawienia `PT_*`: `backend/paper_trading/settings.py`; pozostałe komendy (replay, parity,
verify-model): `python -m paper_trading --help`.

## Testy

```powershell
cd paper_trading\backend; uv run ty check paper_trading tests; .venv\Scripts\python.exe -m pytest -q
```

```powershell
cd paper_trading\frontend; npm run typecheck; npm test; npm run e2e
```
