# `paper_trading/storage/` — SQLite Persistence

> [Root](../../../../README.md) / [paper_trading](../../../README.md) / [backend](../../README.md) / [paper_trading](../README.md) / **storage**

Low-level SQLite database layer storing session configuration, hourly cycles, model scores, portfolio positions, orders, trades, funding settlements, daily equity, and system events.

## Modules

| File | Responsibility |
|---|---|
| [`db.py`](db.py) | Database schema initialization, forward migrations, single-writer file locking (`WriterLock`), atomic transactions, and read-only connections for concurrent API queries. |

## See Also

- Cycle persistence helpers: [`../engine/persistence.py`](../engine/persistence.py)
- API read queries: [`../api/queries.py`](../api/queries.py)
- Storage & lock tests: [`../../tests/test_infrastructure.py`](../../tests/test_infrastructure.py)
