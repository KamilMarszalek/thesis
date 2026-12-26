# `paper_trading/engine/` — Decision Orchestration & Replay

> [Root](../../../../README.md) / [paper_trading](../../../README.md) / [backend](../../README.md) / [paper_trading](../README.md) / **engine**

Core execution loop driving each hourly paper trading cycle (and daily spot trend step at UTC midnight) in both live mode and historical archive replay.

## Modules

| File | Responsibility |
|---|---|
| [`orchestrator.py`](orchestrator.py) | `Orchestrator`: manages session bootstrap/warm-up, resume compatibility checks (model package, strategy, mode and `trend_version`), hourly normal/catch-up cycles that wait for failed downloads, daily trend updates, and drawdown risk-halt transitions. |
| [`orders.py`](orders.py) | Pure, side-effect-free builders converting a `PaperBook` step into ledger, position, order, trade, and funding database rows. |
| [`persistence.py`](persistence.py) | Atomic SQLite write helpers used by `Orchestrator` to commit cycle outputs and rebuild state on restart. |
| [`replay.py`](replay.py) | Runs the exact live `Orchestrator` against historical Parquet archives under a deterministic `ReplayClock` into a standalone SQLite database. Refuses an end after `archives.complete_until`. |

## See Also

- Strategy adapters called by the orchestrator: [`../strategy/`](../strategy/README.md)
- SQLite storage layer: [`../storage/`](../storage/README.md)
- Orchestrator & order tests: [`../../tests/test_orchestrator.py`](../../tests/test_orchestrator.py), [`../../tests/test_orders.py`](../../tests/test_orders.py)
