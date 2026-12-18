# `paper_trading/model/` — Model Contract & Package Loader

> [Root](../../../../README.md) / [paper_trading](../../../README.md) / [backend](../../README.md) / [paper_trading](../README.md) / **model**

Decouples the trading application from any single neural architecture. Defines the common model package contract, verifies checkpoint integrity at startup, and instantiates PyTorch models through a named architecture registry.

## Modules

| File | Responsibility |
|---|---|
| [`contract.py`](contract.py) | Schema dataclasses and validation rules for `manifest.json`, `strategy.json`, feature ordering, and score semantics. |
| [`package.py`](package.py) | Loads a frozen model package directory, verifies the `checkpoint.pt` SHA-256 digest, builds the network, and runs a smoke forward pass. |
| [`architectures.py`](architectures.py) | Decorator-based architecture registry (`@register`) and PyTorch inference adapter shielding callers from model-specific tensor layouts. |
| [`testing.py`](testing.py) | Synthetic model package builders used by architecture exchangeability tests. |

## See Also

- Frozen packages on disk: [`../../../model_packages/`](../../../model_packages/README.md)
- PyTorch network implementation: [`quant/models/`](../../../../quant/models/README.md)
- Exchangeability & contract tests: [`../../tests/test_exchangeability.py`](../../tests/test_exchangeability.py), [`../../tests/test_shared_code_and_contract.py`](../../tests/test_shared_code_and_contract.py)
