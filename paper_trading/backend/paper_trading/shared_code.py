"""SHA-256 fingerprint of the `quant` production modules imported by each session.

Hashes are computed over LF-normalised file bytes so Windows checkouts, Linux checkouts,
and Docker images built from the same commit produce identical digests.
"""

import hashlib
import importlib
from pathlib import Path

from paper_trading import REPO_ROOT  # noqa: F401  (ensures repository root is on sys.path)

MODULES = (
    "quant.universe",
    "quant.features",
    "quant.models.tcn",
    "quant.signals.persistence",
    "quant.signals.sizing",
    "quant.signals.cross_sectional",
    "quant.signals.trend",
    "quant.no_trade_band",
    "quant.execution",
    "quant.funding",
    "quant.metrics",
    "quant.nat",
)


def module_sha256(name: str) -> str:
    module = importlib.import_module(name)
    if module.__file__ is None:
        raise RuntimeError(f"{name} has no source file to hash")
    path = Path(module.__file__)
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def report() -> dict[str, str]:
    return {name: module_sha256(name) for name in MODULES}
