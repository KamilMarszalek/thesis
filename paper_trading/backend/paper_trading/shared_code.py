"""Identity of the production code the application imports, recorded with every session.

The strategy runs on the repository's own packages (`crypto_quant`, `research.serving`), imported
in place. The report gives each module's SHA-256 over its text with line endings normalised to
LF, so a Windows checkout, a Linux checkout and the Docker image of one commit report the same.
"""

import hashlib
import importlib
from pathlib import Path

from paper_trading import REPO_ROOT  # noqa: F401  (the checkout the modules are imported from)

MODULES = (
    "crypto_quant.universe.membership",
    "crypto_quant.portfolio.sleeves.persistence",
    "crypto_quant.portfolio.sleeves.sizing",
    "crypto_quant.portfolio.sleeves.xsec_weights",
    "crypto_quant.portfolio.sleeves.b3_signals",
    "crypto_quant.portfolio.sleeves.trend",
    "crypto_quant.execution.book_tracking",
    "crypto_quant.accounting.funding.observed",
    "research.serving.tcn_features",
    "research.serving.tcn_model",
)


def module_sha256(name):
    path = Path(importlib.import_module(name).__file__)
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def report():
    return {name: module_sha256(name) for name in MODULES}
