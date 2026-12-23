"""Live paper trading for the TCN_L24 cross-sectional crypto strategy.

Simulation only: the application never places, signs or routes an order to any exchange.
"""

import sys
from pathlib import Path

__version__ = "0.2.0"

PACKAGE_ROOT = Path(__file__).resolve().parent
APP_ROOT = PACKAGE_ROOT.parents[1]  # .../paper_trading
REPO_ROOT = APP_ROOT.parent  # repository root containing `quant`


def ensure_shared_code_importable(repo_root: Path | str | None = None) -> None:
    """Put the repository's production packages on sys.path: they are imported, never copied."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    path = str(root)
    if path not in sys.path:
        sys.path.insert(0, path)


ensure_shared_code_importable()
