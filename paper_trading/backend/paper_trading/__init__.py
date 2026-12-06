"""Live paper trading for the TCN_L24 cross-sectional crypto strategy.

Simulation only: the application never places, signs or routes an order to any exchange.
"""

import sys
from pathlib import Path

__version__ = "0.1.0"

PACKAGE_ROOT = Path(__file__).resolve().parent
APP_ROOT = PACKAGE_ROOT.parents[1]  # .../paper_trading
REPO_ROOT = APP_ROOT.parent  # the research repository, which owns the `research` package


def ensure_research_importable(repo_root=None):
    """Put the research repository on sys.path so the shared strategy code is imported, not copied."""
    root = str(Path(repo_root) if repo_root else REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


ensure_research_importable()
