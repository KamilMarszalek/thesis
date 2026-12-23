"""Application configuration: operational settings only.

Strategy parameters are *not* configured here. They come from the model package's approved
strategy file and are checked against the shared research constants at start-up.

Precedence: defaults < JSON file named by PT_CONFIG < environment variables PT_<FIELD>.
"""

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from paper_trading import APP_ROOT, REPO_ROOT

# Checkout that holds the research archives (data/raw) and artefacts; another worktree can point
# at the main checkout with PT_DATA_ROOT instead of copying the data.
DATA_ROOT = Path(os.environ.get("PT_DATA_ROOT") or REPO_ROOT)
RAW = DATA_ROOT / "data" / "raw"


def _dirs(*parts: str) -> list[str]:
    return [str(RAW / p) for p in parts]


class ArchiveSources(BaseModel):
    """Read-only research archives (Binance Vision), in source-precedence order (first wins)."""

    spot_1d: list[str] = Field(
        default_factory=lambda: _dirs(
            "xsec0/spot_1d",
            "holdout1/spot_1d",
            "forward1/2026-09/spot_1d",
            "forward1/2026-10/spot_1d",
        )
    )
    spot_1h: list[str] = Field(
        default_factory=lambda: _dirs(
            "xsec1/spot_1h",
            "holdout1/spot_1h",
            "forward1/2026-09/spot_1h",
            "forward1/2026-10/spot_1h",
        )
    )
    perp_1h: list[str] = Field(
        default_factory=lambda: _dirs(
            "xsec2/klines",
            "holdout1/um_klines",
            "forward1/2026-09/um_klines",
            "forward1/2026-10/um_klines",
            "forward1/2026-10/um_klines_rest_gapfill",
        )
    )
    funding: list[str] = Field(
        default_factory=lambda: _dirs(
            "xsec2/funding",
            "holdout1/funding",
            "forward1/2026-09/funding",
            "forward1/2026-10/funding",
        )
    )
    metrics: list[str] = Field(
        default_factory=lambda: _dirs("binance_metrics", "tcn_l24_final_metrics")
    )
    # Last instant the archives are known to be complete; live data starts after it.
    complete_until: str = "2026-11-01T00:00:00Z"


class BinanceSettings(BaseModel):
    spot_base: str = "https://api.binance.com"
    futures_base: str = "https://fapi.binance.com"
    vision_base: str = "https://data.binance.vision"
    timeout_seconds: float = 20.0
    max_retries: int = 4
    backoff_seconds: float = 1.0
    # Fraction of the published request-weight limit the client may use per minute.
    weight_budget_fraction: float = 0.5
    user_agent: str = "paper-trading-research-client/0.1"


class Settings(BaseModel):
    mode: Literal["live", "replay", "demo"] = "live"
    var_dir: str = str(APP_ROOT / "var")
    db_path: str = ""
    market_dir: str = ""
    model_package: str = str(APP_ROOT / "model_packages" / "tcn_l24_deterministic_pre2026")
    session_id: str = ""
    initial_capital: float = 10_000.0
    device: str = "cpu"
    torch_threads: int = 1
    host: str = "127.0.0.1"
    port: int = 8000
    # Host headers the API answers (TrustedHostMiddleware): a DNS-rebound page carries its own name and is refused.
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost"])
    frontend_port: int = 5173
    log_level: str = "INFO"
    # Cycle timing: wait `grace` after the candle close, retry data until `deadline`.
    cycle_grace_seconds: int = 90
    data_retry_seconds: int = 60
    execution_deadline_minutes: int = 50
    # Session start: "next_hour" or an ISO timestamp on the hour.
    session_start: str = "next_hour"
    archives: ArchiveSources = Field(default_factory=ArchiveSources)
    binance: BinanceSettings = Field(default_factory=BinanceSettings)
    run_scheduler: bool = True

    def model_post_init(self, _: object) -> None:
        var = Path(self.var_dir)
        if not self.db_path:
            self.db_path = str(var / "paper_trading.sqlite3")
        if not self.market_dir:
            self.market_dir = str(var / "market")


def _coerce(value: str, current: object) -> str | int | float | list[str]:
    if isinstance(current, list):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(current, bool):
        return value.lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def load_settings(**overrides: object) -> Settings:
    data: dict[str, object] = {}
    config = os.environ.get("PT_CONFIG")
    if config:
        data.update(json.loads(Path(config).read_text(encoding="utf-8")))
    defaults = Settings()
    for name in Settings.model_fields:
        env = os.environ.get(f"PT_{name.upper()}")
        if env is not None and not isinstance(getattr(defaults, name), BaseModel):
            data[name] = _coerce(env, getattr(defaults, name))
    data.update({k: v for k, v in overrides.items() if v is not None})
    return Settings.model_validate(data)
