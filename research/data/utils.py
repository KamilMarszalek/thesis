from pathlib import Path

import pandas as pd


def get_spot_timestamp_unit(year: int, month: int) -> str:
    """Binance Vision Spot timestamps changed from ms to us in January 2025."""
    return "us" if (year, month) >= (2025, 1) else "ms"


def load_dataframes(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {file.stem: pd.read_parquet(file) for file in data_dir.glob("*.parquet")}
