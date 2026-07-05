from pathlib import Path

import pandas as pd


def load_dataframes(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {file.stem: pd.read_parquet(file) for file in data_dir.glob("*.parquet")}
