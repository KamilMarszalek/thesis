import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def align_feature_sets(
    baseline_dir: Path,
    volume_profile_dir: Path,
    output_root: Path,
) -> None:
    baseline_paths = {path.name: path for path in baseline_dir.glob("*.parquet")}
    vp_paths = {path.name: path for path in volume_profile_dir.glob("*.parquet")}
    if baseline_paths.keys() != vp_paths.keys():
        raise ValueError(
            "Baseline and Volume Profile directories must contain the same Parquet files"
        )
    if not baseline_paths:
        raise ValueError("No feature Parquet files to align")

    baseline_out = output_root / "baseline"
    vp_out = output_root / "volume_profile"
    baseline_out.mkdir(parents=True, exist_ok=True)
    vp_out.mkdir(parents=True, exist_ok=True)

    for name in sorted(baseline_paths):
        baseline = pd.read_parquet(baseline_paths[name]).sort_index()
        volume_profile = pd.read_parquet(vp_paths[name]).sort_index()
        common_index = baseline.index.intersection(volume_profile.index, sort=False)
        if common_index.empty:
            raise ValueError(f"No common timestamps for {name}")

        baseline_aligned = baseline.loc[common_index]
        vp_aligned = volume_profile.loc[common_index]
        missing_baseline_columns = [
            column for column in baseline.columns if column not in volume_profile.columns
        ]
        if missing_baseline_columns:
            raise ValueError(
                f"VP variant {name} is missing baseline columns: {missing_baseline_columns}"
            )
        pd.testing.assert_frame_equal(
            baseline_aligned,
            vp_aligned[baseline.columns],
            check_exact=True,
            obj=f"shared baseline columns for {name}",
        )

        baseline_aligned.to_parquet(baseline_out / name)
        vp_aligned.to_parquet(vp_out / name)
        logger.info("Aligned %s to %d rows", name, len(common_index))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Align baseline and VP feature datasets.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--volume-profile", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/features_experiments"))
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    args = parse_args()
    align_feature_sets(args.baseline, args.volume_profile, args.output_root)
