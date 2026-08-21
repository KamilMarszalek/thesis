import json

import pandas as pd

from research.scripts.aggregate_results import build_table, flatten_report, flatten_sweep

METRICS = {
    "total_return": 0.484,
    "cagr": 0.221,
    "annualized_volatility": 0.407,
    "sharpe": 0.693,
    "sortino": 0.969,
    "max_drawdown": -0.366,
    "calmar": 0.603,
    "win_rate": 0.554,
    "profit_factor": 1.461,
    "turnover": 111.0,
    "n_trades": 56,
    "avg_holding_bars": 218.7,
    "exposure": 0.706,
    "n_bars": 17351,
    "sharpe_in_market": 0.947,
}


def _write_report(path, strategy, p_lo=0.45, p_hi=0.55, metrics=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "symbol": "BTCUSDT-1h",
                "strategy": strategy,
                "config": {
                    "p_lo": p_lo,
                    "p_hi": p_hi,
                    "commission_bps": 10.0,
                    "slippage_bps": 5.0,
                    "test_start": "2024-01-01",
                    "test_end": "2024-07-01",
                    "features_hash": "f9c02031",
                },
                "metrics": metrics or METRICS,
                "n_time_gaps": 0,
            }
        ),
        encoding="utf-8",
    )


class TestFlattenReport:
    def test_it_carries_identity_config_and_every_metric(self, tmp_path):
        path = tmp_path / "backtests" / "w3_2024H1" / "BTCUSDT-1h" / "buy_and_hold.json"
        _write_report(path, "buy_and_hold")

        row = flatten_report(path)

        assert row["window_id"] == "w3_2024H1"
        assert row["symbol"] == "BTCUSDT-1h"
        assert row["strategy"] == "buy_and_hold"
        assert row["p_hi"] == 0.55
        assert row["features_hash"] == "f9c02031"
        for name, value in METRICS.items():
            assert row[name] == value

    def test_a_plain_backtest_above_the_floor_is_admissible(self, tmp_path):
        path = tmp_path / "backtests" / "w3_2024H1" / "BTCUSDT-1h" / "buy_and_hold.json"
        _write_report(path, "buy_and_hold")

        assert flatten_report(path)["admissible"] is True

    def test_a_plain_backtest_below_the_floor_is_inadmissible(self, tmp_path):
        path = tmp_path / "backtests" / "w3_2024H1" / "BTCUSDT-1h" / "lstm_0.45_0.55.json"
        _write_report(path, "lstm_0.45_0.55", metrics={**METRICS, "n_trades": 4, "exposure": 0.02})

        assert flatten_report(path)["admissible"] is False

    def test_the_frozen_thresholds_are_marked_frozen(self, tmp_path):
        path = tmp_path / "backtests" / "w3_2024H1" / "BTCUSDT-1h" / "lstm_0.45_0.55.json"
        _write_report(path, "lstm_0.45_0.55")

        assert flatten_report(path)["variant"] == "frozen"

    def test_any_other_thresholds_on_a_test_span_came_from_the_validation_sweep(self, tmp_path):
        path = tmp_path / "backtests" / "w3_2024H1" / "BTCUSDT-1h" / "lstm_0.4_0.6.json"
        _write_report(path, "lstm_0.4_0.6", p_lo=0.40, p_hi=0.60)

        assert flatten_report(path)["variant"] == "val_selected"

    def test_baselines_are_never_labelled_as_selected(self, tmp_path):
        path = tmp_path / "backtests" / "w3_2024H1" / "BTCUSDT-1h" / "rsi_30_70.json"
        _write_report(path, "rsi_30_70", p_lo=0.40, p_hi=0.60)

        assert flatten_report(path)["variant"] == "frozen"


class TestFlattenSweep:
    def test_one_row_per_grid_point_carrying_its_admissibility(self, tmp_path):
        path = tmp_path / "backtests" / "w1_2023H1" / "BTCUSDT-1h" / "sweep.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "symbol": "BTCUSDT-1h",
                    "config": {
                        "commission_bps": 10.0,
                        "slippage_bps": 5.0,
                        "test_start": "2022-07-01",
                        "test_end": "2023-01-01",
                        "features_hash": "f9c02031",
                    },
                    "baselines": [],
                    "grid": [
                        {"p_lo": 0.45, "p_hi": 0.55, "metrics": METRICS, "admissible": True},
                        {"p_lo": 0.50, "p_hi": 0.65, "metrics": METRICS, "admissible": False},
                    ],
                    "n_time_gaps": 0,
                }
            ),
            encoding="utf-8",
        )

        rows = flatten_sweep(path)

        assert len(rows) == 2
        assert [row["admissible"] for row in rows] == [True, False]
        assert all(row["split"] == "val" for row in rows)
        assert all(row["variant"] == "sweep" for row in rows)
        assert rows[0]["strategy"] == "lstm_0.45_0.55"

    def test_baselines_are_emitted_as_val_span_rows_not_sweep_points(self, tmp_path):
        path = tmp_path / "backtests" / "w1_2023H1" / "BTCUSDT-1h" / "sweep.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "symbol": "BTCUSDT-1h",
                    "config": {
                        "commission_bps": 10.0,
                        "slippage_bps": 5.0,
                        "test_start": "2022-07-01",
                        "test_end": "2023-01-01",
                        "features_hash": "f9c02031",
                    },
                    "baselines": [
                        {"strategy": "buy_and_hold", "metrics": METRICS},
                        {
                            "strategy": "sma_crossover_24_168",
                            "metrics": {**METRICS, "n_trades": 3, "exposure": 0.01},
                        },
                    ],
                    "grid": [],
                    "n_time_gaps": 0,
                }
            ),
            encoding="utf-8",
        )

        rows = flatten_sweep(path)
        by_strategy = {row["strategy"]: row for row in rows}

        assert len(rows) == 2
        assert all(row["split"] == "val" for row in rows)
        assert all(row["variant"] == "frozen" for row in rows)
        assert all(row["variant"] != "sweep" for row in rows)
        assert all(row["p_lo"] is None and row["p_hi"] is None for row in rows)
        assert by_strategy["buy_and_hold"]["admissible"] is True
        assert by_strategy["sma_crossover_24_168"]["admissible"] is False


class TestBuildTable:
    def test_it_gathers_every_window_and_marks_the_split(self, tmp_path):
        for window in ["w1_2023H1", "w2_2023H2"]:
            for strategy in ["buy_and_hold", "lstm_0.45_0.55"]:
                _write_report(
                    tmp_path / "backtests" / window / "BTCUSDT-1h" / f"{strategy}.json",
                    strategy,
                )

        table = build_table(tmp_path)

        assert len(table) == 4
        assert set(table["window_id"]) == {"w1_2023H1", "w2_2023H2"}
        assert set(table["split"]) == {"test"}

    def test_the_table_is_sorted_deterministically(self, tmp_path):
        for window in ["w2_2023H2", "w1_2023H1"]:
            _write_report(
                tmp_path / "backtests" / window / "BTCUSDT-1h" / "buy_and_hold.json",
                "buy_and_hold",
            )

        first = build_table(tmp_path)
        second = build_table(tmp_path)

        pd.testing.assert_frame_equal(first, second)
        assert list(first["window_id"]) == ["w1_2023H1", "w2_2023H2"]

    def test_a_tie_on_every_identity_column_keeps_the_grid_order(self, tmp_path):
        # Two grid points landing on the same (p_lo, p_hi) - exactly the bug this table has to
        # survive - tie on every IDENTITY_COLUMNS field (window_id, symbol, split, variant,
        # strategy, p_lo, p_hi). The file is also NOT already in sorted order on disk: the
        # 0.50/0.65 point is written first, so a missing sort (or an unstable one, for the tied
        # pair) would leave rows in an order this test does not expect.
        path = tmp_path / "backtests" / "w1_2023H1" / "BTCUSDT-1h" / "sweep.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "symbol": "BTCUSDT-1h",
                    "config": {
                        "commission_bps": 10.0,
                        "slippage_bps": 5.0,
                        "test_start": "2022-07-01",
                        "test_end": "2023-01-01",
                        "features_hash": "f9c02031",
                    },
                    "baselines": [],
                    "grid": [
                        {"p_lo": 0.50, "p_hi": 0.65, "metrics": METRICS, "admissible": True},
                        {
                            "p_lo": 0.45,
                            "p_hi": 0.55,
                            "metrics": {**METRICS, "sharpe": 0.693},
                            "admissible": True,
                        },
                        {
                            "p_lo": 0.45,
                            "p_hi": 0.55,
                            "metrics": {**METRICS, "sharpe": 0.111},
                            "admissible": False,
                        },
                    ],
                    "n_time_gaps": 0,
                }
            ),
            encoding="utf-8",
        )

        table = build_table(tmp_path)

        # "lstm_0.45_0.55" sorts before "lstm_0.5_0.65", so the tied pair moves ahead of the
        # untied point - proving a sort happened at all.
        assert list(table["strategy"]) == ["lstm_0.45_0.55", "lstm_0.45_0.55", "lstm_0.5_0.65"]
        # Within the tied pair, only a stable sort keeps them in the order the grid listed them;
        # an unstable sort is free to swap them.
        assert list(table["admissible"]) == [True, False, True]
        assert list(table["sharpe"]) == [0.693, 0.111, 0.693]
