"""The parity report must fail when the compared ledgers are not the same hours and columns."""

import json
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from paper_trading.parity import _passes, compare_ledgers
from paper_trading.storage.db import Database
from paper_trading.strategy.trend import TrendEngine

from paper_trading import parity

HOURS = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")


def _ledger(values=(0.1, 0.2, 0.3), index=HOURS, column="net_return"):
    return pd.DataFrame({column: values}, index=index)


def test_equal_ledgers_pass():
    assert _passes(compare_ledgers(_ledger(), _ledger()), 1e-12)
    # Only this column may have gaps: hours whose funding history is incomplete.
    with_gap = _ledger((0.1, np.nan, 0.3), column="net_return_complete")
    assert _passes(compare_ledgers(with_gap, with_gap), 1e-12)


def test_gap_shared_by_both_ledgers_does_not_pass():
    with_gap = _ledger((0.1, np.nan, 0.3))
    assert not _passes(compare_ledgers(with_gap, with_gap), 1e-12)


def test_equal_instants_match_whatever_their_unit_and_time_zone_class():
    other = HOURS.tz_convert(ZoneInfo("UTC")).as_unit("ns")
    assert not other.equals(HOURS.as_unit("us"))  # what pandas says about the same instants
    assert _passes(compare_ledgers(_ledger(index=HOURS.as_unit("us")), _ledger(index=other)), 1e-12)


@pytest.mark.parametrize("hours", [[], [0, 0, 1]], ids=["empty", "repeated-hour"])
def test_ledgers_without_distinct_hours_are_refused(hours):
    ledger = _ledger(np.zeros(len(hours)), HOURS[hours])
    with pytest.raises(ValueError, match="hours"):
        compare_ledgers(ledger, ledger)


def test_ledgers_of_different_hours_are_refused():
    with pytest.raises(ValueError, match="hours"):
        compare_ledgers(_ledger(), _ledger(index=HOURS + pd.Timedelta(hours=1)))


def test_missing_column_is_refused():
    with pytest.raises(ValueError, match="net_return"):
        compare_ledgers(_ledger(column="price"), _ledger(), ["net_return"])


@pytest.mark.parametrize("other", [np.nan, np.inf, -np.inf])
def test_infinite_value_never_passes(other):
    columns = compare_ledgers(_ledger((0.1, np.inf, 0.3)), _ledger((0.1, other, 0.3)))
    assert columns["net_return"]["nan_mismatch"] == 1 and not _passes(columns, 1e-12)


def test_empty_comparison_does_not_pass():
    assert not _passes({}, 1e-12)


@pytest.mark.parametrize("shift", [0, 10], ids=["same-days", "shifted-days"])
def test_recorded_returns_must_belong_to_the_same_days(world, tmp_path, monkeypatch, shift):
    """Equal values recorded for other days are not a confirmation."""
    daily = TrendEngine.load([Path(d) for d in world.settings.archives.spot_1d], world.end)
    monkeypatch.setattr(TrendEngine, "load", lambda dirs, end: daily)
    net = TrendEngine("2025-01-01").run(daily, world.start, world.end).daily.net
    hours = pd.date_range(world.start, world.end, freq="h", inclusive="left")
    hourly = pd.DataFrame({"net_return": 0.001}, index=hours)
    (tmp_path / "_work").mkdir()
    recorded = pd.DataFrame({"date": net.index + pd.Timedelta(days=shift), "B_trend": net.array})
    recorded.to_parquet(tmp_path / "_work/daily_returns.parquet")
    equity = pd.DataFrame({"causal_tcn_sleeve_observed": 0.024}, index=net.index)
    equity["causal_tcn_product_observed"] = 0.669608 * 0.024 + 0.330392 * net
    equity.to_csv(tmp_path / "daily_equity.csv")
    ref = SimpleNamespace(
        START=world.start, END=world.end, EQUITY=tmp_path, V1=tmp_path, v1=lambda name: hourly
    )
    report = parity.stage_p6_p7(ref)  # ty: ignore[invalid-argument-type]
    assert net.abs().max() > 0
    assert report["P6"]["status"] == ("FAIL" if shift else "PASS")
    assert report["P7"]["status"] == "PASS"


def test_database_with_two_sessions_is_refused(tmp_path):
    path = tmp_path / "two.sqlite3"
    db = Database(path)
    db.migrate()
    with db.transaction() as conn:
        for session in ("A", "B"):
            conn.execute(
                "INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (session, *["2026-01-01T00:00:00Z"] * 11, "{}"),
            )
    with pytest.raises(RuntimeError, match="one session"):
        parity.stage_p5(parity, archive_db=path)


def test_report_never_mixes_stages_of_different_strategy_code(tmp_path, monkeypatch):
    monkeypatch.setattr(parity, "_reference", lambda: None)
    monkeypatch.setattr(parity, "stage_p6_p7", lambda ref: {"P6": {"status": "PASS"}})
    out = tmp_path / "report.json"
    parity.run(["P6P7"], out)
    parity.run(["P6P7"], out)  # the same code may update its own report
    report = json.loads(out.read_text(encoding="utf-8"))
    report["shared_code"]["quant.execution"] = "older"
    out.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit, match="another version"):
        parity.run(["P6P7"], out)
