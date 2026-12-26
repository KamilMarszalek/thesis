"""The parity report must fail when the compared ledgers are not the same hours and columns."""

import json

import numpy as np
import pandas as pd
import pytest
from paper_trading.parity import _passes, compare_ledgers
from paper_trading.storage.db import Database

from paper_trading import parity

HOURS = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")


def _ledger(values=(0.1, 0.2, 0.3), index=HOURS, column="net_return"):
    return pd.DataFrame({column: values}, index=index)


def test_equal_ledgers_pass():
    assert _passes(compare_ledgers(_ledger(), _ledger()), 1e-12)
    with_gap = _ledger((0.1, np.nan, 0.3))
    assert _passes(compare_ledgers(with_gap, with_gap), 1e-12)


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
