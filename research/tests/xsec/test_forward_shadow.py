"""Guard rails of the FORWARD-SHADOW-1 pipeline (no data is read)."""

import pandas as pd
import pytest

from research.thesis_experimental_study import forward_shadow as F


def test_months():
    assert F.bounds("2026-11") == (pd.Timestamp("2026-11-01", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC"))
    assert F.next_month("2026-12") == "2027-01"
    assert F.months_between("2026-11", "2027-02") == ["2026-11", "2026-12", "2027-01", "2027-02"]
    assert len(F.months_between(F.FIRST, F.LAST)) == 12


def test_forward_month_requires_authorization_before_any_read(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("raw data touched")

    monkeypatch.setattr(F.Path, "is_dir", boom)
    with pytest.raises(F.Refused):
        F.raw_dirs("2026-11")
    with pytest.raises(F.Refused):
        F.raw_dirs("2026-12", authorized=["2026-12"])  # 2026-11 is not authorized
    with pytest.raises(F.Refused):
        F.predict("2026-11", authorized=[])
    with pytest.raises(F.Refused):
        F.evaluate("2026-11", authorized=["2026-11"])  # labels need 2026-12 data
    with pytest.raises(F.Refused):
        F.regime_table("2026-11")


def test_reference_months_need_no_authorization():
    F.require("2026-10", [])
    with pytest.raises(F.Refused):
        F.require("2026-11", ["2026-12"])


def test_out_of_range_months_refused():
    with pytest.raises(F.Refused):
        F.predict("2026-10", authorized=["2026-10"])
    with pytest.raises(F.Refused):
        F.predict("2027-11", authorized=["2027-11"])
