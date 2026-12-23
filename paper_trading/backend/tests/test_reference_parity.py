"""Backtest / live parity on the real archives (skipped when the research data is absent).

Tolerances are the ones declared before implementation:
features bitwise; scores |d| <= 1e-4 and per-hour rank correlation >= 0.9999 (CPU vs the
archived GPU scores); signals, targets and ledger 1e-12 (bitwise expected); TREND and the
product 1e-12. Signals and the ledger are held to quant's batch run of the same session
(tests/batch_reference.py). The full-period checks (Jan-Oct 2026) are run by
`python -m paper_trading parity`.
"""

import numpy as np
import pandas as pd
import pytest
from paper_trading.engine.replay import run_replay
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.model.package import build_model, load_package
from paper_trading.parity import compare_blended
from paper_trading.settings import Settings
from paper_trading.strategy.features import FeaturePipeline
from paper_trading.strategy.prediction import SCORE, PredictionEngine
from paper_trading.strategy.trend import TrendEngine

from quant.nat import not_nat
from quant.universe import mechanical_exclusion
from tests import batch_reference
from tests import reference as ref

pytestmark = pytest.mark.reference_data
DATA = ref.MAIN / "data/processed/tcn_l24_final"


@pytest.fixture(scope="module")
def pipeline():
    settings = Settings(model_package=ref.MODEL_PACKAGE)
    package = load_package(settings.model_package)
    return (
        settings,
        package,
        FeaturePipeline(DirectoryMarketData(settings.archives), package.manifest),
    )


def test_one_hour_features_are_bitwise_the_archive(pipeline):
    _, _, fp = pipeline
    # Pre-2026-04-14 hour where frozen archive and corrected universe exclusions coincide.
    hour = pd.Timestamp("2026-03-15 10:00", tz="UTC")
    batch = fp.build(pd.DatetimeIndex([hour]))
    rows = pd.read_parquet(
        DATA / "final_rows.parquet", columns=["timestamp", "symbol", "input_ready"]
    )
    values = np.load(DATA / "final_source_values.npy", mmap_mode="r")
    windows = np.load(DATA / "final_window_indices.npy", mmap_mode="r")
    sel = rows.index[rows.timestamp == hour]
    archived = rows.loc[sel]
    assert archived.symbol.tolist() == batch.origins.symbol.tolist()
    assert (archived.input_ready.to_numpy() == batch.origins.ready.to_numpy()).all()
    expected = values[windows[sel[archived.input_ready.to_numpy()]]]
    assert batch.x.shape == expected.shape and np.array_equal(
        batch.x.view(np.uint32), expected.view(np.uint32)
    )


def test_day_block_features_equal_per_hour_builds(pipeline):
    _, _, fp = pipeline
    day = pd.date_range("2026-10-20", periods=24, freq="h", tz="UTC")
    block = fp.build(day)
    assert not (
        set(block.origins.symbol)
        & {"UUSDT", "CRCLBUSDT", "MSTRBUSDT", "NVDABUSDT", "SNDKBUSDT", "SPCXBUSDT"}
    )
    for hour in (day[0], day[13], day[23]):
        single = fp.build(pd.DatetimeIndex([hour]))
        keep = (block.origins.timestamp == hour).to_numpy()
        sliced = block.x[keep[block.origins.ready.to_numpy()]]
        assert (
            block.origins.loc[keep, ["symbol", "reason", "ready"]]
            .reset_index(drop=True)
            .equals(single.origins[["symbol", "reason", "ready"]].reset_index(drop=True))
        )
        assert np.array_equal(sliced.view(np.uint32), single.x.view(np.uint32))


def test_cpu_scores_match_the_archived_scores(pipeline):
    settings, package, fp = pipeline
    engine = PredictionEngine(build_model(package, threads=1), package.manifest)
    hours = pd.date_range("2026-03-15 08:00", periods=4, freq="h", tz="UTC")
    scored = engine.score(fp.build(hours))
    archived = pd.read_parquet(ref.PREDICTIONS, columns=["timestamp", "symbol", "score_TCN_L24"])
    both = scored.merge(archived, on=["timestamp", "symbol"], how="inner", validate="one_to_one")
    assert len(both) == len(scored) > 0
    assert float(np.abs(both[SCORE] - both.score_TCN_L24).max()) <= 1e-4
    corr = both.groupby("timestamp").apply(lambda g: g[SCORE].rank().corr(g.score_TCN_L24.rank()))
    assert float(corr.to_numpy().min()) >= 0.9999


def test_post_exclusion_october_features_and_scores_against_archive(pipeline):
    """Post-exclusion check: only UUSDT and active bStocks drop vs frozen archive; macro stays bitwise."""
    _, package, fp = pipeline
    hour = pd.Timestamp("2026-10-15 10:00", tz="UTC")
    batch = fp.build(pd.DatetimeIndex([hour]))
    rows = pd.read_parquet(
        DATA / "final_rows.parquet", columns=["timestamp", "symbol", "input_ready"]
    )
    values = np.load(DATA / "final_source_values.npy", mmap_mode="r")
    windows = np.load(DATA / "final_window_indices.npy", mmap_mode="r")
    archived = rows.loc[rows.timestamp == hour]
    dropped = {
        "UUSDT",
        "CRCLBUSDT",
        "MSTRBUSDT",
        "MUBUSDT",
        "NVDABUSDT",
        "SNDKBUSDT",
        "SPCXBUSDT",
    }
    assert set(archived.symbol) - set(batch.origins.symbol) == dropped
    assert set(batch.origins.symbol) - set(archived.symbol) == set()
    assert all(mechanical_exclusion(s) in {"stablecoin", "tokenized_equity"} for s in dropped)
    kept = archived.loc[~archived.symbol.isin(dropped)]
    assert kept.symbol.tolist() == batch.origins.symbol.tolist()
    assert (kept.input_ready.to_numpy() == batch.origins.ready.to_numpy()).all()
    expected = values[windows[kept.index[kept.input_ready.to_numpy()]]]
    assert batch.x.shape == expected.shape
    # Macro channels (indices 13..21) are independent of spot cross-section membership.
    assert np.array_equal(batch.x[:, :, 13:].view(np.uint32), expected[:, :, 13:].view(np.uint32))
    assert not np.array_equal(
        batch.x[:, :, :13].view(np.uint32), expected[:, :, :13].view(np.uint32)
    )

    engine = PredictionEngine(build_model(package, threads=1), package.manifest)
    scored = engine.score(batch)
    assert not (set(scored.symbol) & dropped)
    archived_scores = pd.read_parquet(
        ref.PREDICTIONS, columns=["timestamp", "symbol", "score_TCN_L24"]
    )
    both = scored.merge(
        archived_scores[archived_scores.timestamp == hour],
        on=["timestamp", "symbol"],
        how="inner",
        validate="one_to_one",
    )
    assert len(both) == len(scored) > 0
    assert float(both[SCORE].rank().corr(both.score_TCN_L24.rank())) >= 0.95


def test_app_replay_equals_the_quant_batch(tmp_path):
    """Full application engine on the archived scores vs quant's batch run of the same session."""
    start, end = pd.Timestamp("2026-10-01", tz="UTC"), pd.Timestamp("2026-10-03", tz="UTC")
    scored = ref.scored_tcn()
    orch = run_replay(
        Settings(var_dir=str(tmp_path), model_package=ref.MODEL_PACKAGE),
        not_nat(start),
        not_nat(end),
        db_path=tmp_path / "r.sqlite3",
        score_override=scored,
    )
    ledger = orch.db.frame("SELECT * FROM ledger ORDER BY stamp")
    prices, rates = ref.market(start - pd.Timedelta(hours=73))
    spot_closes = ref.spot_market(start)
    batch = batch_reference.run(
        scored[scored.index < end], prices, rates, start, end, spot_closes=spot_closes
    )
    book = batch.ledger
    assert len(ledger) == len(book) == 48
    for column in (
        "price",
        "funding",
        "cost",
        "traded",
        "forced_traded",
        "alpha",
        "gross",
        "net",
        "net_return",
        "tracking_error",
        "cash",
    ):
        np.testing.assert_allclose(
            ledger[column].to_numpy(dtype=float),
            book[column].to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
            err_msg=column,
        )
    for column in ("longs", "shorts", "forced_exits", "filled_orders", "blocked_orders"):
        assert (ledger[column].to_numpy() == book[column].to_numpy()).all(), column
    weights = orch.db.frame(
        "SELECT stamp, symbol, tcn_weight, momentum_weight, weight FROM signals "
        "WHERE weight IS NOT NULL AND weight != 0 AND COALESCE(applied, 1) = 1 ORDER BY stamp, symbol"
    )
    weights.insert(0, "timestamp", pd.to_datetime(weights.pop("stamp"), utc=True))
    report = compare_blended(weights, batch.blended)
    assert report["rows_reference"] > 0 and report["only_app"] == report["only_reference"] == 0
    assert all(c["max_abs"] <= 1e-12 and c["nan_mismatch"] == 0 for c in report["columns"].values())


def test_trend_prefix_equals_the_full_run(pipeline):
    settings, _, _ = pipeline
    from pathlib import Path

    daily = TrendEngine.load([Path(d) for d in settings.archives.spot_1d], ref.END)
    engine = TrendEngine("2025-01-01")
    start, cut = pd.Timestamp("2026-08-01", tz="UTC"), pd.Timestamp("2026-09-15", tz="UTC")
    full = engine.run(daily, not_nat(start), ref.END)
    prefix = engine.run(daily.loc[daily.date < cut], not_nat(start), not_nat(cut))
    np.testing.assert_allclose(
        prefix.daily.net.to_numpy(),
        full.daily.net.loc[full.daily.index < cut].to_numpy(),
        rtol=0,
        atol=1e-12,
    )


def test_as_of_guard_on_the_real_feature_pipeline(pipeline):
    """Features for hour h need data until h + 1h; under a clock at h + 1h they build, one hour earlier they are refused."""
    from paper_trading.market.sources import FutureReadError

    settings, package, _ = pipeline
    hour = pd.Timestamp("2026-10-15 10:00", tz="UTC")
    guarded = FeaturePipeline(
        DirectoryMarketData(settings.archives, as_of=lambda: not_nat(hour + pd.Timedelta(hours=1))),
        package.manifest,
    )
    plain = FeaturePipeline(DirectoryMarketData(settings.archives), package.manifest)
    a, b = guarded.build(pd.DatetimeIndex([hour])), plain.build(pd.DatetimeIndex([hour]))
    assert np.array_equal(a.x.view(np.uint32), b.x.view(np.uint32))
    early = FeaturePipeline(
        DirectoryMarketData(
            settings.archives, as_of=lambda: not_nat(hour + pd.Timedelta(minutes=59))
        ),
        package.manifest,
    )
    with pytest.raises(FutureReadError):
        early.build(pd.DatetimeIndex([hour]))


def test_as_of_guard_on_real_spot_vol_multipliers(pipeline):
    """Vol multipliers for book bar h only read spot closes up to h - 2h (closing at h - 1h)."""
    from paper_trading.market.reader import MarketReader
    from paper_trading.market.sources import FutureReadError

    settings, _, _ = pipeline
    hour = not_nat(pd.Timestamp("2026-10-15 10:00", tz="UTC"))
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    guarded = MarketReader(
        DirectoryMarketData(settings.archives, as_of=lambda: not_nat(hour - pd.Timedelta(hours=1)))
    )
    plain = MarketReader(DirectoryMarketData(settings.archives))
    a = guarded.spot_vol_multipliers(hour, symbols)
    b = plain.spot_vol_multipliers(hour, symbols)
    assert np.array_equal(a.to_numpy(), b.to_numpy())
    early = MarketReader(
        DirectoryMarketData(
            settings.archives, as_of=lambda: not_nat(hour - pd.Timedelta(hours=1, minutes=1))
        )
    )
    with pytest.raises(FutureReadError):
        early.spot_vol_multipliers(hour, symbols)
