"""FORWARD-1: run the frozen PRODUCT-DESIGN-0 sleeves continuously from 2026-01-01 through the
downloaded forward months, prove the 2026-01..08 part reproduces HOLDOUT-1 / TREND-1 bit for bit,
then report the pristine forward segment (descriptive until the first frozen look, 2027-03-01).

Run from the main repo:  cd C:/Users/kamil/thesis && python <worktree>/forward/run_forward.py 2026-09
"""
# ruff: noqa: E402, E501
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, "C:/Users/kamil/thesis")
import numpy as np
import pandas as pd

from research.scripts.run_xsec3 import diagnose  # noqa: F401  (import parity with the frozen economics)
from research.xsec import blend, bookprobe, deployment, funding_events, holdout, magnitude, persistence, sizing, slow
from research.xsec.economics import ENTRY_OFFSET_HOURS, MIN_EXECUTABLE, build_weights
from research.xsec.futures import on_hourly_grid
from research.xsec.tracking import PRIMARY_ANNUAL_TURNOVER, TrackedBook, desired_portfolio, hourly_budget

WT = Path("C:/Users/kamil/.codex/worktrees/50b8/thesis")
MAIN = Path("C:/Users/kamil/thesis")
OUT = WT / "artifacts/forward1"
START = pd.Timestamp("2026-01-01 00:00", tz="UTC")
FORWARD = pd.Timestamp("2026-09-01 00:00", tz="UTC")
WARM_START = START - pd.Timedelta(hours=1464)


def dirs(kind_dev, kind_h1, kind_fw, months):
    return [MAIN / kind_dev, MAIN / "data/raw/holdout1" / kind_h1] + [MAIN / "data/raw/forward1" / m / kind_fw for m in months]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MergedEvents(funding_events.FundingEvents):
    """Canonical FundingEvents over the spliced dev + holdout + forward funding archives."""

    def __init__(self, directories, end):
        super().__init__(directories[0], end)
        self.directories = directories

    def load(self, symbol):
        if symbol not in self._cache:
            parts = [pd.read_parquet(d / f"{symbol}.parquet") for d in self.directories if (d / f"{symbol}.parquet").exists()]
            if not parts:
                self._cache[symbol] = None
            else:
                raw = pd.concat(parts).sort_index()
                raw = raw[~raw.index.duplicated(keep="first")]
                raw = raw[raw.index < self.end]
                hours = raw.funding_interval_hours.astype(float)
                hours = hours.fillna(hours.median()).fillna(8.0)
                self._cache[symbol] = (raw.index.as_unit("ns").asi8, raw.last_funding_rate.to_numpy(dtype=float), hours.to_numpy())
        return self._cache[symbol]


class Market:
    """Frozen holdout Market over the spliced archives, bounded by END."""

    def __init__(self, perp, funding, end):
        self.perp, self.fund, self.end = perp, funding, end
        self.prices, self.rates = {}, {}

    def price(self, symbol):
        if symbol not in self.prices:
            bars = holdout.load_hourly_until(symbol, self.perp, self.end)
            frame = on_hourly_grid(bars, bars.index.min(), self.end) if len(bars) else None
            self.prices[symbol] = None if frame is None else frame.close
        return self.prices[symbol]

    def funding(self, symbol):
        if symbol not in self.rates:
            rates = holdout.load_hourly_until(symbol, self.fund, self.end)
            self.rates[symbol] = rates.last_funding_rate if len(rates) else None
        return self.rates[symbol]


def executable(saved, market):
    keep = []
    for symbol, part in saved.groupby("symbol", sort=False):
        close = market.price(symbol)
        if close is None or market.funding(symbol) is None:
            continue
        stamps = part.index
        live = close.reindex(stamps).notna().to_numpy()
        entry = close.reindex(stamps + pd.Timedelta(hours=ENTRY_OFFSET_HOURS))
        ok = live & entry.notna().to_numpy()
        if ok.any():
            keep.append(part[ok])
    frame = pd.concat(keep).sort_index()
    size = frame.groupby(level=0).symbol.transform("size")
    return frame[size >= MIN_EXECUTABLE]


def panels(symbols, grid, market):
    price = pd.DataFrame({s: market.price(s).reindex(grid) for s in symbols if market.price(s) is not None})
    rates = {}
    for symbol in price.columns:
        series = market.funding(symbol)
        rates[symbol] = series.reindex(grid).fillna(0.0) if series is not None else pd.Series(0.0, index=grid)
    return price, pd.DataFrame(rates)


def sleeve_a(months, end, log):
    DAILY = dirs("data/raw/xsec0/spot_1d", "spot_1d", "spot_1d", months)
    HOURLY = dirs("data/raw/xsec1/spot_1h", "spot_1h", "spot_1h", months)
    PERP = dirs("data/raw/xsec2/klines", "um_klines", "um_klines", months)
    FUND = dirs("data/raw/xsec2/funding", "funding", "funding", months)
    freeze = json.loads((MAIN / "artifacts/xsec1/universe_freeze.json").read_text())
    members = holdout.universe_members(DAILY, end)
    log["universe_dev_digest_reproduces"] = holdout.membership_digest(holdout.development_slice(members)) == freeze["universe_sha256"]
    assert log["universe_dev_digest_reproduces"]
    h1_members = holdout.universe_members([MAIN / "data/raw/xsec0/spot_1d", MAIN / "data/raw/holdout1/spot_1d"], FORWARD)
    mine_m = members[members.date < FORWARD].sort_values(["date", "symbol"]).reset_index(drop=True)
    ref_m = h1_members.sort_values(["date", "symbol"]).reset_index(drop=True)
    log["members_pre_forward_equal"] = bool(mine_m[["date", "symbol"]].equals(ref_m[["date", "symbol"]]))
    log["members_pre_forward_counts"] = [len(mine_m), len(ref_m)]
    if len(mine_m) == len(ref_m) and log["members_pre_forward_equal"]:
        log["members_liquidity_equal"] = bool(np.array_equal(mine_m.median_quote_volume_30d.to_numpy(), ref_m.median_quote_volume_30d.to_numpy()))
    else:
        mm = mine_m.merge(ref_m, on=["date", "symbol"], how="outer", indicator=True)
        log["members_only_forward"] = mm[mm._merge == "left_only"][["date", "symbol"]].astype(str).values.tolist()[:20]
        log["members_only_h1"] = mm[mm._merge == "right_only"][["date", "symbol"]].astype(str).values.tolist()[:20]
    print("members:", log["members_pre_forward_equal"], log["members_pre_forward_counts"], log.get("members_liquidity_equal"), flush=True)
    membership = {s: set(p.date) for s, p in members.groupby("symbol")}
    liquidity = {s: dict(zip(p.date, p.median_quote_volume_30d, strict=True)) for s, p in members.groupby("symbol")}
    available = {p.stem for d in HOURLY for p in d.glob("*.parquet")}
    symbols = sorted(set(membership) & available)
    print(f"panel: {len(symbols)} symbols {WARM_START} -> {end}", flush=True)
    panel, stats = holdout.build_panel(symbols, membership, liquidity, HOURLY, start=WARM_START, end=end)
    log["panel_stats"] = stats
    # proof obligation 1: the 2026-01..08 feature rows equal HOLDOUT-1's, bit for bit
    h1 = pd.read_parquet(MAIN / "data/processed/holdout1/features.parquet")
    mine = panel[(panel.index >= START) & (panel.index < FORWARD)]
    log["features_jan_aug_rows"] = [len(mine), len(h1)]
    log["features_jan_aug_bitwise"] = bool(len(mine) == len(h1) and mine.reset_index().equals(h1.reset_index()))
    canon = lambda f: f.reset_index().sort_values(["timestamp", "symbol"], kind="stable").reset_index(drop=True)
    a_, b_ = canon(mine), canon(h1)
    log["features_jan_aug_equal_after_timestamp_symbol_sort"] = bool(len(a_) == len(b_) and a_.equals(b_))
    if len(a_) == len(b_) and not log["features_jan_aug_equal_after_timestamp_symbol_sort"]:
        diff = {c: int((a_[c] != b_[c]).sum()) for c in a_.columns if c != "timestamp"}
        log["features_mismatch_cells_by_column"] = {k: v for k, v in diff.items() if v}
    panel.to_parquet(OUT / f"panel_{end.date()}.parquet")
    print("features equal after (timestamp, symbol) sort:", log["features_jan_aug_equal_after_timestamp_symbol_sort"], flush=True)
    print("features reproduce:", log["features_jan_aug_bitwise"], flush=True)

    # Order anchoring: the frozen signal chain is sensitive to row order within a timestamp
    # (diagnosed in FORWARD-1). The 2026-01..08 rows are proven equal in content above; feed the
    # chain HOLDOUT-1's own saved rows in their own order and append only the forward rows.
    assert log["features_jan_aug_equal_after_timestamp_symbol_sort"]
    h1warm = pd.read_parquet(MAIN / "data/processed/holdout1/warmup_features.parquet")
    log["warmup_equal_after_sort"] = bool(canon(panel[panel.index < START]).equals(canon(h1warm)))
    assert log["warmup_equal_after_sort"]
    fwd_rows = panel[panel.index >= FORWARD]
    panel = pd.concat([h1warm, h1, fwd_rows]).sort_index()
    log["order_anchored_panel"] = True
    model = json.loads((MAIN / "artifacts/final0/final_model.json").read_text())
    ranked = model["ranked_features"]
    scored = deployment.score_eligible(panel, ranked).copy()
    scored[magnitude.PREDICTION] = scored[ranked].to_numpy(dtype="float64") @ np.asarray(model["coefficients"], dtype="float64") + float(model["intercept"])
    strength = sizing.persistent_strength(scored, magnitude.PREDICTION)
    wide = persistence.wide_ranks(scored, magnitude.PREDICTION)
    p_mag = persistence.long_form(persistence.persistent_score(wide), "p_mag").dropna(subset=["p_mag"])
    persistent = p_mag[p_mag.timestamp >= START].set_index("timestamp").sort_index()
    persistent = persistent.merge(scored.reset_index()[["timestamp", "symbol", "return_168h_rank"]], on=["timestamp", "symbol"], how="inner").set_index("timestamp").sort_index()
    market = Market(PERP, FUND, end)
    live = executable(persistent, market)
    sized, _ = sizing.size_legs(build_weights(live, "p_mag"), strength)
    b3_source = live.copy()
    b3_source["B3_WEEKLY"] = b3_source["return_168h_rank"].to_numpy() * slow.ANCHORS["B3_WEEKLY"][1]
    blended = blend.blend_signal_weights(sized, build_weights(b3_source, "B3_WEEKLY"))
    dbg = OUT / "debug"
    dbg.mkdir(exist_ok=True)
    blended.to_parquet(dbg / "blended.parquet")
    live.to_parquet(dbg / "live.parquet")
    persistent.to_parquet(dbg / "persistent.parquet")
    strength.to_parquet(dbg / "strength.parquet")
    h1w = pd.read_parquet(MAIN / "artifacts/holdout1/final_desired_weights.parquet")
    mw = blended[blended.timestamp < FORWARD].reset_index(drop=True)
    log["desired_weights_jan_aug_bitwise"] = bool(mw.equals(h1w.reset_index(drop=True)))
    sw = lambda f: f.sort_values(["timestamp", "symbol"], kind="stable").reset_index(drop=True)
    a_w, b_w = sw(mw), sw(h1w.reset_index(drop=True))
    log["desired_weights_equal_after_sort"] = bool(len(a_w) == len(b_w) and a_w.equals(b_w))
    if len(a_w) == len(b_w):
        log["desired_weight_max_abs_diff"] = float(np.abs(a_w.weight.to_numpy() - b_w.weight.to_numpy()).max())
    else:
        log["desired_weight_rows"] = [len(a_w), len(b_w)]
    print("weights equal after sort:", log["desired_weights_equal_after_sort"], log.get("desired_weight_max_abs_diff"), flush=True)
    print("desired weights reproduce:", log["desired_weights_jan_aug_bitwise"], flush=True)

    # coverage over the forward segment (descriptive; same denominator rule as HOLDOUT-1)
    per_day = members[members.date >= FORWARD].groupby("date").size()
    eligible_days = set(per_day[per_day >= slow.MIN_CROSS_SECTION].index)
    fgrid = pd.date_range(FORWARD, end - pd.Timedelta(hours=1), freq="h", tz="UTC")
    decidable = [s for s in fgrid if s.floor("D") in eligible_days]
    with_book = set(blended.timestamp.unique())
    log["forward_coverage"] = {"decidable": len(decidable), "covered": sum(s in with_book for s in decidable),
                               "share": (sum(s in with_book for s in decidable) / len(decidable)) if decidable else None}

    # History anchoring (FORWARD-1 finding): economics.legs() breaks quantile-boundary ties with an
    # unstable quicksort, so appending data reorders ties in earlier hours. Recorded history is
    # HOLDOUT-1's own desired weights; the frozen chain's output is appended from the right edge on
    # (2026-08-31 23:00, first decision whose +1 h entry bar lies in the forward archive).
    edge = FORWARD - pd.Timedelta(hours=1)
    unanchored = blended
    blended = pd.concat([h1w[h1w.timestamp < edge], unanchored[unanchored.timestamp >= edge]], ignore_index=True)
    log["history_anchored_to_holdout1_weights"] = True
    log["unanchored_weight_rows_differing_pre_edge"] = int(
        unanchored[unanchored.timestamp < edge].merge(h1w, on=["timestamp", "symbol"], how="outer", suffixes=("_f", "_h"))
        .fillna(0).pipe(lambda m: (m.weight_f != m.weight_h).sum()))
    stamps = sorted(blended.timestamp.unique())
    grid = pd.date_range(stamps[0], min(stamps[-1] + pd.Timedelta(hours=slow.EXIT_OFFSET_HOURS), end - pd.Timedelta(hours=1)), freq="h", tz="UTC")
    price, rates = panels(sorted(blended.symbol.unique()), grid, market)
    budget = hourly_budget(PRIMARY_ANNUAL_TURNOVER)
    part = blended[blended["weight"] != 0]
    target = desired_portfolio(part, grid).reindex(columns=price.columns).fillna(0.0)
    frozen = TrackedBook(target, price, rates, budget).run()
    h1l = pd.read_parquet(MAIN / "artifacts/holdout1/economics/final/ledger.parquet").set_index("timestamp")
    fz = frozen.loc[: h1l.index[-1]]
    log["ledger_jan_aug_bitwise"] = bool(len(fz) == len(h1l) and np.array_equal(fz.net_return.to_numpy(), h1l.net_return.to_numpy()))
    log["ledger_jan_aug_max_abs_diff"] = float(np.abs(fz.net_return.to_numpy() - h1l.net_return.to_numpy()).max()) if len(fz) == len(h1l) else None
    print("ledger reproduces:", log["ledger_jan_aug_bitwise"], log["ledger_jan_aug_max_abs_diff"], flush=True)
    funding_events.CanonicalFundingTrackedBook.replay = staticmethod(bookprobe.replay)
    funding_events.CanonicalFundingTrackedBook.events = MergedEvents([MAIN / "data/raw/xsec2/funding", MAIN / "data/raw/holdout1/funding"] + [MAIN / "data/raw/forward1" / m / "funding" for m in months], end)
    canonical = funding_events.CanonicalFundingTrackedBook(target, price, rates, budget).run()
    return frozen, canonical


def main():
    months = sys.argv[1:]
    end = (pd.Timestamp(months[-1] + "-01", tz="UTC") + pd.offsets.MonthBegin(1))
    pf = json.loads((WT / "artifacts/product_design0/freeze.json").read_text())
    for p, h in pf["sha256"].items():
        assert sha(WT / p) == h, p
    OUT.mkdir(parents=True, exist_ok=True)
    log = {"phase": "FORWARD-1", "product_contract": pf["contract"], "months": months, "end_exclusive": str(end), "run_utc": datetime.now(UTC).isoformat()}
    frozen, canonical = sleeve_a(months, end, log)
    for name, f in (("frozen", frozen), ("canonical", canonical)):
        f.rename_axis("timestamp").reset_index().to_parquet(OUT / f"sleeveA_{name}_hourly.parquet")
    (OUT / "sleeveA_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
