"""FORWARD-1 download: pristine months after the PRODUCT-DESIGN-0 freeze, into data/raw/forward1.

Run from the main repo (cwd C:/Users/kamil/thesis) so the frozen parsers and relative data paths
resolve:  python <worktree>/forward/download_forward.py 2026-09
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, "C:/Users/kamil/thesis")
import pandas as pd  # noqa: E402

from research.data.constants import MAX_WORKERS  # noqa: E402
from research.xsec.futures import parse_funding  # noqa: E402
from research.xsec.klines import parse_zip  # noqa: E402
from research.xsec.vision import list_prefixes, session  # noqa: E402

WT = Path(__file__).resolve().parents[1]
DEST = Path("C:/Users/kamil/thesis/data/raw/forward1")
SPOT = "https://data.binance.vision/data/spot/monthly/klines"
FUTURES = "https://data.binance.vision/data/futures/um/monthly"
FREEZE = json.loads((WT / "artifacts/product_design0/freeze.json").read_text())


def fetch(symbol, kind, month, http):
    target = DEST / month / kind / f"{symbol}.parquet"
    if target.exists():
        return symbol, kind, "cached", []
    if kind == "spot_1d":
        url = f"{SPOT}/{symbol}/1d/{symbol}-1d-{month}.zip"
    elif kind == "spot_1h":
        url = f"{SPOT}/{symbol}/1h/{symbol}-1h-{month}.zip"
    elif kind == "um_klines":
        url = f"{FUTURES}/klines/{symbol}/1h/{symbol}-1h-{month}.zip"
    else:
        url = f"{FUTURES}/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"
    r = http.get(url, timeout=(5, 120))
    if r.status_code != 200:
        return symbol, kind, "missing", []
    try:
        frame = (parse_funding if kind == "funding" else parse_zip)(r.content)
    except (ValueError, OSError) as e:
        return symbol, kind, "unreadable", [str(e)]
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.astype("float64").to_parquet(target)
    return symbol, kind, "written", []


def main():
    month = sys.argv[1]
    assert pd.Timestamp(month + "-01", tz="UTC") >= pd.Timestamp("2026-09-01", tz="UTC"), "forward months only"
    http = session()
    spot = sorted(p.rstrip("/").split("/")[-1] for p in list_prefixes("data/spot/monthly/klines/", http))
    perp = sorted(p.rstrip("/").split("/")[-1] for p in list_prefixes("data/futures/um/monthly/klines/", http))
    spot, perp = [s for s in spot if s.endswith("USDT")], [s for s in perp if s.endswith("USDT")]
    plan = [(s, k) for s in spot for k in ("spot_1d", "spot_1h")] + [(s, k) for s in perp for k in ("um_klines", "funding")]
    print(len(spot), "spot", len(perp), "perp", len(plan), "requests")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        res = list(pool.map(lambda a: fetch(a[0], a[1], month, http), plan))
    f = pd.DataFrame(res, columns=["symbol", "kind", "status", "err"])
    summary = f.groupby(["kind", "status"]).size().unstack(fill_value=0).to_dict(orient="index")
    manifest = {"phase": "FORWARD-1 download", "month": month, "utc": datetime.now(UTC).isoformat(),
                "product_contract": FREEZE["contract"], "product_frozen_utc": FREEZE["frozen_utc"], "summary": summary}
    out = WT / "artifacts/forward1"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"download_manifest_{month}.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
