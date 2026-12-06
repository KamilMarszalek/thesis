"""TCN_L24_FINAL_2026 adapter, stage R: market-regime features 2020-09-01 .. 2026-10-31.

Formulas are a verbatim copy of the original producer
  C:/Users/kamil/.codex/worktrees/cost_aware/thesis/research/xsec_rank_cost_aware_target1/download_metrics.py
  (download_and_process_symbol resample + engineer_market_features), which produced
  tcn_ranknet/.../market_regime_features.parquet (sha256 10b3b286…, the frozen TCN_L24_REPAIRED regime source).
Gate: the recomputed series must equal the original file BIT FOR BIT on its whole span (<= 2025-07-01 23:00).
Raw inputs: existing main zips 2020-09-01..2025-07-01 (read-only) + new zips 2025-07-02..2026-10-31 (CHECKSUM-verified,
written to data/raw/tcn_l24_final_metrics). No November file is requested.
"""
# ruff: noqa: E501
import hashlib
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

MAIN = Path('C:/Users/kamil/thesis')
OLD_RAW = MAIN / 'data/raw/binance_metrics'
NEW_RAW = MAIN / 'data/raw/tcn_l24_final_metrics'
OUT = MAIN / 'artifacts/tcn_l24_final_2026_equity1'
ORIGINAL = Path('C:/Users/kamil/.codex/worktrees/tcn_ranknet/thesis/data/processed/binance_metrics/market_regime_features.parquet')
URL = 'https://data.binance.vision/data/futures/um/daily/metrics/{s}/{s}-metrics-{d}.zip'
SYMBOLS = ['BTCUSDT', 'ETHUSDT']
OLD_DAYS = pd.date_range('2020-09-01', '2025-07-01', freq='D').strftime('%Y-%m-%d').tolist()
NEW_DAYS = pd.date_range('2025-07-02', '2026-10-31', freq='D').strftime('%Y-%m-%d').tolist()
REGIME = ['btc_oi_log_diff_24h', 'btc_oi_log_diff_168h', 'btc_retail_ratio_z_168h', 'btc_top_trader_ratio_z_168h', 'btc_sentiment_divergence_z',
          'btc_taker_ratio_24h', 'eth_oi_log_diff_24h', 'eth_retail_ratio_z_168h', 'metrics_available']


def sha(b):
    return hashlib.sha256(b).hexdigest()


def download(sess, s, d):
    p = NEW_RAW / s / f'{s}-metrics-{d}.zip'
    u = URL.format(s=s, d=d)
    rec = dict(symbol=s, date=d, url=u)
    if p.exists():
        raise FileExistsError(p)
    r = sess.get(u, timeout=(5, 60))
    c = sess.get(u + '.CHECKSUM', timeout=(5, 60))
    rec['http'] = r.status_code
    if r.status_code != 200:
        return rec
    rec['provider_checksum'] = c.text.split()[0] if c.status_code == 200 else None
    rec['sha256'] = sha(r.content)
    rec['checksum_match'] = rec['sha256'] == rec['provider_checksum']
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('xb') as fh:
        fh.write(r.content)
    return rec


def read_zip(path):
    content = path.read_bytes()
    zf = zipfile.ZipFile(io.BytesIO(content))
    return pd.read_csv(zf.open(zf.namelist()[0]))


def hourly(symbol, paths):
    # verbatim: download_and_process_symbol (minus network)
    dfs = []
    for p in paths:
        try:
            dfs.append(read_zip(p))
        except Exception:
            pass
    full = pd.concat(dfs, ignore_index=True)
    full["create_time"] = pd.to_datetime(full["create_time"], utc=True).dt.as_unit("ns")
    full = full.drop_duplicates(subset=["create_time"]).sort_values("create_time").set_index("create_time")
    return full.resample("1h").last()


def engineer(btc_df, eth_df):
    # verbatim: engineer_market_features (minus the file write)
    feats = pd.DataFrame(index=btc_df.index)
    btc_oi = btc_df["sum_open_interest_value"].astype(float).replace(0.0, np.nan)
    log_diff_24 = np.log(btc_oi / btc_oi.shift(24)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feats["btc_oi_log_diff_24h"] = log_diff_24.clip(-2.0, 2.0)
    log_diff_168 = np.log(btc_oi / btc_oi.shift(168)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feats["btc_oi_log_diff_168h"] = log_diff_168.clip(-3.0, 3.0)
    btc_retail = btc_df["count_long_short_ratio"].astype(float)
    retail_mean = btc_retail.rolling(168, min_periods=24).mean()
    retail_std = btc_retail.rolling(168, min_periods=24).std().replace(0.0, np.nan)
    feats["btc_retail_ratio_z_168h"] = ((btc_retail - retail_mean) / retail_std).fillna(0.0).clip(-3.0, 3.0)
    btc_top = btc_df["sum_toptrader_long_short_ratio"].astype(float)
    top_mean = btc_top.rolling(168, min_periods=24).mean()
    top_std = btc_top.rolling(168, min_periods=24).std().replace(0.0, np.nan)
    feats["btc_top_trader_ratio_z_168h"] = ((btc_top - top_mean) / top_std).fillna(0.0).clip(-3.0, 3.0)
    feats["btc_sentiment_divergence_z"] = feats["btc_retail_ratio_z_168h"] - feats["btc_top_trader_ratio_z_168h"]
    btc_taker = btc_df["sum_taker_long_short_vol_ratio"].astype(float)
    feats["btc_taker_ratio_24h"] = btc_taker.rolling(24, min_periods=6).mean().fillna(1.0).clip(0.5, 2.0)
    eth_oi = eth_df["sum_open_interest_value"].reindex(btc_df.index).astype(float).replace(0.0, np.nan)
    eth_log_diff_24 = np.log(eth_oi / eth_oi.shift(24)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feats["eth_oi_log_diff_24h"] = eth_log_diff_24.clip(-2.0, 2.0)
    eth_retail = eth_df["count_long_short_ratio"].reindex(btc_df.index).astype(float)
    eth_retail_mean = eth_retail.rolling(168, min_periods=24).mean()
    eth_retail_std = eth_retail.rolling(168, min_periods=24).std().replace(0.0, np.nan)
    feats["eth_retail_ratio_z_168h"] = ((eth_retail - eth_retail_mean) / eth_retail_std).fillna(0.0).clip(-3.0, 3.0)
    feats["metrics_available"] = 1.0
    feats = feats.reset_index().rename(columns={"create_time": "timestamp"})
    feats["timestamp"] = pd.to_datetime(feats["timestamp"], utc=True).dt.as_unit("ns")
    return feats


def main(stage):
    if stage == 'download':
        sess = requests.Session()
        sess.headers['User-Agent'] = 'thesis-research/1.0'
        with ThreadPoolExecutor(max_workers=8) as pool:
            recs = list(pool.map(lambda a: download(sess, *a), [(s, d) for s in SYMBOLS for d in NEW_DAYS]))
        df = pd.DataFrame(recs)
        man = dict(stage='regime metrics download', started_from='2025-07-02', through='2026-10-31', utc=datetime.now(UTC).isoformat(),
                   http=df.http.value_counts().to_dict(), checksum_match=int(df.checksum_match.fillna(False).sum()), files=recs)
        (OUT / '_work/regime_download_manifest.json').write_text(json.dumps(man, indent=1, default=str))
        print(json.dumps({k: v for k, v in man.items() if k != 'files'}, indent=1))
        return
    paths = {s: [OLD_RAW / s / f'{s}-metrics-{d}.zip' for d in OLD_DAYS] + [NEW_RAW / s / f'{s}-metrics-{d}.zip' for d in NEW_DAYS] for s in SYMBOLS}
    old_only = {s: [OLD_RAW / s / f'{s}-metrics-{d}.zip' for d in OLD_DAYS] for s in SYMBOLS}
    orig = pd.read_parquet(ORIGINAL)
    # gate 1: recompute over the ORIGINAL day range only -> must equal the original file exactly
    g1 = engineer(hourly('BTCUSDT', old_only['BTCUSDT']), hourly('ETHUSDT', old_only['ETHUSDT']))
    gate1 = bool(g1.equals(orig))
    # full extension
    full = engineer(hourly('BTCUSDT', [p for p in paths['BTCUSDT'] if p.exists()]), hourly('ETHUSDT', [p for p in paths['ETHUSDT'] if p.exists()]))
    head = full[full.timestamp <= orig.timestamp.max()].reset_index(drop=True)
    gate2 = bool(head.equals(orig))
    diffs = {c: float(np.nanmax(np.abs(head[c].to_numpy() - orig[c].to_numpy()))) for c in REGIME} if len(head) == len(orig) else 'ROW_COUNT_DIFFERS'
    grid = pd.date_range(full.timestamp.min(), full.timestamp.max(), freq='h', tz='UTC')
    missing_hours = int(len(grid) - len(full))
    full = full[full.timestamp < pd.Timestamp('2026-11-01', tz='UTC')]
    out = MAIN / 'data/processed/tcn_l24_final/market_regime_features_2020_2026.parquet'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as fh:
        full.to_parquet(fh, index=False)
    # raw-hour completeness (non-NaN source fields per hour) for transparency
    rep = dict(gate1_original_span_recompute_bitwise=gate1, gate2_extended_series_prefix_bitwise=gate2, prefix_max_abs_diff=diffs,
               original_sha256=sha(ORIGINAL.read_bytes()), original_rows=len(orig), original_last=str(orig.timestamp.max()),
               rows=len(full), first=str(full.timestamp.min()), last=str(full.timestamp.max()), grid_missing_hours=missing_hours,
               output=str(out), output_sha256=sha(out.read_bytes()), raw_old_files=sum(p.exists() for s in SYMBOLS for p in old_only[s]),
               raw_new_files=sum(p.exists() for s in SYMBOLS for p in paths[s] if NEW_RAW in p.parents),
               pit_note='Hour label h = last 5-min snapshot with create_time in [h, h+1h); value known at h+1h. TCN uses row u-48h only. Publication/vintage of Binance Vision metrics archives NOT authenticated (same as original).')
    (OUT / '_work/regime_build.json').write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == '__main__':
    main(sys.argv[1])
