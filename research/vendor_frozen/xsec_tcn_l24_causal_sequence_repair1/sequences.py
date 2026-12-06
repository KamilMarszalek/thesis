"""Exact same-asset UTC lookup. No label values, row lagging, filling or interpolation."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
HOUR=3_600_000_000_000
@dataclass
class WindowPlan:
    indices: np.ndarray
    timestamps_ns: np.ndarray
    reasons: np.ndarray
    @property
    def eligible(self):return self.reasons=="VALID"
def ns(values):
    ix=pd.DatetimeIndex(values)
    if ix.tz is None:raise ValueError("UTC-aware timestamps required")
    return ix.tz_convert("UTC").as_unit("ns").asi8
def build_windows(source,origins,features):
    times=ns(source.timestamp);decisions=ns(origins.timestamp)
    n=len(origins);required=decisions[:,None]-np.arange(23,-1,-1,dtype=np.int64)[None,:]*HOUR
    indices=np.full((n,24),-1,dtype=np.int64);reasons=np.full(n,"VALID",dtype="U40")
    symbols=source.symbol.to_numpy();want=origins.symbol.to_numpy()
    feature_ok=np.isfinite(source[features].to_numpy(dtype=np.float32)).all(axis=1)
    if "source_valid" in source:feature_ok &= source.source_valid.fillna(False).to_numpy(dtype=bool)
    availability=ns(source.available_at) if "available_at" in source else np.full(len(source),np.iinfo(np.int64).min,dtype=np.int64)
    segments=source.segment.to_numpy() if "segment" in source else None
    for symbol in pd.unique(want):
        out=np.flatnonzero(want==symbol);ids=np.flatnonzero(symbols==symbol)
        if not len(ids):
            reasons[out]="MISSING_ASSET_HISTORY";continue
        ids=ids[np.argsort(times[ids],kind="stable")]
        stamps=times[ids];req=required[out]
        pos=np.searchsorted(stamps,req)
        clipped=pos.clip(max=len(stamps)-1)
        hit=(pos<len(stamps))&(stamps[clipped]==req)
        selected=ids[clipped]
        duplicate_times=pd.Index(stamps)[pd.Index(stamps).duplicated(keep=False)].unique().to_numpy()
        duplicated=np.isin(req,duplicate_times).any(axis=1)
        nonhour=(decisions[out]%HOUR!=0)|(decisions[out]==np.iinfo(np.int64).min)
        badstamps=stamps[stamps%HOUR!=0]
        if len(badstamps):nonhour |= ((badstamps[None,:]>=req[:,0,None])&(badstamps[None,:]<=req[:,-1,None])).any(axis=1)
        local=np.full(len(out),"VALID",dtype="U40")
        local[~((availability[selected]!=np.iinfo(np.int64).min)&(availability[selected]<=decisions[out,None]+HOUR-1_000_000)).all(axis=1)]="UNAVAILABLE_CAUSAL_FEATURE"
        if segments is not None:local[(segments[selected]!=segments[selected[:,-1,None]]).any(axis=1)]="CROSS_BOUNDARY_WARMUP_FAILURE"
        local[~feature_ok[selected].all(axis=1)]="INVALID_SOURCE_MASK"
        local[~hit.all(axis=1)]="MISSING_HOURLY_RECORD"
        local[req[:,0]<stamps[0]]="MISSING_ASSET_HISTORY"
        local[duplicated]="DUPLICATE_TIMESTAMP"
        local[nonhour]="INVALID_CHRONOLOGY"
        good=local=="VALID";indices[out[good]]=selected[good];reasons[out]=local
    return WindowPlan(indices,required,reasons)
def materialize(source,plan,features):
    """Only valid origins receive tensors. Never manufacture invalid inputs."""
    if not plan.eligible.all():raise ValueError("INVALID_TEMPORAL_INPUT: materialize eligible origins only")
    return source[features].to_numpy(dtype=np.float32)[plan.indices].transpose(0,2,1).copy()


