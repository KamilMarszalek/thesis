import numpy as np
def metrics(values,periods=8760):
    a=np.asarray(values,dtype=np.float64);assert len(a)>1 and np.isfinite(a).all()
    mean=float(a.mean());std=float(a.std(ddof=1));down=a[a<0];ds=float(down.std(ddof=1)) if len(down)>1 else 0.
    equity=np.r_[0.,np.cumsum(a)];peak=np.maximum.accumulate(equity)
    comp=np.r_[1.,np.cumprod(1+a)]
    return dict(periods=len(a),mean=mean,total=float(a.sum()),annualized_arithmetic_return=mean*periods,annualized_volatility=std*np.sqrt(periods),sharpe=mean/std*np.sqrt(periods) if std>0 else None,sortino=mean/ds*np.sqrt(periods) if ds>0 else None,sortino_definition='Mean / conditional-negative-return sample std; original source convention',max_drawdown_additive=float((equity-peak).min()),max_drawdown_compounded=float((comp/np.maximum.accumulate(comp)-1).min()) if (a>-1).all() else None)
def fold_bootstrap(base,challenger,replicates=10000,seed=20261006,block_days=20):
    assert len(base)==len(challenger) and all(len(a)==len(b)>1 for a,b in zip(base,challenger))
    rng=np.random.default_rng(seed);bs=[];ts=[]
    for a,b in zip(base,challenger):
        a=np.asarray(a);b=np.asarray(b);n=len(a);blocks=(n+block_days-1)//block_days
        ix=(rng.integers(0,n,size=(replicates,blocks))[:,:,None]+np.arange(block_days)).reshape(replicates,-1)[:,:n]%n
        bs.append(a[ix]);ts.append(b[ix])
    b=np.concatenate(bs,axis=1);t=np.concatenate(ts,axis=1);d=t-b;dm=d.mean(axis=1)
    s=(t.mean(axis=1)/t.std(axis=1,ddof=1)-b.mean(axis=1)/b.std(axis=1,ddof=1))*np.sqrt(365)
    bb=np.concatenate(base);tt=np.concatenate(challenger);point=float(np.mean(tt-bb));point_s=float((tt.mean()/tt.std(ddof=1)-bb.mean()/bb.std(ddof=1))*np.sqrt(365))
    return dict(contrast='B1minusB0',mean_difference=point,annualized_mean_difference=point*365,mean_difference_ci95=[float(x) for x in np.quantile(dm,[.025,.975])],annualized_mean_difference_ci95=[float(x)*365 for x in np.quantile(dm,[.025,.975])],sharpe_difference=point_s,sharpe_difference_ci95=[float(x) for x in np.quantile(s,[.025,.975])],fraction_bootstrap_mean_nonpositive=float((dm<=0).mean()),replicates=replicates,seed=seed,block_days=block_days,fold_boundaries_preserved=True,fold_days=[len(x) for x in base],resampling='Paired circular movingblocks separatelyperfold; fixedfoldweights/lengths.',multiplicity='Retrospective exploratory; unknown totalpriortrials; no completecorrectionclaimed')
