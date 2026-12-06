"""Thesis figures (PDF + SVG, Polish labels) with their source data saved beside them (CSV)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from research.thesis_experimental_study import common as C  # noqa: E402

FIG = C.ART / "figures"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 120,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
PALETTE = ["#1f5fa8", "#d1495b", "#2e933c", "#edae49", "#6a4c93", "#00798c", "#8d6a9f", "#555555", "#b5651d"]


def save(fig, name, data):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)
    if data is not None:
        data.to_csv(FIG / f"{name}.csv", index=False)
    return FIG / f"{name}.pdf"


def bars_with_points(df, cat, val, name, ylabel, title=None, point="seed_set", hline=None, order=None):
    """Mean bar per category with individual points (seeds/folds)."""
    order = order or list(dict.fromkeys(df[cat]))
    fig, ax = plt.subplots(figsize=(max(4, 0.7 * len(order) + 1.5), 3.2))
    means = df.groupby(cat)[val].mean().reindex(order)
    ax.bar(range(len(order)), means.to_numpy(), color=PALETTE[0], alpha=0.35, width=0.6)
    rng = np.random.default_rng(0)
    for i, c in enumerate(order):
        v = df.loc[df[cat] == c, val].to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=PALETTE[0], zorder=3)
    if hline is not None:
        ax.axhline(hline, color="k", lw=0.8)
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    return save(fig, name, df)


def fold_lines(df, model, fold, val, name, ylabel):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, (m, g) in enumerate(df.groupby(model, sort=False)):
        g = g.groupby(fold)[val].mean()
        ax.plot([f"w{int(x)}" for x in g.index], g.to_numpy(), marker="o", label=m, color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel("Fold walidacyjny")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, ncol=2)
    return save(fig, name, df)


def distribution(series_by_model, name, xlabel="Rank IC (godzinowy)"):
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(series_by_model) + 1.2))
    labels = list(series_by_model)
    ax.boxplot([np.asarray(series_by_model[k])[np.isfinite(series_by_model[k])] for k in labels], vert=False,
               tick_labels=labels, showfliers=False, whis=(5, 95))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(xlabel)
    data = pd.DataFrame([dict(model=k, q05=np.nanquantile(v, .05), q25=np.nanquantile(v, .25), median=np.nanmedian(v),
                              mean=np.nanmean(v), q75=np.nanquantile(v, .75), q95=np.nanquantile(v, .95))
                         for k, v in series_by_model.items()])
    return save(fig, name, data)


def scatter_xy(df, x, y, label, name, xlabel, ylabel, logx=False):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for i, (fam, g) in enumerate(df.groupby("family", sort=False)):
        ax.scatter(g[x], g[y], label=fam, color=PALETTE[i % len(PALETTE)], s=22)
        for _, r in g.iterrows():
            ax.annotate(str(r[label]), (r[x], r[y]), fontsize=6, xytext=(2, 2), textcoords="offset points")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    return save(fig, name, df)


def line_xy(df, x, y, group, name, xlabel, ylabel, err=None):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for i, (g, d) in enumerate(df.groupby(group, sort=False)):
        d = d.sort_values(x)
        ax.plot(d[x], d[y], marker="o", label=g, color=PALETTE[i % len(PALETTE)])
        if err is not None:
            ax.fill_between(d[x], d[y] - d[err], d[y] + d[err], alpha=0.15, color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    return save(fig, name, df)


def equity(daily_by_model, name, title=None):
    """Cumulative fixed-capital return and drawdown panels."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    rows = []
    for i, (k, r) in enumerate(daily_by_model.items()):
        cum = r.cumsum()
        dd = cum - cum.cummax()
        a1.plot(cum.index, cum.to_numpy() * 100, label=k, color=PALETTE[i % len(PALETTE)], lw=1)
        a2.plot(dd.index, dd.to_numpy() * 100, color=PALETTE[i % len(PALETTE)], lw=0.8)
        rows.append(pd.DataFrame(dict(model=k, date=r.index, daily=r.to_numpy(), cumulative=cum.to_numpy(), drawdown=dd.to_numpy())))
    a1.set_ylabel("Skumulowany zwrot [%]")
    a2.set_ylabel("Obsunięcie [%]")
    a1.legend(fontsize=7)
    if title:
        a1.set_title(title)
    return save(fig, name, pd.concat(rows, ignore_index=True))


def monthly(daily_by_model, name):
    data = pd.DataFrame({k: r.resample("ME").sum() * 100 for k, r in daily_by_model.items()})
    fig, ax = plt.subplots(figsize=(8, 3.2))
    width = 0.8 / max(1, data.shape[1])
    x = np.arange(len(data))
    for i, c in enumerate(data.columns):
        ax.bar(x + i * width, data[c].to_numpy(), width=width, label=c, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x[::3], [d.strftime("%Y-%m") for d in data.index[::3]], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Zwrot miesięczny [%]")
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=7)
    return save(fig, name, data.reset_index(names="month"))
