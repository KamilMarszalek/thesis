"""All thesis figures of the study (PDF + SVG + CSV data in ART/figures), built from saved artifacts only.

python -m research.thesis_experimental_study.make_figures [predictive|economic|all]
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import figures as F

A = C.ART / "analysis"
LABELS = {"TCN_REF_F0": "TCN (obecny)", "CAND_GRU": "GRU (kandydat)", "CAND_TCN": "TCN (kandydat)",
          "RIDGE_BEST": "Ridge", "MOMENTUM": "Momentum 24 h", "CTRL_TRANSFORMER": "Transformer (epoki hist.)",
          "HIST_EXEC_RANK": "EXEC_RANK (hist.)"}


ROLES = {"candidate": "kandydat", "best_of_budget": "najlepszy w budżecie (E*)", "controlled": "kontrolny (epoki hist.)",
         "linear": "Ridge", "historical": "wcześniejsze badania", "reference": "TCN referencyjny", "momentum": "momentum"}


def _j(name):
    return json.loads((A / name).read_text(encoding="utf-8"))


def lab(g):
    return LABELS.get(g, g)


def fig_screening():
    s = pd.read_csv(A / "phase3_screening.csv")
    s["konfiguracja"] = s.config.str.replace("P3_", "", regex=False)
    s = s.sort_values("t_ic", ascending=False)
    rows = []
    for _, r in s.iterrows():
        for f, v in enumerate(json.loads(r.fold_ic)):
            rows.append(dict(konfiguracja=r.konfiguracja, family=r.family, fold=f, t_ic=v, mean=r.t_ic))
    d = pd.DataFrame(rows)
    F.bars_with_points(d, "konfiguracja", "t_ic", "f01_przesiew_rodzin_T_IC", "Rank IC (T, w0–w2)",
                       title="Przesiew rodzin modeli: średnia i foldy", order=list(s.konfiguracja))
    F.scatter_xy(s.rename(columns={"konfiguracja": "label"}), "parameters", "t_ic", "label", "f02_parametry_vs_T_IC",
                 "Liczba parametrów (skala log.)", "Rank IC (T)", logx=True)


def fig_ablation():
    t = pd.read_csv(A / "phase2_T.csv").assign(split="T")
    k = pd.read_csv(A / "phase2_K.csv").assign(split="K")
    d = pd.concat([t, k])
    d["zbiór"] = d.representation + " (" + d.channels.astype(str) + ") " + d.split
    for split in ("T", "K"):
        x = d[d.split == split]
        F.bars_with_points(x.groupby(["representation", "seed_set"], as_index=False).mean(numeric_only=True)
                           .assign(reprezentacja=lambda z: z.representation),
                           "reprezentacja", "mean_ic", f"f03_ablacja_reprezentacji_IC_{split}",
                           f"Rank IC ({split}), TCN — przepis historyczny", order=["F0", "F1", "F2", "F3", "F4", "F5"])
        F.bars_with_points(x.groupby(["representation", "seed_set"], as_index=False).mean(numeric_only=True)
                           .assign(reprezentacja=lambda z: z.representation),
                           "reprezentacja", "sharpe_SLEEVE", f"f04_ablacja_reprezentacji_SLEEVE_{split}",
                           f"Sharpe SLEEVE ({split})", order=["F0", "F1", "F2", "F3", "F4", "F5"], hline=0)


def fig_sweeps():
    w = pd.read_csv(A / "phase4a_sweeps.csv")
    for fam, g in w.groupby("family"):
        g = g.sort_values("t_ic", ascending=False).assign(wariant=lambda z: z.variant)
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.barh(g.wariant, g.t_ic, color=F.PALETTE[0], alpha=0.6)
        ref = g.loc[g.variant == "REF", "t_ic"]
        if len(ref):
            ax.axvline(float(ref.iloc[0]), color="k", lw=0.8, ls="--", label="REF")
        ax.set_xlim(g.t_ic.min() - 0.004, g.t_ic.max() + 0.002)
        ax.set_xlabel("Rank IC (T)")
        ax.set_title(f"{fam}: przegląd szerokości, głębokości i regularyzacji")
        ax.invert_yaxis()
        F.save(fig, f"f05_przeglad_{fam}", g)


def fig_length():
    ls = _j("phase4_L_star.json")
    rows = [dict(rodzina=fam, L=c["L"], t_ic=c["t_ic"], sd=float(np.std(c["fold_ic"], ddof=1)))
            for fam, d in ls.items() for c in d["candidates"]]
    F.line_xy(pd.DataFrame(rows), "L", "t_ic", "rodzina", "f06_dlugosc_sekwencji", "Długość sekwencji L [h]", "Rank IC (T)")


def fig_loss():
    p5 = _j("phase5_selection.json")
    rows = []
    for fam, d in p5.items():
        for name, v in d["values"].items():
            for f, x in enumerate(v["fold_ic"]):
                rows.append(dict(wariant=f"{fam} {name}", rodzina=fam, fold=f, t_ic=x))
    df = pd.DataFrame(rows)
    order = [f"{fam} {n}" for fam in p5 for n in p5[fam]["values"]]
    F.bars_with_points(df, "wariant", "t_ic", "f07_strata_i_reprezentacja_finalistow", "Rank IC (T)", order=order)


def fig_k():
    comp = pd.read_csv(C.ART / "MODEL_COMPARISON_RESULTS.csv")
    pred = pd.read_csv(C.ART / "PREDICTIVE_RESULTS.csv")
    main = ["TCN_REF_F0", "CAND_GRU", "CAND_TCN", "RIDGE_BEST", "MOMENTUM", "BOB_MLP", "BOB_LSTM", "BOB_TRANSFORMER",
            "CTRL_TRANSFORMER", "HIST_EXEC_RANK"]
    x = pred[(pred.fold != "K") & pred.group.isin(main)].copy()
    x["fold"] = x.fold.astype(int)
    x["model"] = x.group.map(lab)
    F.fold_lines(x, "model", "fold", "mean_ic", "f08_IC_per_fold_K", "Rank IC (K)")
    y = pred[(pred.fold == "K") & pred.group.isin(main)].assign(model=lambda z: z.group.map(lab))
    F.bars_with_points(y, "model", "mean_ic", "f09_IC_per_ziarno_K", "Rank IC (K, w3–w5)",
                       order=[lab(g) for g in main], point="seed")
    c = comp.copy()
    c["label"] = c.group
    c["family"] = c.role.map(ROLES)
    F.scatter_xy(c[c.group != "MOMENTUM"], "k_ic", "sharpe_SLEEVE", "label", "f10_IC_vs_Sharpe_K",
                 "Rank IC (K)", "Sharpe SLEEVE (K)")
    pers = pd.read_csv(A / "phase8_score_persistence.csv").merge(comp[["group", "role"]], on="group")
    pers = pers[pers.group != "MOMENTUM"].rename(columns={"group": "label"}).assign(family=lambda z: z.role.map(ROLES))
    F.scatter_xy(pers, "rank_autocorr_24h", "sharpe_SLEEVE", "label", "f11_trwalosc_rang_vs_Sharpe_K",
                 "Autokorelacja rang score'ów (24 h)", "Sharpe SLEEVE (K)")
    cc = comp[comp.parameters > 0]
    F.scatter_xy(cc.assign(label=cc.group, family=cc.family), "parameters", "k_ic", "label", "f12_parametry_vs_K_IC",
                 "Liczba parametrów (skala log.)", "Rank IC (K)", logx=True)


def fig_ic_distribution():
    from research.thesis_experimental_study import confirm as CF
    from research.thesis_experimental_study import evaluate as E

    fr = json.loads(E.CANDIDATES_FROZEN.read_text(encoding="utf-8"))["groups"]
    series = {lab(g): CF.hourly_ic(fr[g]).ic.to_numpy() for g in ("TCN_REF_F0", "CAND_GRU", "CAND_TCN", "RIDGE_BEST",
                                                                  "CTRL_TRANSFORMER", "MOMENTUM")}
    F.distribution(series, "f13_rozklad_IC_K")


def fig_efficiency():
    e = pd.read_csv(C.ART / "COMPUTATIONAL_EFFICIENCY.csv")
    e = e[e.group.str.startswith("K_BOB_") | e.group.isin(["K_CAND_GRU", "K_CAND_TCN"])].copy()
    e["label"] = e.group.str.replace("K_", "", regex=False)
    F.scatter_xy(e, "parameters", "seconds_per_epoch", "label", "f14_koszt_treningu", "Liczba parametrów (skala log.)",
                 "Czas epoki [s] (GPU RTX 5050)", logx=True)


def fig_economic():
    daily = pd.read_parquet(A / "phase7_daily_base.parquet")
    daily["date"] = pd.to_datetime(daily.date)
    for layer in ("SLEEVE", "PRODUCT", "STANDALONE"):
        d = daily[daily.layer == layer]
        series = {lab(m): g.sort_values("date").set_index("date").net for m, g in d.groupby("model", sort=False)}
        F.equity(series, f"f15_krzywa_kapitalu_{layer}", title=f"{layer}, foldy CV w0–w5, koszt 15 pb")
        if layer == "PRODUCT":
            F.monthly(series, "f16_wyniki_miesieczne_PRODUCT")
    ec = pd.read_csv(C.ART / "ECONOMIC_RESULTS.csv")
    s = ec[(ec.variant == "BASE") & (ec.split == "ALL") & ec.layer.isin(["SLEEVE", "PRODUCT"])].copy()
    s["grupa"] = s.model.map(lab) + " " + s.layer
    F.line_xy(s, "cost_bps", "seedavg_sharpe", "grupa", "f17_wrazliwosc_koszt", "Koszt jednostronny [pb]",
              "Sharpe (średnia ziaren, w0–w5)")
    d = ec[ec.variant.isin(["BASE", "D1", "D2", "D6"]) & (ec.cost_bps == 15) & (ec.split == "ALL") & (ec.layer == "SLEEVE")].copy()
    d["opóźnienie"] = d.variant.map({"BASE": 0, "D1": 1, "D2": 2, "D6": 6})
    d["model_"] = d.model.map(lab)
    F.line_xy(d, "opóźnienie", "seedavg_sharpe", "model_", "f18_wrazliwosc_opoznienie", "Dodatkowe opóźnienie [h]",
              "Sharpe SLEEVE (w0–w5)")
    comp = ec[(ec.variant.isin(["BASE", "RAW"])) & (ec.cost_bps == 15) & (ec.split == "ALL")].copy()
    comp["komponent"] = comp.variant + " " + comp.layer
    F.bars_with_points(comp.assign(model_=comp.model.map(lab)), "komponent", "seedavg_sharpe",
                       "f19_komponenty_strategii", "Sharpe (średnia ziaren, w0–w5)", point="model_", hline=0)


def fig_2026():
    p = C.ART / "eval" / "final_2026" / "daily_returns.parquet"
    if not p.is_file():
        return
    d = pd.read_parquet(p)
    d["date"] = pd.to_datetime(d.date)
    tags = ["TCN_REF_F0_ENS5", "EXISTING_FINAL_A_1735", "CAND_GRU_ENS5", "CAND_TCN_ENS5", "RIDGE_BEST", "MOMENTUM"]
    for layer in ("SLEEVE", "PRODUCT"):
        x = d[(d.layer == layer) & d.tag.isin(tags)]
        series = {t: g.sort_values("date").set_index("date").net for t, g in x.groupby("tag", sort=False)}
        F.equity(series, f"f20_retrospektywa_2026_{layer}", title=f"Retrospektywa 2026 (sty–paź), {layer}")


def fig_persist():
    """f21: PERSIST-1 (followup) — persistence vs SLEEVE Sharpe and IC along the three transform paths."""
    t = pd.read_csv(C.ART / "followup" / "persist" / "PERSISTENCE_RESULTS.csv")
    t = t[t.split == "ALL"].copy()
    paths = {"SMOOTH": ["Z", "SMOOTH6", "SMOOTH24", "SMOOTH72"], "INNOV": ["Z", "INNOV0.5", "INNOV1", "INNOV2"],
             "NOISE": ["Z", "NOISE0.5", "NOISE1", "NOISE2"]}
    names = {"SMOOTH": "wygładzanie EMA", "INNOV": "innowacja 24 h", "NOISE": "szum (kontrola)"}
    styles = {"TCN_REF_F0": "-", "CAND_GRU": "--"}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, col, ylab in ((axes[0], "sharpe_SLEEVE", "Sharpe SLEEVE (w0–w5)"), (axes[1], "ic", "Rank IC (w0–w5)")):
        for i, (p, vs) in enumerate(paths.items()):
            for m, ls in styles.items():
                d = t[t.model == m].set_index("variant").loc[vs]
                ax.plot(d.persistence, d[col], ls, marker="o", ms=3.5, color=F.PALETTE[i],
                        label=f"{names[p]} — {lab(m)}")
                for v, r in d.iloc[1:].iterrows():
                    ax.annotate(v.replace(p, ""), (r.persistence, r[col]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        for m in styles:
            z = t[(t.model == m) & (t.variant == "Z")].iloc[0]
            ax.scatter([z.persistence], [z[col]], color="black", s=24, zorder=5)
        ax.set_xlabel("Trwałość rang (korelacja 24 h)")
        ax.set_ylabel(ylab)
    axes[0].legend(fontsize=6)
    fig.suptitle("PERSIST-1: transformacje score'ów przy zamrożonej warstwie V1 (punkt czarny = Z)", fontsize=9)
    return F.save(fig, "f21_trwalosc_vs_sharpe_persist1", t)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "persist":
        print(fig_persist())
        return
    if what in ("predictive", "all"):
        fig_screening(); fig_ablation(); fig_sweeps(); fig_length(); fig_loss(); fig_k(); fig_ic_distribution(); fig_efficiency()
    if what in ("economic", "all"):
        fig_economic(); fig_2026()
    print(sorted(p.name for p in F.FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
