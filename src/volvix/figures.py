"""Thesis figures (English labels; Thai captions live in the thesis). Same time axis within each figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "legend.frameon": False, "savefig.dpi": 200})
COL = {"y": "#222222", "HV": "#9e9e9e", "EWMA": "#7b8fa1", "GARCH": "#e07b39", "HAR": "#8c6d31", "HAR_IV": "#bcbd22",
       "LSTM": "#4c72b0", "LSTM_GARCH": "#8172b3", "LSTM_GARCH_VIX": "#1b9e77", "BuyHold": "#222222"}
LBL = {"y": "Actual Y (realized vol, next 5 days)", "HV": "HV22", "EWMA": "EWMA (λ=0.94)", "GARCH": "GARCH (AIC order)",
       "HAR": "HAR", "HAR_IV": "HAR-IV (+VIX)", "LSTM": "LSTM", "LSTM_GARCH": "LSTM-GARCH (no VIX)", "LSTM_GARCH_VIX": "LSTM-GARCH (with VIX)",
       "BuyHold": "Buy & hold reference"}
ARM = {"b6040": "60/40 portfolio (SPY/IEF)", "spy": "SPY (anchor replication)"}


def _years(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def make_all(run) -> None:
    out = run.dir / "figures"
    out.mkdir(exist_ok=True)
    for arm in run.arms:
        p = run.panels[arm]
        fc = run._collect(arm)
        te = fc[fc["split"] == "test"]
        te = te[~te.index.duplicated()]
        ws = run.windows[arm]

        # F1 data overview with window boundaries
        fig, axs = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
        axs[0].plot(p.index, p["r_ref"] * 100, lw=0.4, color="#333"); axs[0].set_ylabel("Daily return (%)")
        axs[1].plot(p.index, p["y"] * 100, lw=0.5, color="#4c72b0"); axs[1].set_ylabel("Y (ann. %)")
        axs[2].plot(p.index, p["vix"], lw=0.5, color="#e07b39"); axs[2].set_ylabel("VIX")
        for a in axs:
            a.axvspan(p.index[ws[0].test[0]], p.index[ws[-1].test[-1]], color="#c44e52", alpha=0.06, lw=0)
        axs[0].set_title(f"{ARM[arm]}: shaded = out-of-sample test period (rolling windows)", loc="left", fontsize=9)
        _years(axs[2])
        fig.savefig(out / f"F1_{arm}_data.png", bbox_inches="tight"); plt.close(fig)

        # F2 forecast vs actual (same axes in both panels)
        fig, axs = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, sharey=True)
        panels = (["GARCH", "LSTM_GARCH", "LSTM_GARCH_VIX"], ["HV", "EWMA", "LSTM"])
        for a, models in zip(axs, panels):
            a.plot(te.index, te["y"] * 100, lw=0.5, color=COL["y"], alpha=0.5, label=LBL["y"])
            for m in models:
                a.plot(te.index, te[m] * 100, lw=0.9, color=COL[m], label=LBL[m])
            a.set_ylabel("Annualized vol (%)")
            a.set_ylim(0, np.nanpercentile(te["y"] * 100, 99.5) * 1.1)
            a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=7.5)
        _years(axs[1])
        fig.savefig(out / f"F2_{arm}_forecasts.png", bbox_inches="tight"); plt.close(fig)

        # F3 QLIKE by test window
        pw = pd.read_csv(run.dir / "results" / f"T4_{arm}_qlike_by_window.csv")
        fig, ax = plt.subplots(figsize=(9, 3.2))
        for m in [m for m in ["GARCH", "LSTM", "LSTM_GARCH", "LSTM_GARCH_VIX"] if m in run.models]:
            ax.plot(pd.to_datetime(pw["start"]), pw[m], marker="o", ms=3, lw=1, color=COL[m], label=LBL[m])
        ax.set_ylabel("QLIKE (lower = better)"); ax.legend(ncol=4, fontsize=7.5); _years(ax)
        fig.savefig(out / f"F3_{arm}_qlike_by_window.png", bbox_inches="tight"); plt.close(fig)

        # F4 confusion matrices at the benchmark tau and mu
        al = pd.read_csv(run.dir / "results" / f"T6_{arm}_alerts.csv")
        ev = run.cfg["evaluation"]["alerts"]
        al = al[(al.tau_quantile == ev["tau_quantile"]) & (al.mu == ev["mu"])].set_index("model")
        models = list(al.index)
        fig, axs = plt.subplots(1, len(models), figsize=(1.8 * len(models), 2.3))
        vmax = float(al[["TP", "FP", "FN", "TN"]].to_numpy().max())
        for a, m in zip(axs, models):
            r = al.loc[m]
            mat = np.array([[r.TP, r.FN], [r.FP, r.TN]])
            a.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
            for (i, j), v in np.ndenumerate(mat):
                a.text(j, i, f"{['TP','FN','FP','TN'][i*2+j]}\n{int(v)}", ha="center", va="center", fontsize=7,
                       color="white" if v > vmax * 0.55 else "black")
            a.set_title(LBL[m].replace(" (", "\n("), fontsize=7)
            a.set_xticks([0, 1], ["alert", "no alert"], fontsize=6.5)
            a.set_yticks([0, 1], ["high", "normal"] if m == models[0] else ["", ""], fontsize=6.5)
            a.grid(False)
        fig.savefig(out / f"F4_{arm}_confusion.png", bbox_inches="tight"); plt.close(fig)

        # F5 NAV, drawdown and weight
        nav = pd.read_parquet(run.dir / "results" / f"{arm}_nav.parquet")
        fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
        for k in ["BuyHold", "GARCH", "LSTM", "LSTM_GARCH_VIX"]:
            n = nav[(k, "nav")]
            axs[0].plot(n.index, n * 100, lw=1, color=COL[k], label=LBL[k])
            axs[1].plot(n.index, (n / n.cummax() - 1) * 100, lw=0.8, color=COL[k])
            if k != "BuyHold":
                axs[2].plot(n.index, nav[(k, "w")] * 100, lw=0.7, color=COL[k])
        axs[0].set_ylabel("NAV (start = 100)"); axs[0].legend(ncol=2, fontsize=7.5)
        axs[1].set_ylabel("Drawdown (%)"); axs[2].set_ylabel("Risky weight (%)")
        _years(axs[2])
        fig.savefig(out / f"F5_{arm}_nav.png", bbox_inches="tight"); plt.close(fig)
    run.log(f"[figures] {sorted(x.name for x in out.iterdir())}")
