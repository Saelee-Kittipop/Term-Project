"""Thesis figures from the formal_v1 figure data (no recomputation of results)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = Path(sys.argv[1])  # runs/formal_v1/figures/data
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "legend.frameon": False, "savefig.dpi": 200,
})
C = {"y": "#222222", "HV20": "#9e9e9e", "EWMA": "#7b8fa1", "GARCH": "#e07b39",
     "L_R": "#4c72b0", "L_RV": "#1b9e77", "T_R": "#8172b3", "T_RV": "#c44e52"}
LBL = {"y": "Actual Y (realized 5-day vol)", "HV20": "HV20", "EWMA": "EWMA (λ=0.94)",
       "GARCH": "GARCH(1,1)", "L_R": "LSTM, Model A (no VIX)", "L_RV": "LSTM, Model B (+VIX)",
       "T_R": "Transformer, Model A (no VIX)", "T_RV": "Transformer, Model B (+VIX)"}
YR = mdates.YearLocator()
YF = mdates.DateFormatter("%Y")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# Fig 1.1 conceptual framework
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.axis("off")
ax.set_xlim(0, 100); ax.set_ylim(0, 40)
boxes = [
    (2, "Inputs (t−59 … t)", "portfolio returns\n(Model A)\n+ log VIX lag 1\n(Model B)"),
    (27, "Forecast models", "HV20 · EWMA · GARCH\nLSTM · Transformer\n(A vs B ablation)"),
    (52, "Forecast Ŷ(t)", "vol of t+1 … t+5\nannualized\n(the single Y)"),
    (77, "Uses of Ŷ", "VaR 95% / 99%\nalert Ŷ > c\nportfolio overlay"),
]
for x, title, body in boxes:
    ax.add_patch(plt.Rectangle((x, 16), 21, 20, fc="white", ec="#555", lw=1))
    ax.text(x + 10.5, 32.5, title, ha="center", va="center", weight="bold")
    ax.text(x + 10.5, 23.5, body, ha="center", va="center", fontsize=8, color="#333")
for x in (23, 48, 73):
    ax.annotate("", xy=(x + 4, 26), xytext=(x, 26), arrowprops=dict(arrowstyle="->", color="#555"))
layers = [(27, "#4c72b0", "Layer 1 · Forecast accuracy\nlog-RMSE · QLIKE\nDM test"),
          (52, "#e07b39", "Layer 2 · Risk & alerts\nKupiec · Christoffersen\nPrecision · Recall · F1 · AP"),
          (77, "#1b9e77", "Layer 3 · Economic value\nCAGR · Sharpe · MaxDD\n(net of costs)")]
for x, col, txt in layers:
    ax.add_patch(plt.Rectangle((x - 1, 0), 23, 13, fc=col, alpha=0.12, ec=col, lw=1.2))
    ax.text(x + 10.5, 6.5, txt, ha="center", va="center", fontsize=8)
    ax.plot([x + 10.5, x + 10.5], [12, 16], ls=":", color="#888")
save(fig, "fig1_1_framework")

# Fig 3.1 time split
fig, ax = plt.subplots(figsize=(9, 1.6))
segs = [("2008-03-28", "2017-12-29", "#4c72b0", "Train 2008-03 – 2017 (n = 2,394)"),
        ("2018-01-02", "2019-12-31", "#e07b39", "Validation 2018–19\n(n = 498)"),
        ("2020-01-02", "2025-12-31", "#c44e52", "Test 2020–25 (n = 1,503), opened once")]
for a, b, col, t in segs:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    ax.barh(0, (b - a).days, left=mdates.date2num(a), color=col, alpha=0.8, height=0.5)
    ax.text(mdates.date2num(a + (b - a) / 2), 0, t, ha="center", va="center", color="white", fontsize=8, weight="bold")
for d in ("2017-12-29", "2019-12-31"):
    ax.axvline(mdates.date2num(pd.Timestamp(d)), color="black", lw=1.5)
ax.text(mdates.date2num(pd.Timestamp("2018-01-01")), 0.42, "5-day purge at each boundary", ha="center", fontsize=7.5)
ax.set_yticks([]); ax.xaxis.set_major_locator(YR); ax.xaxis.set_major_formatter(YF)
ax.set_xlim(mdates.date2num(pd.Timestamp("2008-01-01")), mdates.date2num(pd.Timestamp("2026-01-01")))
ax.grid(False)
save(fig, "fig3_1_split")

# Fig 4.1 data overview (shared x axis)
f1 = pd.read_csv(D / "F01_data_overview.csv", parse_dates=["date"])
fig, axs = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
axs[0].plot(f1.date, f1.r_ref * 100, lw=0.4, color="#333"); axs[0].set_ylabel("Daily return (%)")
axs[0].set_title("(a) Reference portfolio daily return", loc="left", fontsize=9)
axs[1].plot(f1.date, f1.y * 100, lw=0.5, color="#4c72b0", label="Y: realized vol, next 5 days")
axs[1].axhline(f1.tau_train_p90.iloc[0] * 100, color="#c44e52", ls="--", lw=1, label="τ = train P90 = 20.66%")
axs[1].set_ylabel("Annualized vol (%)"); axs[1].legend(loc="upper right")
axs[1].set_title("(b) Target variable Y", loc="left", fontsize=9)
axs[2].plot(f1.date, f1.vix, lw=0.5, color="#e07b39"); axs[2].set_ylabel("VIX (index pts)")
axs[2].set_title("(c) Cboe VIX close", loc="left", fontsize=9)
for a in axs:
    for d in ("2017-12-29", "2019-12-31"):
        a.axvline(pd.Timestamp(d), color="#888", lw=0.8, ls=":")
axs[2].xaxis.set_major_locator(YR); axs[2].xaxis.set_major_formatter(YF)
save(fig, "fig4_1_data")

# Fig 4.2 forecast vs actual (same x and y scale on every panel)
f4 = pd.read_csv(D / "F04_test_forecast_vs_actual.csv", parse_dates=["origin_date"])
panels = [("GARCH", "L_R", "L_RV"), ("EWMA", "T_R", "T_RV")]
fig, axs = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, sharey=True)
for a, cols in zip(axs, panels):
    a.plot(f4.origin_date, f4.y * 100, lw=0.5, color=C["y"], alpha=0.55, label=LBL["y"])
    for c in cols:
        a.plot(f4.origin_date, f4[c] * 100, lw=0.9, color=C[c], label=LBL[c])
    a.set_ylabel("Annualized vol (%)"); a.set_ylim(0, 60)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=7.5, handlelength=1.5)
axs[0].text(0.005, 0.93, "(a) GARCH vs LSTM", transform=axs[0].transAxes, fontsize=9, weight="bold")
axs[1].text(0.005, 0.93, "(b) EWMA vs Transformer   (y-axis clipped at 60%; Mar-2020 peak > 100%)", transform=axs[1].transAxes, fontsize=9, weight="bold")
axs[1].xaxis.set_major_locator(YR); axs[1].xaxis.set_major_formatter(YF)
save(fig, "fig4_2_forecasts")

# Fig 4.3 confusion matrices (same layout and colour scale)
f6 = pd.read_csv(D / "F06_test_confusion_matrices.csv")
order = ["HV20", "EWMA", "GARCH", "L_R", "L_RV", "T_R", "T_RV"]
fig, axs = plt.subplots(1, 7, figsize=(12.5, 2.4))
for a, m in zip(axs, order):
    r = f6.set_index("model").loc[m]
    mat = np.array([[r.TP, r.FN], [r.FP, r.TN]])
    a.imshow(mat, cmap="Blues", vmin=0, vmax=1300)
    for (i, j), v in np.ndenumerate(mat):
        a.text(j, i, f"{['TP','FN','FP','TN'][i*2+j]}\n{int(v)}", ha="center", va="center", fontsize=7.5,
               color="white" if v > 700 else "black")
    names = {"L_R": "LSTM A", "L_RV": "LSTM B (+VIX)", "T_R": "Transformer A", "T_RV": "Transformer B (+VIX)"}
    a.set_title(names.get(m, m), fontsize=8)
    a.set_xticks([0, 1], ["alert", "no alert"], fontsize=7)
    a.set_yticks([0, 1], ["actual high", "actual normal"] if m == "HV20" else ["", ""], fontsize=7)
    a.grid(False)
save(fig, "fig4_3_confusion")

# Fig 4.4 NAV and drawdown (shared x)
f8 = pd.read_csv(D / "F08_nav_and_drawdown.csv", parse_dates=["date"])
show = {"Reference_fixed": ("Reference 40/20/20/15/5 (buy & rebalance)", "#222"),
        "GARCH_overlay": ("GARCH alert overlay", C["GARCH"]),
        "L_R_overlay": ("LSTM Model A alert overlay", C["L_R"]),
        "L_RV_overlay": ("LSTM Model B (+VIX) alert overlay", C["L_RV"])}
fig, axs = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
for s, (lab, col) in show.items():
    g = f8[f8.strategy == s]
    axs[0].plot(g.date, g.nav, lw=1, color=col, label=lab)
    axs[1].plot(g.date, -g.drawdown.abs() * 100, lw=0.9, color=col)
axs[0].set_ylabel("NAV (start = 100), net of 10 bps"); axs[0].legend(loc="upper left", fontsize=8)
axs[1].set_ylabel("Drawdown (%)")
axs[1].xaxis.set_major_locator(YR); axs[1].xaxis.set_major_formatter(YF)
save(fig, "fig4_4_nav")
print(sorted(p.name for p in OUT.iterdir()))
