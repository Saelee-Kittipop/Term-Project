"""Stationarity audit for the formal_v1 series (descriptive, does not touch model selection)."""
import sys
import warnings

import numpy as np
import pandas as pd
from arch.unitroot import ADF, KPSS, PhillipsPerron, ZivotAndrews

warnings.filterwarnings("ignore")

src = sys.argv[1]
df = pd.read_csv(src, parse_dates=["date"]).set_index("date")
r = df["r_ref"].dropna()
logr = np.log1p(r)
rv20 = logr.rolling(20).std(ddof=1) * np.sqrt(252)

series = {
    "r_ref (daily portfolio return)": logr,
    "|r| (absolute return)": logr.abs(),
    "y (fwd 5d ann. vol)": df["y"].dropna(),
    "log y": np.log(df["y"].dropna()),
    "RV20 (trailing 20d ann. vol)": rv20.dropna(),
    "log RV20": np.log(rv20.dropna()),
    "VIX level": df["vix"].dropna(),
    "log VIX": np.log(df["vix"].dropna()),
    "dlog VIX": np.log(df["vix"].dropna()).diff().dropna(),
}


def gph(x, power=0.5):
    """Geweke-Porter-Hudak long-memory estimate of d."""
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    m = int(n ** power)
    freqs = 2 * np.pi * np.arange(1, m + 1) / n
    fft = np.fft.fft(x)
    per = (np.abs(fft[1 : m + 1]) ** 2) / (2 * np.pi * n)
    reg = np.log(4 * np.sin(freqs / 2) ** 2)
    slope = np.polyfit(reg, np.log(per), 1)[0]
    return -slope


rows = []
for sample, end in [("full 2008-2025", None), ("train <=2017", "2017-12-31")]:
    for name, s in series.items():
        x = s if end is None else s.loc[:end]
        x = x.dropna()
        adf = ADF(x, trend="c", method="aic")
        pp = PhillipsPerron(x, trend="c")
        kpss = KPSS(x, trend="c")
        za = ZivotAndrews(x, trend="c", method="aic") if sample.startswith("full") else None
        rows.append(
            {
                "sample": sample,
                "series": name,
                "n": len(x),
                "ADF stat": round(adf.stat, 2),
                "ADF p": round(adf.pvalue, 4),
                "PP p": round(pp.pvalue, 4),
                "KPSS stat": round(kpss.stat, 3),
                "KPSS p": round(kpss.pvalue, 4),
                "ZA p": None if za is None else round(za.pvalue, 4),
                "GPH d": round(gph(x), 2),
                "AR(1)": round(x.autocorr(1), 3),
            }
        )

out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(out.to_string(index=False))
out.to_csv(sys.argv[2], index=False)
