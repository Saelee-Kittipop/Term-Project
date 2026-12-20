"""Pre-estimation diagnostics for GARCH on the TRAINING returns only (descriptive; no test data used).

Usage: python -I scripts/pre_garch_diagnostics.py <F01_data_overview.csv> <train_end YYYY-MM-DD> <out_dir>
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

warnings.filterwarnings("ignore")
src, train_end, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(src, parse_dates=["date"]).set_index("date")
r = df["r_ref"].dropna()
r = r[r.index <= pd.Timestamp(train_end)] * 100.0  # percent returns, as in volvix.baselines.garch_forecast

res = {"n": int(len(r)), "first": str(r.index.min().date()), "last": str(r.index.max().date())}
res["describe"] = {"mean_pct": r.mean(), "sd_pct": r.std(ddof=1), "skew": float(stats.skew(r)),
                   "excess_kurtosis": float(stats.kurtosis(r)), "min_pct": r.min(), "max_pct": r.max()}
jb = stats.jarque_bera(r)
res["jarque_bera"] = {"stat": float(jb.statistic), "p": float(jb.pvalue)}
lb_r = acorr_ljungbox(r, lags=[5, 10, 20], return_df=True)
lb_r2 = acorr_ljungbox(r ** 2, lags=[5, 10, 20], return_df=True)
res["ljung_box_r"] = {int(k): {"Q": float(v.lb_stat), "p": float(v.lb_pvalue)} for k, v in lb_r.iterrows()}
res["ljung_box_r2"] = {int(k): {"Q": float(v.lb_stat), "p": float(v.lb_pvalue)} for k, v in lb_r2.iterrows()}
res["arch_lm"] = {}
for L in (5, 10):
    lm, lmp, _, _ = het_arch(r - r.mean(), nlags=L)
    res["arch_lm"][L] = {"LM": float(lm), "p": float(lmp)}

# order / distribution comparison on training data only (anchor paper selected GARCH(p,q) by AIC)
grid = []
for dist in ("normal", "t"):
    for p in (1, 2):
        for q in (1, 2):
            f = arch_model(r, mean="Constant", vol="GARCH", p=p, q=q, dist=dist, rescale=False).fit(disp="off")
            grid.append({"p": p, "q": q, "dist": dist, "aic": f.aic, "bic": f.bic, "llf": f.loglikelihood})
gj = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal", rescale=False).fit(disp="off")
grid.append({"p": 1, "q": 1, "dist": "normal, GJR o=1", "aic": gj.aic, "bic": gj.bic, "llf": gj.loglikelihood,
             "gamma": float(gj.params["gamma[1]"]), "gamma_p": float(gj.pvalues["gamma[1]"])})
res["order_grid"] = grid

g = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off")
z = (g.resid / g.conditional_volatility).dropna()
res["garch11_params"] = {k: float(v) for k, v in g.params.items()}
res["garch11_pvalues"] = {k: float(v) for k, v in g.pvalues.items()}
res["std_resid"] = {
    "ljung_box_z_10": float(acorr_ljungbox(z, lags=[10], return_df=True).lb_pvalue.iloc[0]),
    "ljung_box_z2_10": float(acorr_ljungbox(z ** 2, lags=[10], return_df=True).lb_pvalue.iloc[0]),
    "arch_lm_z_5_p": float(het_arch(z, nlags=5)[1]),
    "jarque_bera_z_p": float(stats.jarque_bera(z).pvalue),
    "skew_z": float(stats.skew(z)), "excess_kurtosis_z": float(stats.kurtosis(z)),
}
(out / "pre_garch_diagnostics.json").write_text(json.dumps(res, indent=2, default=float))
print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))
