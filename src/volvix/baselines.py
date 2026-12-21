"""Econometric benchmarks. All use the reference return r_ref and information up to origin t only.

Outputs are annualized 5-day volatility forecasts on the panel index (NaN where not produced).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def hv(panel: pd.DataFrame, window: int, ann: int) -> pd.Series:
    return (panel["r_ref"].rolling(window).std(ddof=1) * np.sqrt(ann)).rename("HV")


def ewma(panel: pd.DataFrame, lam: float, ann: int, init: int = 60) -> pd.Series:
    r = panel["r_ref"].to_numpy()
    v = np.full(len(r), np.nan)
    s = np.nanvar(r[1:init + 1])                       # seed from the first returns only
    for t in range(1, len(r)):
        s = lam * s + (1 - lam) * r[t] ** 2 if np.isfinite(r[t]) else s
        v[t] = s
    return pd.Series(np.sqrt(v * ann), index=panel.index, name="EWMA")


# ------------------------------------------------------------------ GARCH [RS24]
def _fit(x: np.ndarray, p: int, q: int, start=None):
    from arch import arch_model
    m = arch_model(x, mean="Constant", vol="GARCH", p=p, q=q, dist="normal", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.fit(disp="off", starting_values=start, options={"maxiter": 500})


def _five_day_vol(res, horizon: int, ann: int) -> float:
    f = res.forecast(horizon=horizon, reindex=False)
    v = f.variance.to_numpy()[-1] / 10000.0
    return float(np.sqrt(ann / horizon * v.sum()))


def select_order(x: np.ndarray, ps, qs) -> tuple[int, int, list]:
    grid = []
    for p in ps:
        for q in qs:
            try:
                r = _fit(x, p, q)
                grid.append({"p": p, "q": q, "aic": float(r.aic), "converged": int(r.convergence_flag) == 0})
            except Exception as e:                       # noqa: BLE001 - record and skip
                grid.append({"p": p, "q": q, "aic": np.inf, "error": str(e)[:80]})
    ok = [g for g in grid if g.get("converged") and np.isfinite(g["aic"])] or grid
    best = min(ok, key=lambda g: g["aic"])
    return best["p"], best["q"], grid


def garch_window(panel: pd.DataFrame, w, cfg: dict) -> tuple[pd.Series, dict]:
    """Order by AIC on the training block; validation forecasts filtered with the training parameters;
    test forecasts re-estimated every day on the latest (train+validation)-length window [RS24]."""
    from arch import arch_model
    h, ann = cfg["target"]["horizon"], cfg["target"]["annualization"]
    g = cfg["baselines"]["garch"]
    r = panel["r_ref"].to_numpy() * 100.0
    tr = r[w.train[0]:w.train[-1] + 1]
    p, q, grid = select_order(tr, g["p"], g["q"])
    res = _fit(tr, p, q)
    out = pd.Series(np.nan, index=panel.index, name="GARCH")
    # validation: fixed training parameters, filtered forward
    seg = r[w.train[0]:w.val[-1] + 1]
    fixed = arch_model(seg, mean="Constant", vol="GARCH", p=p, q=q, dist="normal", rescale=False).fix(res.params)
    fc = fixed.forecast(horizon=h, start=0, reindex=False).variance.to_numpy() / 10000.0
    vol = np.sqrt(ann / h * fc.sum(axis=1))
    for t in w.val:
        out.iloc[t] = vol[t - w.train[0]]
    # test: daily re-estimation on a rolling window of the same length as train+validation
    L = (w.val[-1] - w.train[0]) + 1
    start = res.params.to_numpy()
    fails = 0
    for t in w.test:
        x = r[max(0, t - L + 1):t + 1]
        try:
            rr = _fit(x, p, q, start=start)
            start = rr.params.to_numpy()
            out.iloc[t] = _five_day_vol(rr, h, ann)
        except Exception:                                # noqa: BLE001
            fails += 1
    info = {"p": p, "q": q, "aic_grid": grid, "train_params": {k: float(v) for k, v in res.params.items()},
            "test_refits": int(len(w.test)), "test_refit_failures": fails}
    return out, info


# ------------------------------------------------------------------ HAR [C09] and HAR-IV [BCN11]
def har_design(panel: pd.DataFrame, ann: int, iv: bool) -> pd.DataFrame:
    r2 = panel["r_ref"] ** 2 * ann
    X = pd.DataFrame({"const": 1.0, "rv_d": r2, "rv_w": r2.rolling(5).mean(), "rv_m": r2.rolling(22).mean()}, index=panel.index)
    if iv:
        X["iv"] = (panel["vix"] / 100.0) ** 2
    return X


def har_window(panel: pd.DataFrame, w, cfg: dict, iv: bool) -> tuple[pd.Series, dict]:
    """OLS of next-5-day annualized variance (y^2) on HAR terms, estimated on the training block only."""
    ann = cfg["target"]["annualization"]
    X = har_design(panel, ann, iv)
    y2 = panel["y"] ** 2
    Xtr, ytr = X.iloc[w.train].to_numpy(), y2.iloc[w.train].to_numpy()
    m = np.isfinite(Xtr).all(axis=1) & np.isfinite(ytr)
    beta, *_ = np.linalg.lstsq(Xtr[m], ytr[m], rcond=None)
    out = pd.Series(np.nan, index=panel.index, name="HAR_IV" if iv else "HAR")
    idx = np.concatenate([w.val, w.test])
    pred = X.iloc[idx].to_numpy() @ beta
    floor = float(np.nanmin(ytr[m][ytr[m] > 0]))         # keep the variance positive (smallest training y^2)
    out.iloc[idx] = np.sqrt(np.maximum(pred, floor))
    return out, {"beta": dict(zip(X.columns, map(float, beta))), "floored": int((pred < floor).sum())}
