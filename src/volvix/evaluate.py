"""Three evaluation layers: forecast accuracy, risk & early warning, economic value."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-8


# ============================================================ layer 1: forecast accuracy
def losses(y, f) -> dict[str, np.ndarray]:
    y, f = np.asarray(y, float), np.maximum(np.asarray(f, float), EPS)
    v, vh = y ** 2, f ** 2
    ratio = np.maximum(v, EPS ** 2) / vh
    return {"qlike": ratio - np.log(ratio) - 1.0,              # [P11], zero at a perfect forecast
            "se_var": (v - vh) ** 2, "se": (y - f) ** 2,
            "log_se": (np.log(np.maximum(y, EPS)) - np.log(f)) ** 2, "ae": np.abs(y - f)}


def metrics_table(y, F: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in F.columns:
        L = losses(y, F[m])
        rows.append({"model": m, "n": int(len(y)), "QLIKE": L["qlike"].mean(), "MSE_var_x1e4": L["se_var"].mean() * 1e4,
                     "RMSE_pp": np.sqrt(L["se"].mean()) * 100, "MAE_pp": L["ae"].mean() * 100,
                     "log_RMSE": np.sqrt(L["log_se"].mean()), "mean_forecast_pp": float(np.mean(F[m]) * 100),
                     "mean_actual_pp": float(np.mean(y) * 100)})
    return pd.DataFrame(rows)


def diebold_mariano(l1, l2, h: int = 5, hac_lag: int = 4) -> dict:
    """d = l1 - l2 (negative -> model 1 better). Newey-West variance, HLN correction, t(n-1) [DM95][HLN97]."""
    d = np.asarray(l1, float) - np.asarray(l2, float)
    n = len(d)
    dc = d - d.mean()
    gam = [np.dot(dc[k:], dc[:n - k]) / n for k in range(hac_lag + 1)]
    var = gam[0] + 2 * sum((1 - k / (hac_lag + 1)) * gam[k] for k in range(1, hac_lag + 1))
    if var <= 0:
        return {"mean_diff": float(d.mean()), "dm_stat": np.nan, "p_value": np.nan, "n": n}
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"mean_diff": float(d.mean()), "dm_stat": float(stat), "p_value": float(2 * stats.t.sf(abs(stat), n - 1)), "n": n}


def _block_idx(n, block, rng):
    k = int(np.ceil(n / block))
    s = rng.integers(0, n - block + 1, size=k)
    return np.concatenate([np.arange(a, a + block) for a in s])[:n]


def block_bootstrap_ci(d, block=20, reps=1000, seed=2026) -> dict:
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = np.array([d[_block_idx(len(d), block, rng)].mean() for _ in range(reps)])
    return {"ci_low": float(np.quantile(m, 0.025)), "ci_high": float(np.quantile(m, 0.975))}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def model_confidence_set(L: pd.DataFrame, alpha=0.10, block=20, reps=1000, seed=2026) -> pd.DataFrame:
    """Hansen, Lunde & Nason (2011) MCS with the T_max statistic and a moving-block bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(L)
    idx = [_block_idx(n, block, rng) for _ in range(reps)]
    models = list(L.columns)
    out, pval_run = [], 0.0
    while len(models) > 1:
        X = L[models].to_numpy()
        dbar = X.mean(axis=0) - X.mean()                    # d_i. = mean loss of i minus average of the set
        boot = np.array([X[i].mean(axis=0) - X[i].mean() for i in idx])
        se = np.sqrt(((boot - dbar) ** 2).mean(axis=0))
        t = dbar / np.where(se > 0, se, np.inf)
        tmax = t.max()
        tb = ((boot - dbar) / np.where(se > 0, se, np.inf)).max(axis=1)
        p = float((tb >= tmax).mean())
        pval_run = max(pval_run, p)
        worst = models[int(np.argmax(t))]
        out.append({"model": worst, "mcs_p": pval_run, "in_mcs": pval_run >= alpha})
        if pval_run >= alpha:
            break
        models.remove(worst)
    for m in models:
        if m not in [o["model"] for o in out]:
            out.append({"model": m, "mcs_p": 1.0, "in_mcs": True})
    res = pd.DataFrame(out)
    res.loc[res["mcs_p"] >= alpha, "in_mcs"] = True
    return res


# ============================================================ layer 2: VaR and early warning
def kupiec(viol, p) -> dict:
    x = np.asarray(viol, bool)
    n, k = len(x), int(x.sum())
    ph = min(max(k / n, 1e-12), 1 - 1e-12)
    ll = lambda q: (n - k) * np.log(1 - q) + k * np.log(q)
    lr = -2 * (ll(p) - ll(ph))
    return {"n": n, "violations": k, "rate": k / n, "LR_pof": float(lr), "p_pof": float(stats.chi2.sf(lr, 1))}


def christoffersen(viol, p) -> dict:
    x = np.asarray(viol, int)
    a, b = x[:-1], x[1:]
    n00, n01, n10, n11 = [int(((a == i) & (b == j)).sum()) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
    c = lambda v: min(max(v, 1e-12), 1 - 1e-12)
    p01, p11 = c(n01 / max(n00 + n01, 1)), c(n11 / max(n10 + n11, 1))
    p1 = c((n01 + n11) / max(len(a), 1))
    ll0 = (n00 + n10) * np.log(1 - p1) + (n01 + n11) * np.log(p1)
    ll1 = n00 * np.log(1 - p01) + n01 * np.log(p01) + n10 * np.log(1 - p11) + n11 * np.log(p11)
    lr_ind = -2 * (ll0 - ll1)
    lr_cc = kupiec(x, p)["LR_pof"] + lr_ind
    return {"p_ind": float(stats.chi2.sf(lr_ind, 1)), "p_cc": float(stats.chi2.sf(lr_cc, 2))}


def var_table(F: pd.DataFrame, r_next: np.ndarray, levels, ann: int) -> pd.DataFrame:
    rows = []
    for m in F.columns:
        for lvl in levels:
            var = stats.norm.ppf(1 - lvl) * F[m].to_numpy() / np.sqrt(ann)
            v = r_next < var
            rows.append({"model": m, "level": lvl, **kupiec(v, 1 - lvl), **christoffersen(v, 1 - lvl)})
    return pd.DataFrame(rows)


def confusion(h, a) -> dict:
    h, a = np.asarray(h, bool), np.asarray(a, bool)
    return {"TP": int((h & a).sum()), "FP": int((~h & a).sum()), "FN": int((h & ~a).sum()), "TN": int((~h & ~a).sum())}


def sarlin_loss(h, a, mu: float) -> float:
    """L(mu) = mu*T1*P1 + (1-mu)*T2*P2 [S13][HS17]; T1 = FN/(TP+FN), T2 = FP/(FP+TN)."""
    c = confusion(h, a)
    pos, neg = c["TP"] + c["FN"], c["FP"] + c["TN"]
    n = pos + neg
    t1 = c["FN"] / pos if pos else 0.0
    t2 = c["FP"] / neg if neg else 0.0
    return mu * t1 * pos / n + (1 - mu) * t2 * neg / n


def select_cutoff(f_val, h_val, mu: float) -> dict:
    """Cutoff c minimizing the Sarlin loss on validation; alert iff forecast > c; ties -> highest c."""
    f_val, h_val = np.asarray(f_val, float), np.asarray(h_val, bool)
    u = np.unique(f_val)
    cands = np.concatenate([[np.nextafter(u[0], -np.inf)], u])
    best_c, best_l = cands[-1], np.inf
    for c in cands:
        l = sarlin_loss(h_val, f_val > c, mu)
        if l <= best_l:
            best_c, best_l = c, l
    return {"cutoff": float(best_c), "val_loss": float(best_l)}


def alert_metrics(h, a, score, mu: float | None = None) -> dict:
    """Confusion counts and rates. False alarms: FP; false-alarm rate = FP/(FP+TN) (T2 of [S13]);
    share of alerts that are false = FP/(TP+FP) = 1 - precision; missed-crisis rate = FN/(TP+FN) (T1)."""
    from sklearn.metrics import average_precision_score
    c = confusion(h, a)
    prec = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else 0.0
    rec = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    neg = c["FP"] + c["TN"]
    out = {**c, "precision": prec, "recall": rec, "F1": f1, "alert_rate": float(np.mean(a)),
           "false_alarm_rate": c["FP"] / neg if neg else np.nan,
           "false_alert_share": c["FP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else np.nan,
           "missed_rate": 1 - rec if np.isfinite(rec) else np.nan,
           "AP": float(average_precision_score(h, score)) if np.any(h) else np.nan}
    if mu is not None:
        out["sarlin_loss"] = sarlin_loss(h, a, mu)
    return out


# ============================================================ layer 3: economic value
def backtest(dates, r_ref, rf, yhat, sigma_target, band, cost_bps, max_w=1.0, assets_r=None, weights=None,
             monitor_every: int = 1):
    """Volatility targeting [MM17][HV18]. Target w* = min(max_w, sigma_target/yhat) is computed after close t and
    traded at close t+1 (signal delay 1), only when |w* - w| > band, and then to the band edge [L99].
    Cash earns rf [MM17]. Costs = |traded weight| x NAV x cost; a multi-asset risky sleeve is rebalanced daily to
    its fixed weights and that turnover is charged too. Row i = state after the close of day i.
    monitor_every > 1: the band rule is checked only every k-th trading day after the first trade (periodic
    monitoring as in Jaconetti et al., 2010); weights drift in between."""
    n = len(r_ref)
    c = cost_bps / 1e4
    wa = None if weights is None else np.asarray(weights, float)
    nav, w = 1.0, 0.0
    navs, ws, costs = np.zeros(n), np.zeros(n), np.zeros(n)
    started, i0 = False, None
    for i in range(n):
        if i > 0:                                            # 1) earn day i with the weight held since close i-1
            g_r, g_c = 1 + r_ref[i], 1 + rf[i]
            new_nav = nav * (w * g_r + (1 - w) * g_c)
            w = w * nav * g_r / new_nav if new_nav > 0 else 0.0
            nav = new_nav
            if wa is not None and len(wa) > 1 and assets_r is not None and w > 0:
                drift = wa * (1 + assets_r[i]) / np.dot(wa, 1 + assets_r[i])
                k = np.abs(drift - wa).sum() * w * nav * c
                costs[i] += k
                nav -= k
        if i > 0 and np.isfinite(yhat[i - 1]) and np.isfinite(sigma_target[i - 1]):   # 2) trade at close i
            tgt = min(max_w, sigma_target[i - 1] / max(yhat[i - 1], EPS))
            if not started:
                new, started, i0 = tgt, True, i
            elif monitor_every > 1 and (i - i0) % monitor_every != 0:
                new = w
            elif abs(tgt - w) > band:
                new = tgt - band if tgt > w else tgt + band
            else:
                new = w
            k = abs(new - w) * nav * c
            costs[i] += k
            nav -= k
            w = new
        navs[i], ws[i] = nav, w
    return pd.DataFrame({"nav": navs, "w": ws, "cost": costs}, index=dates)


def perf(nav: pd.Series, rf: pd.Series, w: pd.Series, cost: pd.Series, cost_bps: float, ann=252) -> dict:
    r = nav.pct_change().dropna()
    ex = r - rf.reindex(r.index).fillna(0)
    yrs = len(r) / ann
    dd = nav / nav.cummax() - 1
    return {"CAGR": float(nav.iloc[-1] ** (1 / yrs) - 1), "vol": float(r.std() * np.sqrt(ann)),
            "Sharpe": float(ex.mean() / ex.std() * np.sqrt(ann)), "MaxDD": float(-dd.min()),
            "turnover_per_year": float((cost / nav.shift(1).fillna(1.0)).sum() / (cost_bps / 1e4) / yrs)
            if cost_bps > 0 else float("nan"), "mean_weight": float(w.mean()),
            "cost_total_pct_of_initial": float(cost.sum() * 100)}


def sharpe_diff_test(ex1: np.ndarray, ex2: np.ndarray, lag: int = 5) -> dict:
    """Ledoit & Wolf (2008) HAC inference for the difference of two Sharpe ratios (delta method, Newey-West)."""
    x = np.column_stack([ex1, ex2])
    mu, m2 = x.mean(0), (x ** 2).mean(0)
    sh = mu / np.sqrt(m2 - mu ** 2)
    z = np.column_stack([x, x ** 2])
    zc = z - z.mean(0)
    n = len(z)
    psi = zc.T @ zc / n
    for k in range(1, lag + 1):
        g = zc[k:].T @ zc[:-k] / n
        psi += (1 - k / (lag + 1)) * (g + g.T)
    a, b, c, d = mu[0], mu[1], m2[0], m2[1]
    grad = np.array([c / (c - a * a) ** 1.5, -d / (d - b * b) ** 1.5, -0.5 * a / (c - a * a) ** 1.5, 0.5 * b / (d - b * b) ** 1.5])
    v = float(grad @ psi @ grad / n)
    diff = float(sh[0] - sh[1])
    if not np.isfinite(v) or v <= 1e-20:                    # identical return streams
        return {"sharpe_diff_daily": diff, "se": 0.0, "p_value": 1.0}
    se = np.sqrt(v)
    return {"sharpe_diff_daily": diff, "se": float(se), "p_value": float(2 * stats.norm.sf(abs(diff / se)))}
