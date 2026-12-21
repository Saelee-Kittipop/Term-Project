"""Inputs -> one daily panel per arm: returns, features, target y, and a data-quality report."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ny_dates(ts) -> pd.DatetimeIndex:
    return (pd.to_datetime(np.asarray(ts, dtype="int64"), unit="s", utc=True)
            .tz_convert("America/New_York").tz_localize(None).normalize())


def load_yahoo(path: Path) -> pd.DataFrame:
    """Yahoo chart API v8 JSON -> DataFrame[close, adjclose] indexed by New York trading date."""
    j = json.loads(Path(path).read_text())
    if j["chart"].get("error"):
        raise ValueError(f"{path.name}: Yahoo error {j['chart']['error']}")
    r = j["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    close = np.array(q["close"], dtype=float)
    adj = np.array(r["indicators"]["adjclose"][0]["adjclose"], dtype=float) if r["indicators"].get("adjclose") else close
    df = pd.DataFrame({"close": close, "adjclose": adj}, index=_ny_dates(r["timestamp"]))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "date"
    return df


def load_vix(path: Path) -> pd.Series:
    v = pd.read_csv(path)
    v.columns = [c.strip().upper() for c in v.columns]
    s = pd.Series(v["CLOSE"].astype(float).to_numpy(), index=pd.to_datetime(v["DATE"], format="%m/%d/%Y"), name="vix")
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_rf(path: Path) -> pd.Series:
    """Kenneth French daily factors (CSV or the original zip) -> daily RF in decimals."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            text = z.read(z.namelist()[0]).decode("latin-1")
    else:
        text = path.read_text(encoding="latin-1")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.replace(" ", "").startswith(",Mkt-RF"))
    rows = []
    for l in lines[start + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 5 or not parts[0].isdigit() or len(parts[0]) != 8:
            break
        rows.append((parts[0], float(parts[4])))
    s = pd.Series([v / 100.0 for _, v in rows], index=pd.to_datetime([d for d, _ in rows], format="%Y%m%d"), name="rf")
    return s.sort_index()


def build_panel(cfg: dict, inputs: Path, arm: str) -> tuple[pd.DataFrame, dict]:
    """Daily panel on the common trading dates of the arm's ETFs, VIX and RF, from cfg.data.start."""
    inputs = Path(inputs)
    files = cfg["data"]["files"]
    weights = cfg["arms"][arm]["weights"]
    assets = list(weights)
    px = {a: load_yahoo(inputs / files[a]) for a in assets}
    vix = load_vix(inputs / files["VIX"])
    rf_path = inputs / files["RF"]
    if not rf_path.exists() and rf_path.with_name(rf_path.stem + "_CSV.zip").exists():
        rf_path = rf_path.with_name(rf_path.stem + "_CSV.zip")
    rf = load_rf(rf_path)

    first_common = max(p["adjclose"].first_valid_index() for p in px.values())
    idx = px[assets[0]].index
    for a in assets[1:]:
        idx = idx.intersection(px[a].index)
    idx = idx[idx >= first_common]
    start = pd.Timestamp(cfg["data"]["start"])
    rep: dict = {"arm": arm, "assets": assets, "weights": weights,
                 "first_common_price_date": str(first_common.date())}
    adj = pd.DataFrame({a: px[a]["adjclose"].reindex(idx) for a in assets})
    rep["rows_before_cleaning"] = int(len(adj))
    rep["missing_adjclose"] = {a: int(adj[a].isna().sum()) for a in assets}
    rep["non_positive_prices"] = int((adj <= 0).sum().sum())
    adj = adj.dropna()
    ret = adj.pct_change()
    # keep dates with VIX and RF; VIX/RF never forward-filled
    d = pd.DataFrame(index=adj.index)
    for a in assets:
        d[f"r_{a}"] = ret[a]
        d[f"lr_{a}"] = np.log1p(ret[a])
    d["vix"] = vix.reindex(d.index)
    lag = int(cfg["features"].get("vix_lag", 0))        # 0 = VIX close of day t (main); 1 = robustness, day t-1
    if lag:
        d["vix"] = d["vix"].shift(lag)
    rep["vix_lag"] = lag
    d["rf"] = rf.reindex(d.index)
    rep["dates_missing_vix"] = int(d["vix"].isna().sum())
    rep["dates_missing_rf"] = int(d["rf"].isna().sum())
    rep["last_rf_date"] = str(rf.index.max().date())
    d = d[d.index >= start]
    d = d.dropna(subset=[f"r_{a}" for a in assets] + ["vix"])
    w = np.array([weights[a] for a in assets])
    d["r_ref"] = d[[f"r_{a}" for a in assets]].to_numpy() @ w            # daily-rebalanced fixed weights
    d["lr_ref"] = np.log1p(d["r_ref"])
    ann = cfg["target"]["annualization"]
    vw = cfg["features"]["vol_window"]
    d["lagged_vol"] = d["lr_ref"].rolling(vw).std(ddof=1) * np.sqrt(ann)
    h = cfg["target"]["horizon"]
    fwd = np.column_stack([d["r_ref"].shift(-k).to_numpy() for k in range(1, h + 1)])
    d["y"] = np.std(fwd, axis=1, ddof=cfg["target"]["ddof"]) * np.sqrt(ann)
    d.loc[np.isnan(fwd).any(axis=1), "y"] = np.nan
    d["y_end"] = pd.Series(d.index, index=d.index).shift(-h)
    gaps = pd.Series(d.index).diff().dt.days
    rep.update({"first_date": str(d.index.min().date()), "last_date": str(d.index.max().date()), "rows": int(len(d)),
                "calendar_gaps_over_4_days": int((gaps > 4).sum()),
                "extreme_returns": {a: int((d[f"r_{a}"].abs() > cfg["data"]["extreme_return_flag"]).sum()) for a in assets},
                "rf_missing_in_panel": int(d["rf"].isna().sum())})
    return d, rep


def input_manifest(cfg: dict, inputs: Path) -> dict:
    out = {}
    for k, name in cfg["data"]["files"].items():
        p = Path(inputs) / name
        if not p.exists() and k == "RF" and p.with_name(p.stem + "_CSV.zip").exists():
            p = p.with_name(p.stem + "_CSV.zip")
        out[k] = {"file": p.name, "exists": p.exists(), "sha256": sha256(p) if p.exists() else None,
                  "bytes": p.stat().st_size if p.exists() else None}
    return out


def gspc_check(cfg: dict, inputs: Path, panel_spy: pd.DataFrame) -> dict:
    """Replication check: Y built from ^GSPC (anchor data) vs Y from SPY on the same dates."""
    p = Path(inputs) / cfg["data"]["files"]["GSPC"]
    if not p.exists():
        return {"available": False}
    g = load_yahoo(p)["close"].reindex(panel_spy.index)
    r = g.pct_change()
    h, ann = cfg["target"]["horizon"], cfg["target"]["annualization"]
    fwd = np.column_stack([r.shift(-k).to_numpy() for k in range(1, h + 1)])
    yg = pd.Series(np.std(fwd, axis=1, ddof=1) * np.sqrt(ann), index=panel_spy.index)
    m = yg.notna() & panel_spy["y"].notna()
    return {"available": True, "n": int(m.sum()), "corr_y_gspc_vs_spy": float(np.corrcoef(yg[m], panel_spy["y"][m])[0, 1]),
            "mean_abs_diff_pp": float((yg[m] - panel_spy["y"][m]).abs().mean() * 100)}


def synthetic_inputs(out: Path, n: int = 2600, seed: int = 7) -> None:
    """Write fake input files in the real formats (pipeline tests only)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=n)
    h = np.zeros(n)
    eps = rng.standard_normal(n)
    r = np.zeros(n)
    h[0] = 1e-4
    for t in range(1, n):
        h[t] = 2e-6 + 0.09 * r[t - 1] ** 2 + 0.89 * h[t - 1]
        r[t] = np.sqrt(h[t]) * eps[t]
    bond = 0.3 * np.sqrt(h) * rng.standard_normal(n) - 0.2 * r
    vix = np.clip(100 * np.sqrt(252 * h) * 1.1 + rng.normal(0, 1, n), 9, 90)
    ts = [int(pd.Timestamp(d).tz_localize("America/New_York").replace(hour=9, minute=30).tz_convert("UTC").timestamp()) for d in dates]
    for name, rr in (("SPY", r), ("IEF", bond), ("GSPC", r)):
        p = 100 * np.cumprod(1 + rr)
        j = {"chart": {"error": None, "result": [{"meta": {"symbol": name}, "timestamp": ts,
                                                  "indicators": {"quote": [{"close": p.tolist()}], "adjclose": [{"adjclose": p.tolist()}]}}]}}
        (out / f"volvix_yahoo_chart_{name}.json").write_text(json.dumps(j))
    pd.DataFrame({"DATE": dates.strftime("%m/%d/%Y"), "OPEN": vix, "HIGH": vix, "LOW": vix, "CLOSE": vix}).to_csv(out / "VIX_History.csv", index=False)
    buf = io.StringIO()
    buf.write("synthetic\n\n,Mkt-RF,SMB,HML,RF\n")
    for d in dates:
        buf.write(f"{d:%Y%m%d},0.01,0.0,0.0,0.008\n")
    buf.write("\n")
    (out / "F-F_Research_Data_Factors_daily.csv").write_text(buf.getvalue())
