"""Tests for the parts that matter most for valid results: target, windows and purge, scaler,
alert loss and backtest timing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volvix import evaluate as E  # noqa: E402
from volvix.data import build_panel, synthetic_inputs  # noqa: E402
from volvix.lstm import window_arrays  # noqa: E402
from volvix.pipeline import load_config  # noqa: E402
from volvix.windows import check_no_overlap, eligible_origins, make_windows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _setup(tmp_path):
    synthetic_inputs(tmp_path, n=1500)
    cfg = load_config(ROOT / "configs" / "formal_v2.yaml", ROOT / "configs" / "synthetic_test.yaml")
    p, _ = build_panel(cfg, tmp_path, "b6040")
    return cfg, p


def test_target_is_forward_sample_sd(tmp_path):
    cfg, p = _setup(tmp_path)
    t = 100
    expect = np.std(p["r_ref"].iloc[t + 1:t + 6].to_numpy(), ddof=1) * np.sqrt(252)
    assert np.isclose(p["y"].iloc[t], expect)
    assert np.isclose(p["r_ref"].iloc[t], 0.6 * p["r_SPY"].iloc[t] + 0.4 * p["r_IEF"].iloc[t])


def test_windows_purged_and_rolling(tmp_path):
    cfg, p = _setup(tmp_path)
    sp = cfg["splits"]
    org = eligible_origins(p, cfg["features"]["lookback"], cfg["data"]["test_end"])
    ws = make_windows(org, sp["train"], sp["validation"], sp["test"], sp["purge"])
    assert len(ws) >= 2
    for w in ws:
        check_no_overlap(w, p, cfg["target"]["horizon"])
        assert len(w.train) == sp["train"] - sp["purge"] and len(w.val) == sp["validation"] - sp["purge"]
    assert ws[1].train[0] - ws[0].train[0] == sp["test"]           # step = test length (refit every 252 in formal)
    assert ws[1].test[0] == ws[0].test[-1] + 1                      # contiguous test blocks


def test_scaler_uses_training_rows_only(tmp_path):
    cfg, p = _setup(tmp_path)
    sp = cfg["splits"]
    org = eligible_origins(p, cfg["features"]["lookback"], cfg["data"]["test_end"])
    w = make_windows(org, sp["train"], sp["validation"], sp["test"], sp["purge"])[0]
    p2 = p.copy()
    p2.iloc[w.val[0]:, p2.columns.get_loc("vix")] = 1e6             # change only post-training data
    _, _, s1 = window_arrays(p, w, ["SPY", "IEF"], ["log_returns", "lagged_vol", "vix_close"], 22)
    _, _, s2 = window_arrays(p2, w, ["SPY", "IEF"], ["log_returns", "lagged_vol", "vix_close"], 22)
    assert s1["max"] == s2["max"] and s1["min"] == s2["min"]


def test_sarlin_cutoff_prefers_recall_at_high_mu():
    rng = np.random.default_rng(0)
    y = rng.random(2000)
    f = y + rng.normal(0, 0.2, 2000)
    h = y > 0.9
    c_hi = E.select_cutoff(f, h, 0.8)["cutoff"]
    c_lo = E.select_cutoff(f, h, 0.5)["cutoff"]
    assert c_hi <= c_lo                                              # missing a crisis costs more -> lower cutoff


def test_backtest_signal_delay_and_cap():
    d = pd.bdate_range("2020-01-01", periods=6)
    r = np.array([0, 0.01, -0.02, 0.0, 0.01, 0.0])
    rf = np.zeros(6)
    yhat = np.array([0.40, 0.10, 0.10, 0.10, 0.10, 0.10])
    sig = np.full(6, 0.20)
    bt = E.backtest(d, r, rf, yhat, sig, band=0.0, cost_bps=0.0)
    assert bt["w"].iloc[0] == 0.0                     # nothing held before the first signal is traded
    assert np.isclose(bt["w"].iloc[1], 0.5)           # target from close 0 (0.2/0.4) traded at close 1
    assert np.isclose(bt["nav"].iloc[1], 1.0)         # day-1 return earned with weight 0
    assert bt["w"].max() <= 1.0                       # no leverage


def test_vix_lag_option(tmp_path):
    cfg, p0 = _setup(tmp_path)
    cfg["features"]["vix_lag"] = 1
    p1, rep = build_panel(cfg, tmp_path, "b6040")
    assert rep["vix_lag"] == 1
    common = p0.index.intersection(p1.index)[5:50]
    prev = p0["vix"].shift(1).reindex(common)
    assert np.allclose(p1["vix"].reindex(common), prev)


def test_alert_metrics_false_alarms():
    h = np.array([1, 1, 0, 0, 0, 0], bool)
    a = np.array([1, 0, 1, 0, 0, 0], bool)
    m = E.alert_metrics(h, a, a.astype(float), mu=0.8)
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (1, 1, 1, 3)
    assert np.isclose(m["false_alarm_rate"], 1 / 4) and np.isclose(m["false_alert_share"], 1 / 2)
    assert np.isclose(m["sarlin_loss"], 0.8 * 0.5 * 2 / 6 + 0.2 * 0.25 * 4 / 6)


def test_backtest_periodic_monitoring():
    n = 40
    dates = pd.bdate_range("2020-01-01", periods=n)
    r = np.zeros(n); rf = np.zeros(n); sig = np.full(n, 0.10)
    yh = np.where(np.arange(n) % 2 == 0, 0.10, 0.20)      # target weight flips 1.0 / 0.5 every day
    d1 = E.backtest(dates, r, rf, yh, sig, band=0.05, cost_bps=10)
    d5 = E.backtest(dates, r, rf, yh, sig, band=0.05, cost_bps=10, monitor_every=5)
    assert d5["cost"].sum() < d1["cost"].sum()
    w = d5["w"].to_numpy()
    changes = np.flatnonzero(np.abs(np.diff(w)) > 1e-12) + 1
    first = np.flatnonzero(w > 0)[0]
    assert all((c - first) % 5 == 0 for c in changes)    # trades only on monitoring days


def test_decay_weights_linear_mean_one():
    from volvix.lstm import decay_weights
    w = decay_weights(5, 0.5)
    assert np.isclose(w.mean(), 1.0) and np.all(np.diff(w) > 0)
    assert np.isclose(w[0] / w[-1], 0.5)


def test_no_decay_matches_main_config():
    cfg = load_config(ROOT / "configs" / "formal_v2.yaml")
    assert cfg["lstm"].get("decay_oldest_weight") is None             # main run: unweighted MSE
    cfg2 = load_config(ROOT / "configs" / "formal_v2.yaml", ROOT / "configs" / "explore_decay.yaml")
    assert cfg2["lstm"]["decay_oldest_weight"] == 0.5 and cfg2["lstm"]["tuning"]["reuse_from"] == "formal_v2"
    assert cfg2["lstm"]["seeds"] == cfg["lstm"]["seeds"]
