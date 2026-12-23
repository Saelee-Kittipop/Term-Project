"""The three LSTM models of [RS24].

LSTM: log returns + lagged volatility. LSTM-GARCH: + GARCH forecast. LSTM-GARCH-VIX: + VIX close.
Lookback 22, Min-Max scaling fitted on the training part, MSE loss, Adam, batch 64, 100 epochs,
early stopping with patience 10.
Optional (exploratory run only): linear time-decay sample weights in the training loss [LdP18, ch. 4].
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


FEATURE = {"lagged_vol": ["lagged_vol"], "garch_vol": ["garch"], "vix_close": ["vix"]}


def feature_columns(assets: list[str], spec: list[str]) -> list[str]:
    """Panel columns for a variant spec such as [log_returns, lagged_vol, garch_vol, vix_close]."""
    cols = []
    for f in spec:
        cols += [f"lr_{a}" for a in assets] if f == "log_returns" else FEATURE[f]
    return cols


class MinMax:
    """Min-Max scaler fitted on training rows only [RS24]."""
    def fit(self, X: np.ndarray):
        self.lo, self.hi = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        self.rng = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.lo) / self.rng


def sequences(F: np.ndarray, origins: np.ndarray, lookback: int) -> np.ndarray:
    return np.stack([F[t - lookback + 1:t + 1] for t in origins]).astype(np.float32)


class Net(nn.Module):
    def __init__(self, n_in: int, layers: int, units: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_in, units, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(units, 1)
        self.act = nn.Softplus()             # softplus instead of ReLU, so the forecast is always > 0

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.act(self.out(self.drop(h[:, -1, :]))).squeeze(-1)


def decay_weights(n: int, c: float) -> np.ndarray:
    """Linear time-decay weights [LdP18, ch. 4]: oldest training sample c, newest 1, rescaled to mean 1
    so the loss scale (and so the tuned learning rate) stays comparable with the unweighted MSE."""
    w = np.linspace(c, 1.0, n) if n > 1 else np.ones(1)
    return (w / w.mean()).astype(np.float32)


def fit_predict(Xtr, ytr, Xva, yva, Xpred_list, hp: dict, seed: int, cfg: dict) -> tuple[list[np.ndarray], dict]:
    c = cfg["lstm"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(Xtr.shape[2], hp["layers"], hp["units"], hp["dropout"]).to(DEVICE)
    with torch.no_grad():                    # start the output at the training mean of y (helps training converge)
        m = float(np.mean(ytr))
        net.out.bias.fill_(float(np.log(np.expm1(m))))
    opt = torch.optim.Adam(net.parameters(), lr=hp["learning_rate"])
    lossf = nn.MSELoss()
    tX, ty = torch.tensor(Xtr, device=DEVICE), torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    vX, vy = torch.tensor(Xva, device=DEVICE), torch.tensor(yva, dtype=torch.float32, device=DEVICE)
    decay = c.get("decay_oldest_weight")    # None in the main run: unweighted MSE, code path unchanged
    tw = torch.tensor(decay_weights(len(ytr), decay), device=DEVICE) if decay is not None else None
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, wait, ep_run = np.inf, None, 0, 0
    for ep in range(c["max_epochs"]):
        net.train()
        perm = torch.randperm(len(tX), generator=g).to(DEVICE)
        for i in range(0, len(tX), c["batch_size"]):
            b = perm[i:i + c["batch_size"]]
            opt.zero_grad()
            if tw is None:
                loss = lossf(net(tX[b]), ty[b])
            else:                            # weighted MSE on the training batch; validation stays unweighted
                loss = (tw[b] * (net(tX[b]) - ty[b]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(lossf(net(vX), vy))
        ep_run = ep + 1
        if v < best - 1e-12:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= c["patience"]:
                break
    net.load_state_dict(best_state)
    net.eval()
    outs = []
    with torch.no_grad():
        for X in Xpred_list:
            outs.append(net(torch.tensor(X, device=DEVICE)).cpu().numpy().astype(float))
    info = {"val_mse": best, "epochs": ep_run}
    del net, opt, tX, ty, vX, vy, tw
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return outs, info


def window_arrays(panel: pd.DataFrame, w, assets: list[str], spec: list[str], lookback: int, garch=None):
    """garch: per-window GARCH volatility feature on the panel rows (from r/garch_formal_v2.R), NaN elsewhere."""
    cols = feature_columns(assets, spec)
    if "garch" in cols:
        if garch is None:
            raise ValueError("variant needs the GARCH feature from the R stage")
        panel = panel.assign(garch=garch)
    F = panel[cols].to_numpy(float)
    fit_rows = np.arange(w.train[0] - lookback + 1, w.train[-1] + 1)
    need = np.arange(w.train[0] - lookback + 1, w.test[-1] + 1)
    if np.isnan(F[need]).any():
        raise ValueError(f"window {w.k}: missing feature values in {cols}")
    sc = MinMax().fit(F[fit_rows])
    Fs = sc.transform(F)
    y = panel["y"].to_numpy(float)
    X = {s: sequences(Fs, getattr(w, s), lookback) for s in ("train", "val", "test")}
    Y = {s: y[getattr(w, s)].astype(np.float32) for s in ("train", "val", "test")}
    return X, Y, {"columns": cols, "min": sc.lo.tolist(), "max": sc.hi.tolist()}


def tune(panel: pd.DataFrame, w, assets: list[str], cfg: dict, garch=None, storage: str | None = None,
         log=print) -> dict:
    """Optuna TPE on the validation MSE of the first window (mean over the variants and seeds).
    If `storage` (SQLite file) is given, a study stopped by a disconnect continues from the finished trials."""
    import optuna
    tc = cfg["lstm"]["tuning"]
    sp = tc["space"]
    L = cfg["features"]["lookback"]
    variants = cfg["features"]["variants"]
    names = list(variants) if tc.get("variants", "all") == "all" else list(tc["variants"])
    data = {m: window_arrays(panel, w, assets, variants[m], L, garch) for m in names}

    def objective(trial):
        hp = {"layers": trial.suggest_categorical("layers", sp["layers"]),
              "units": trial.suggest_categorical("units", sp["units"]),
              "dropout": trial.suggest_categorical("dropout", sp["dropout"]),
              "learning_rate": trial.suggest_categorical("learning_rate", sp["learning_rate"])}
        vals = []
        for m in names:
            X, Y, _ = data[m]
            for s in cfg["lstm"]["seeds"]:
                _, info = fit_predict(X["train"], Y["train"], X["val"], Y["val"], [], hp, s, cfg)
                vals.append(info["val_mse"])
        return float(np.mean(vals))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=2026),
                                storage=storage, study_name="formal_v2_lstm", load_if_exists=storage is not None)
    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if done:
        log(f"  resume Optuna study: {done} trials already complete")
    study.optimize(objective, n_trials=max(0, tc["trials"] - done),
                   callbacks=[lambda s, t: log(f"  trial {t.number}: {t.value:.6g} {t.params}")])
    trials = [{"number": t.number, "value": t.value, **t.params} for t in study.trials
              if t.state == optuna.trial.TrialState.COMPLETE]
    return {"best_params": study.best_params, "best_value": study.best_value, "trials": trials,
            "tuned_variants": names, "runs_per_trial": len(names) * len(cfg["lstm"]["seeds"])}
