"""LSTM of [RS24]: inputs log returns + lagged volatility (+ VIX close in model B), lookback 22, Min-Max scaling
fitted on the training block, MSE loss, Adam, batch 64, 100 epochs, early stopping patience 10."""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def feature_columns(panel: pd.DataFrame, assets: list[str], model: str) -> list[str]:
    cols = [f"lr_{a}" for a in assets] + ["lagged_vol"]
    return cols + ["vix"] if model == "B" else cols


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
        self.act = nn.Softplus()             # DEVIATION from ReLU: strictly positive volatility

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.act(self.out(self.drop(h[:, -1, :]))).squeeze(-1)


def fit_predict(Xtr, ytr, Xva, yva, Xpred_list, hp: dict, seed: int, cfg: dict) -> tuple[list[np.ndarray], dict]:
    c = cfg["lstm"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(Xtr.shape[2], hp["layers"], hp["units"], hp["dropout"]).to(DEVICE)
    with torch.no_grad():                    # start at the training mean of y (implementation detail, aids convergence)
        m = float(np.mean(ytr))
        net.out.bias.fill_(float(np.log(np.expm1(m))))
    opt = torch.optim.Adam(net.parameters(), lr=hp["learning_rate"])
    lossf = nn.MSELoss()
    tX, ty = torch.tensor(Xtr, device=DEVICE), torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    vX, vy = torch.tensor(Xva, device=DEVICE), torch.tensor(yva, dtype=torch.float32, device=DEVICE)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, wait, ep_run = np.inf, None, 0, 0
    for ep in range(c["max_epochs"]):
        net.train()
        perm = torch.randperm(len(tX), generator=g).to(DEVICE)
        for i in range(0, len(tX), c["batch_size"]):
            b = perm[i:i + c["batch_size"]]
            opt.zero_grad()
            loss = lossf(net(tX[b]), ty[b])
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
    del net, opt, tX, ty, vX, vy
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return outs, info


def window_arrays(panel: pd.DataFrame, w, assets: list[str], model: str, lookback: int):
    cols = feature_columns(panel, assets, model)
    F = panel[cols].to_numpy(float)
    fit_rows = np.arange(w.train[0] - lookback + 1, w.train[-1] + 1)
    sc = MinMax().fit(F[fit_rows])
    Fs = sc.transform(F)
    y = panel["y"].to_numpy(float)
    X = {s: sequences(Fs, getattr(w, s), lookback) for s in ("train", "val", "test")}
    Y = {s: y[getattr(w, s)].astype(np.float32) for s in ("train", "val", "test")}
    return X, Y, {"columns": cols, "min": sc.lo.tolist(), "max": sc.hi.tolist()}


def tune(panel: pd.DataFrame, w, assets: list[str], cfg: dict, log=print) -> dict:
    """Optuna TPE on the validation MSE of the first window, averaged over models A and B and the seeds."""
    import optuna
    sp = cfg["lstm"]["tuning"]["space"]
    L = cfg["features"]["lookback"]
    data = {m: window_arrays(panel, w, assets, m, L) for m in ("A", "B")}

    def objective(trial):
        hp = {"layers": trial.suggest_categorical("layers", sp["layers"]),
              "units": trial.suggest_categorical("units", sp["units"]),
              "dropout": trial.suggest_categorical("dropout", sp["dropout"]),
              "learning_rate": trial.suggest_categorical("learning_rate", sp["learning_rate"])}
        vals = []
        for m in ("A", "B"):
            X, Y, _ = data[m]
            for s in cfg["lstm"]["seeds"]:
                _, info = fit_predict(X["train"], Y["train"], X["val"], Y["val"], [], hp, s, cfg)
                vals.append(info["val_mse"])
        return float(np.mean(vals))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=2026))
    study.optimize(objective, n_trials=cfg["lstm"]["tuning"]["trials"],
                   callbacks=[lambda s, t: log(f"  trial {t.number}: {t.value:.6g} {t.params}")])
    trials = [{"number": t.number, "value": t.value, **t.params} for t in study.trials]
    return {"best_params": study.best_params, "best_value": study.best_value, "trials": trials}
