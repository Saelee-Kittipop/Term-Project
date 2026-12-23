"""Permutation feature importance (Breiman, 2001; Fisher et al., 2019) for the LSTM-GARCH variants.

Added after the main results (exploratory, thesis section 4.9). The LSTM is retrained with the same
seeds and hyperparameters as an existing run (weights are not saved by the pipeline), the retrained
test forecasts are checked against the run's saved forecasts, and each input is permuted across test
samples (its whole 22-day sequence), 10 times per fold. Output: QLIKE sums per fold, feature and repeat.

usage: python scripts/xai_permutation.py --inputs DIR --root DIR --run-name formal_v2_cpucontrol \
           --override configs/explore_cpu_control.yaml --out xai_perm_raw.csv
"""
import sys, time, argparse, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volvix.pipeline import Run, load_config
from volvix import lstm as N, evaluate as E
ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True); ap.add_argument("--root", required=True)
ap.add_argument("--run-name", required=True); ap.add_argument("--override", default=None)
ap.add_argument("--out", default="xai_perm_raw.csv")
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
cfg = load_config(str(ROOT / "configs" / "formal_v2.yaml"), a.override)
r = Run(cfg, a.root, a.run_name, a.inputs, exploratory=True, log=lambda *x: None)
r.stage_data(); r.stage_tune()
arm = "b6040"; p = r.panels[arm]; assets = list(cfg["arms"][arm]["weights"]); L = cfg["features"]["lookback"]
ctrl = pd.concat([pd.read_parquet(f) for f in sorted((Path(a.root) / "runs" / a.run_name / "forecasts").glob(f"{arm}_w*.parquet"))])
ctrl = ctrl[ctrl.split == "test"]
R = 10
out = []
for m in ["LSTM_GARCH_VIX", "LSTM_GARCH"]:
    spec = cfg["features"]["variants"][m]
    for w in r.windows[arm]:
        t0 = time.time()
        X, Y, scal = N.window_arrays(p, w, assets, spec, L, r._garch_feat(arm, w.k))
        cols = scal["columns"]; Xt = X["test"]; n = len(Xt)
        tau = np.quantile(Y["train"], 0.9)
        variants = [Xt]; keys = [("none", -1)]
        for j, c in enumerate(cols):
            for rep in range(R):
                g = np.random.default_rng(1000 * j + rep); Xp = Xt.copy(); Xp[:, :, j] = Xt[g.permutation(n), :, j]
                variants.append(Xp); keys.append((c, rep))
        preds = []
        for seed in cfg["lstm"]["seeds"]:
            pr, _ = N.fit_predict(X["train"], Y["train"], X["val"], Y["val"], variants, r.hp, seed, cfg)
            preds.append(pr)
        ens = np.mean(preds, axis=0)               # (variants, n)
        base = ens[0]
        chk = np.abs(base - ctrl[ctrl.window == w.k][m].to_numpy()).max()
        for (c, rep), f in zip(keys, ens):
            out.append({"model": m, "window": w.k, "feature": c, "rep": rep, "chk": chk,
                        "qlike_sum": float(E.losses(Y["test"], f)["qlike"].sum()), "n": n,
                        "qlike_hi_sum": float(E.losses(Y["test"][Y["test"] > tau], f[Y["test"] > tau])["qlike"].sum()), "n_hi": int((Y["test"] > tau).sum())})
        print(m, w.k, f"{(time.time()-t0)/60:.1f}min chk={chk:.2e}", flush=True)
pd.DataFrame(out).to_csv(a.out, index=False)
