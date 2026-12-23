"""formal_v2 pipeline: data -> diagnostics -> GARCH in R -> tuning -> rolling forecasts -> evaluation -> backtest -> figures.

Every stage writes to <root>/runs/<run>/ and skips work already on disk, so a Colab disconnect only loses the
window in progress.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import baselines as B
from . import data as D
from . import evaluate as E
from . import lstm as N
from .windows import check_no_overlap, eligible_origins, make_windows

def model_lists(cfg: dict):
    """Benchmarks, LSTM variants, all models, VIX ablation pairs and the other LSTM-vs-LSTM pairs."""
    b = cfg["baselines"]
    base = ["HV", "EWMA", "GARCH"] + (["HAR"] if b.get("har") else []) + (["HAR_IV"] if b.get("har_iv") else [])
    dl = list(cfg["features"]["variants"])
    pairs = [("LSTM_GARCH_VIX", "LSTM_GARCH")] + ([("HAR_IV", "HAR")] if b.get("har") and b.get("har_iv") else [])
    dl_pairs = [(a, c) for i, a in enumerate(dl) for c in dl[:i] if (a, c) not in pairs]
    return base, dl, base + dl, pairs, dl_pairs


def _json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def load_config(path: str, *overrides: str | None) -> dict:
    """Config plus override YAMLs merged in order (dicts merge, lists and scalars replace)."""
    def merge(a, b):
        for k, v in b.items():
            a[k] = merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return a
    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides:
        if o:
            cfg = merge(cfg, yaml.safe_load(Path(o).read_text()))
    return cfg


class Run:
    def __init__(self, cfg: dict, root: str, name: str, inputs: str, exploratory: bool = False, log=print):
        self.cfg, self.inputs, self.log = cfg, Path(inputs), log
        self.dir = Path(root) / "runs" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        if cfg.get("status") != "FROZEN" and not exploratory:
            raise SystemExit("Config status is not FROZEN. Freeze configs/formal_v2.yaml first, or pass --exploratory.")
        self.label = "FORMAL" if cfg.get("status") == "FROZEN" and not exploratory else "EXPLORATORY"
        self.arms = list(cfg.get("run_arms") or cfg["arms"])   # portfolios run in this call
        self.panels, self.windows = {}, {}
        self.base_models, self.dl_models, self.models, self.vix_pairs, self.dl_pairs = model_lists(cfg)
        self.garch_engine = cfg["baselines"]["garch"].get("engine", "python")

    # ------------------------------------------------------------------ stage: data
    def stage_data(self):
        cfg = self.cfg
        man = {"label": self.label, "protocol_version": cfg["protocol_version"], "status": cfg.get("status"),
               "config_sha256": hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest(),
               "inputs": D.input_manifest(cfg, self.inputs), "python": platform.python_version(),
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        try:
            man["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                               cwd=Path(__file__).parent).stdout.strip()
        except Exception:                                      # noqa: BLE001
            man["git_commit"] = None
        import torch
        man["torch"], man["cuda"] = torch.__version__, torch.cuda.is_available()
        missing = [k for k, v in man["inputs"].items() if not v["exists"] and k != "GSPC"]
        if missing:
            raise SystemExit(f"Missing input files: {missing} in {self.inputs}"
                             + (" (--inputs is empty: on Colab run the first cell, Drive mount, first)" if str(self.inputs) in ("", ".") else ""))
        _json(self.dir / "manifest.json", man)
        (self.dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        reports = {}
        L = cfg["features"]["lookback"]
        sp = cfg["splits"]
        for arm in self.arms:
            p, rep = D.build_panel(cfg, self.inputs, arm)
            (self.dir / "data").mkdir(exist_ok=True)
            p.to_parquet(self.dir / "data" / f"{arm}_panel.parquet")
            org = eligible_origins(p, L, cfg["data"]["test_end"])
            ws = make_windows(org, sp["train"], sp["validation"], sp["test"], sp["purge"])
            for w in ws:
                check_no_overlap(w, p, cfg["target"]["horizon"])
            self.panels[arm], self.windows[arm] = p, ws
            rep["eligible_origins"] = int(len(org))
            self._export_r(arm, p, ws)
            rep["windows"] = [w.summary(p.index) for w in ws]
            reports[arm] = rep
            self.log(f"[data] {arm}: {rep['first_date']}..{rep['last_date']} rows={rep['rows']} windows={len(ws)} "
                     f"test {ws[0].summary(p.index)['test'][0]}..{ws[-1].summary(p.index)['test'][1]}")
        if "spy" in cfg["arms"]:                      # data check: Y from SPY vs Y from ^GSPC (anchor's series)
            sp = self.panels["spy"] if "spy" in self.panels else D.build_panel(cfg, self.inputs, "spy")[0]
            reports["gspc_replication_check"] = D.gspc_check(cfg, self.inputs, sp)
        _json(self.dir / "data" / "data_report.json", reports)
        return reports

    def _export_r(self, arm: str, p: pd.DataFrame, ws) -> None:
        """Plain CSV inputs for r/garch_formal_v2.R (rows are 0-based panel positions)."""
        d = self.dir / "data"
        pd.DataFrame({"row": np.arange(len(p)), "date": p.index.strftime("%Y-%m-%d"), "r_ref": p["r_ref"].to_numpy()}
                     ).to_csv(d / f"{arm}_r_input.csv", index=False, float_format="%.12g")
        rows = [pd.DataFrame({"window": w.k, "split": s, "row": getattr(w, s)}) for w in ws for s in ("train", "val", "test")]
        pd.concat(rows).to_csv(d / f"{arm}_windows.csv", index=False)
        g = self.cfg["baselines"]["garch"]
        pd.DataFrame({"key": ["p", "q", "horizon", "annualization", "arms", "dist", "lookback"],
                      "value": [",".join(map(str, g["p"])), ",".join(map(str, g["q"])), self.cfg["target"]["horizon"],
                                self.cfg["target"]["annualization"], ",".join(self.arms), g["dist"],
                                self.cfg["features"]["lookback"]]}
                     ).to_csv(d / "r_settings.csv", index=False)

    # ------------------------------------------------------------------ stage: GARCH in R (rugarch)
    def stage_garch_r(self):
        if self.garch_engine != "r":
            self.log("[garch_r] engine is python; skipped")
            return
        import shutil
        if all((self.dir / "garch_r" / f"{a}_{kind}.csv").exists() for a in self.arms
               for kind in ("garch_forecasts", "garch_feature")):      # e.g. produced in RStudio and uploaded
            self._check_r_inputs()
            self.log("[garch_r] reuse existing R output (inputs match)")
            return
        rs = shutil.which("Rscript")
        if rs is None:
            raise SystemExit("Rscript not found. Install R and rugarch (see README), or run r/garch_formal_v2.R in RStudio.")
        script = Path(__file__).resolve().parents[2] / "r" / "garch_formal_v2.R"
        t0 = time.time()
        proc = subprocess.run([rs, str(script), str(self.dir)], text=True)
        if proc.returncode != 0:
            raise SystemExit(f"R GARCH step failed (exit {proc.returncode})")
        self.log(f"[garch_r] done in {(time.time() - t0) / 60:.1f} min")

    def _check_r_inputs(self) -> None:
        """The R output must come from exactly the data/ files of this run (md5 written by the R script)."""
        import hashlib
        f = self.dir / "garch_r" / "inputs_md5.csv"
        if not f.exists():
            raise SystemExit(f"{f} not found: rerun r/garch_formal_v2.R on this run's data/ folder")
        rec = pd.read_csv(f).set_index("file")["md5"]
        for name, md5 in rec.items():
            now = hashlib.md5((self.dir / "data" / name).read_bytes()).hexdigest()
            if now != md5:
                raise SystemExit(f"data/{name} changed since the R run: rerun r/garch_formal_v2.R")

    def _garch_r(self, arm: str) -> pd.DataFrame:
        f = self.dir / "garch_r" / f"{arm}_garch_forecasts.csv"
        if not f.exists():
            raise SystemExit(f"{f} not found: run the stage garch_r (or r/garch_formal_v2.R in RStudio) first")
        g = pd.read_csv(f, parse_dates=["date"])
        return g.set_index(["window", "split", "date"])["GARCH"]

    def _garch_feat(self, arm: str, k: int) -> np.ndarray:
        """GARCH volatility feature for LSTM-GARCH variants: real-time values on the panel rows of window k."""
        f = self.dir / "garch_r" / f"{arm}_garch_feature.csv"
        if not f.exists():
            raise SystemExit(f"{f} not found: run the stage garch_r first")
        if not hasattr(self, "_gf"):
            self._gf = {}
        if arm not in self._gf:
            self._gf[arm] = pd.read_csv(f)
        g = self._gf[arm]
        g = g[g["window"] == k]
        out = np.full(len(self.panels[arm]), np.nan)
        out[g["row"].to_numpy()] = g["garch_feat"].to_numpy()
        return out

    # ------------------------------------------------------------------ stage: diagnostics (training block of window 0)
    def stage_diagnostics(self):
        from arch.unitroot import ADF, KPSS, PhillipsPerron, ZivotAndrews
        from scipy import stats
        from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
        out = {}
        for arm in self.arms:
            p, w = self.panels[arm], self.windows[arm][0]
            seg = p.iloc[w.train[0]:w.train[-1] + 1]
            series = {"r_ref": seg["r_ref"], "log_y": np.log(seg["y"]), "lagged_vol": seg["lagged_vol"],
                      "vix": seg["vix"], "dlog_vix": np.log(seg["vix"]).diff()}
            rows = []
            for k, s in series.items():
                s = s.dropna()
                rows.append({"series": k, "n": len(s), "ADF_p": ADF(s, trend="c", method="aic").pvalue,
                             "PP_p": PhillipsPerron(s, trend="c").pvalue, "KPSS_p": KPSS(s, trend="c").pvalue,
                             "ZA_p": ZivotAndrews(s, trend="c", method="aic").pvalue})
            st = pd.DataFrame(rows)
            (self.dir / "diagnostics").mkdir(exist_ok=True)
            st.to_csv(self.dir / "diagnostics" / f"{arm}_stationarity_train_w0.csv", index=False)
            r = seg["r_ref"].dropna() * 100
            lb = acorr_ljungbox(r, lags=[10], return_df=True)
            lb2 = acorr_ljungbox(r ** 2, lags=[10], return_df=True)
            out[arm] = {"n": int(len(r)), "jarque_bera_p": float(stats.jarque_bera(r).pvalue),
                        "excess_kurtosis": float(stats.kurtosis(r)), "skew": float(stats.skew(r)),
                        "ljung_box_r_10_p": float(lb.lb_pvalue.iloc[0]), "ljung_box_r2_10_p": float(lb2.lb_pvalue.iloc[0]),
                        "arch_lm_5_p": float(het_arch(r - r.mean(), nlags=5)[1])}
            self.log(f"[diag] {arm}: ARCH-LM p={out[arm]['arch_lm_5_p']:.3g}, excess kurtosis={out[arm]['excess_kurtosis']:.2f}")
        _json(self.dir / "diagnostics" / "pre_garch.json", out)
        return out

    # ------------------------------------------------------------------ stage: tuning (once, first window of the tuning arm)
    def stage_tune(self):
        f = self.dir / "tuning" / "optuna.json"
        if f.exists():
            self.hp = json.loads(f.read_text())["best_params"]
            self.log(f"[tune] reuse {self.hp}")
            return self.hp
        tcfg = self.cfg["lstm"]["tuning"]
        src = tcfg.get("reuse_from")
        if src:                                      # e.g. appendix run: same hyperparameters as the main run
            g = self.dir.parent / src / "tuning" / "optuna.json"
            if not g.exists():
                raise SystemExit(f"{g} not found: finish the main run '{src}' first")
            res = json.loads(g.read_text())
            res["reused_from"] = src
            _json(f, res)
            self.hp = res["best_params"]
            self.log(f"[tune] reuse hyperparameters of run '{src}': {self.hp}")
            return self.hp
        arm = tcfg.get("arm", self.arms[0])
        if arm not in self.arms:
            raise SystemExit(f"tuning arm '{arm}' is not in run_arms {self.arms}")
        assets = list(self.cfg["arms"][arm]["weights"])
        f.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        res = N.tune(self.panels[arm], self.windows[arm][0], assets, self.cfg, garch=self._garch_feat(arm, 0),
                     storage=f"sqlite:///{self.dir / 'tuning' / 'optuna.db'}", log=self.log)
        res["seconds"] = time.time() - t0
        res["arm"], res["device"] = arm, str(N.DEVICE)
        _json(f, res)
        self.hp = res["best_params"]
        self.log(f"[tune] best {self.hp} val_mse={res['best_value']:.6g} ({res['seconds']/60:.1f} min)")
        return self.hp

    # ------------------------------------------------------------------ stage: rolling forecasts
    def stage_forecast(self):
        cfg = self.cfg
        L, ann = cfg["features"]["lookback"], cfg["target"]["annualization"]
        for arm in self.arms:
            p = self.panels[arm]
            assets = list(cfg["arms"][arm]["weights"])
            hv = B.hv(p, cfg["baselines"]["hv_window"], ann)
            ew = B.ewma(p, cfg["baselines"]["ewma_lambda"], ann)
            for w in self.windows[arm]:
                f = self.dir / "forecasts" / f"{arm}_w{w.k:02d}.parquet"
                if f.exists():
                    continue
                t0 = time.time()
                rows = np.concatenate([w.val, w.test])
                out = pd.DataFrame({"split": ["val"] * len(w.val) + ["test"] * len(w.test), "window": w.k,
                                    "y": p["y"].iloc[rows].to_numpy(), "y_end": p["y_end"].iloc[rows].to_numpy()},
                                   index=p.index[rows])
                out["HV"], out["EWMA"] = hv.iloc[rows].to_numpy(), ew.iloc[rows].to_numpy()
                ginfo = {"engine": self.garch_engine}
                if self.garch_engine == "python":
                    g, ginfo = B.garch_window(p, w, cfg)
                    out["GARCH"] = g.iloc[rows].to_numpy()      # engine "r": merged from garch_r/ in _collect
                for iv, name in ((False, "HAR"), (True, "HAR_IV")):
                    if name in self.base_models:
                        s, _ = B.har_window(p, w, cfg, iv)
                        out[name] = s.iloc[rows].to_numpy()
                info = {"garch": ginfo, "lstm": {}}
                gfeat = self._garch_feat(arm, w.k)
                for m, spec in cfg["features"]["variants"].items():
                    X, Y, scal = N.window_arrays(p, w, assets, spec, L, gfeat)
                    preds = []
                    for seed in cfg["lstm"]["seeds"]:
                        (pv, pt), fi = N.fit_predict(X["train"], Y["train"], X["val"], Y["val"], [X["val"], X["test"]],
                                                     self.hp, seed, cfg)
                        preds.append(np.concatenate([pv, pt]))
                        out[f"{m}_s{seed}"] = preds[-1]
                        info["lstm"][f"{m}_s{seed}"] = fi
                    out[m] = np.mean(preds, axis=0)
                    info["lstm"][f"{m}_scaler"] = scal
                f.parent.mkdir(exist_ok=True)
                out.to_parquet(f)
                _json(self.dir / "forecasts" / f"{arm}_w{w.k:02d}_info.json", info)
                self.log(f"[forecast] {arm} window {w.k}: {(time.time()-t0)/60:.1f} min")

    def _collect(self, arm: str) -> pd.DataFrame:
        fs = sorted((self.dir / "forecasts").glob(f"{arm}_w*.parquet"))
        fc = pd.concat([pd.read_parquet(f) for f in fs])
        if self.garch_engine == "r":
            g = self._garch_r(arm)
            key = pd.MultiIndex.from_arrays([fc["window"].to_numpy(), fc["split"].to_numpy(), fc.index])
            fc["GARCH"] = g.reindex(key).to_numpy()
            if fc["GARCH"].isna().any():
                raise SystemExit(f"{arm}: {int(fc['GARCH'].isna().sum())} forecasts have no R GARCH value")
        return fc

    # ------------------------------------------------------------------ stage: evaluation (layers 1 and 2)
    def stage_evaluate(self):
        cfg, ev = self.cfg, self.cfg["evaluation"]
        res_dir = self.dir / "results"
        res_dir.mkdir(exist_ok=True)
        summary = {}
        pvals_vix = {}
        for arm in self.arms:
            p, fc = self.panels[arm], self._collect(arm)
            te = fc[fc["split"] == "test"]
            te = te[~te.index.duplicated()]
            y = te["y"].to_numpy()
            F = te[self.models]
            mt = E.metrics_table(y, F)
            mt.to_csv(res_dir / f"T1_{arm}_accuracy.csv", index=False)
            Ls = {m: E.losses(y, F[m]) for m in self.models}
            dm_rows = []
            pairs = self.vix_pairs + self.dl_pairs + [(d, b) for d in self.dl_models for b in self.base_models]
            for a, b in pairs:
                for loss in ("qlike", "se_var", "log_se"):
                    r = E.diebold_mariano(Ls[a][loss], Ls[b][loss], cfg["target"]["horizon"], ev["dm"]["hac_lag"])
                    ci = E.block_bootstrap_ci(Ls[a][loss] - Ls[b][loss], **ev["bootstrap"]) if (a, b) in self.vix_pairs else {}
                    dm_rows.append({"arm": arm, "model": a, "vs": b, "loss": loss, **r, **ci})
                    if (a, b) in self.vix_pairs and loss == ev["primary_loss"]:
                        pvals_vix[f"{arm}:{a}-{b}"] = r["p_value"]
            pd.DataFrame(dm_rows).to_csv(res_dir / f"T2_{arm}_diebold_mariano.csv", index=False)
            mcs = E.model_confidence_set(pd.DataFrame({m: Ls[m]["qlike"] for m in self.models}), **ev["mcs"])
            mcs.to_csv(res_dir / f"T3_{arm}_mcs_qlike.csv", index=False)
            # per test window (changing market conditions)
            pw = []
            for k, g in te.groupby("window"):
                row = {"window": int(k), "start": str(g.index.min().date()), "end": str(g.index.max().date()),
                       "mean_y_pp": float(g["y"].mean() * 100)}
                for m in self.models:
                    row[m] = float(E.losses(g["y"], g[m])["qlike"].mean())
                pw.append(row)
            pd.DataFrame(pw).to_csv(res_dir / f"T4_{arm}_qlike_by_window.csv", index=False)
            # VaR (1-day, next-day reference return)
            r_next = p["r_ref"].shift(-1).reindex(te.index).to_numpy()
            vt = E.var_table(F, r_next, ev["var_levels"], cfg["target"]["annualization"])
            vt.to_csv(res_dir / f"T5_{arm}_var.csv", index=False)
            # early warning
            al = []
            for q in [ev["alerts"]["tau_quantile"]] + ev["alerts"]["tau_sensitivity"]:
                for mu in [ev["alerts"]["mu"]] + ev["alerts"]["mu_sensitivity"]:
                    if q != ev["alerts"]["tau_quantile"] and mu != ev["alerts"]["mu"]:
                        continue
                    for m in self.models:
                        H, A, S = [], [], []
                        for w in self.windows[arm]:
                            tau = float(np.quantile(p["y"].iloc[w.train], q))
                            g = fc[fc["window"] == w.k]
                            gv, gt = g[g["split"] == "val"], g[g["split"] == "test"]
                            cut = E.select_cutoff(gv[m].to_numpy(), gv["y"].to_numpy() > tau, mu)["cutoff"]
                            H.append(gt["y"].to_numpy() > tau)
                            A.append(gt[m].to_numpy() > cut)
                            S.append(gt[m].to_numpy())
                        al.append({"model": m, "tau_quantile": q, "mu": mu,
                                   **E.alert_metrics(np.concatenate(H), np.concatenate(A), np.concatenate(S), mu)})
            alerts = pd.DataFrame(al)
            alerts.to_csv(res_dir / f"T6_{arm}_alerts.csv", index=False)
            summary[arm] = {"n_test": int(len(te)), "test_start": str(te.index.min().date()),
                            "test_end": str(te.index.max().date()),
                            "best_qlike": mt.sort_values("QLIKE").iloc[0]["model"],
                            "mcs_members": mcs[mcs["in_mcs"]]["model"].tolist()}
        hp = E.holm(pvals_vix)
        pd.DataFrame([{"pair": k, "p_dm": pvals_vix[k], "p_holm": hp[k]} for k in pvals_vix]).to_csv(
            res_dir / "T7_vix_ablation_holm.csv", index=False)
        summary["vix_ablation_holm"] = hp
        _json(res_dir / "summary_eval.json", summary)
        self.log(f"[eval] {json.dumps(summary, default=str)[:600]}")
        return summary

    # ------------------------------------------------------------------ stage: backtest (layer 3)
    def stage_backtest(self):
        cfg, pc = self.cfg, self.cfg["portfolio"]
        ann = cfg["target"]["annualization"]
        res_dir = self.dir / "results"
        out_rows, sens_rows = [], []
        for arm in self.arms:
            p, fc = self.panels[arm], self._collect(arm)
            assets = list(cfg["arms"][arm]["weights"])
            wts = [cfg["arms"][arm]["weights"][a] for a in assets]
            te = fc[fc["split"] == "test"]
            te = te[~te.index.duplicated()]
            days = p.index[(p.index >= te.index.min()) & (p.index <= te.index.max())]
            sig = pd.Series(np.nan, index=days)
            for w in self.windows[arm]:
                s = float(p["r_ref"].iloc[w.train[0]:w.train[-1] + 1].std(ddof=1) * np.sqrt(ann))
                g = fc[fc["window"] == w.k]
                sig.loc[sig.index.isin(g[g["split"] == "test"].index)] = s
            sig = sig.ffill()
            r_ref, rf = p["r_ref"].reindex(days).to_numpy(), p["rf"].reindex(days).fillna(0).to_numpy()
            ar = p[[f"r_{a}" for a in assets]].reindex(days).to_numpy()
            def run(yh, band=pc["band"], cost=pc["cost_bps"], every=1):
                return E.backtest(days, r_ref, rf, yh, sig.to_numpy(), band, cost, pc["max_weight"], ar, wts,
                                  monitor_every=every)
            bh = run(sig.to_numpy())                                   # w = 1 every day
            navs = {"BuyHold": bh}
            for m in self.models:
                yh = te[m].reindex(days).to_numpy()
                navs[m] = run(yh)
                # static comparator: per window, the mean validation target weight held constant
                st = np.full(len(days), np.nan)
                for w in self.windows[arm]:
                    g = fc[fc["window"] == w.k]
                    gv, gt = g[g["split"] == "val"], g[g["split"] == "test"]
                    sv = float(p["r_ref"].iloc[w.train[0]:w.train[-1] + 1].std(ddof=1) * np.sqrt(ann))
                    wbar = float(np.mean(np.minimum(pc["max_weight"], sv / np.maximum(gv[m].to_numpy(), 1e-8))))
                    st[np.isin(days, gt.index)] = sv / max(wbar, 1e-8)
                navs[f"{m}_static"] = run(pd.Series(st, index=days).ffill().to_numpy())
                for c in pc["cost_sensitivity"]:
                    r_ = run(yh, cost=c)
                    sens_rows.append({"arm": arm, "model": m, "cost_bps": c, "band": pc["band"], "monitor_every": 1,
                                      **E.perf(r_["nav"], p["rf"], r_["w"], r_["cost"], c)})
                for b in pc["band_sensitivity"]:
                    r_ = run(yh, band=b)
                    sens_rows.append({"arm": arm, "model": m, "cost_bps": pc["cost_bps"], "band": b, "monitor_every": 1,
                                      **E.perf(r_["nav"], p["rf"], r_["w"], r_["cost"], pc["cost_bps"])})
                for k in pc.get("monitor_sensitivity", []):     # periodic monitoring [JKZ10], base band and cost
                    r_ = run(yh, every=k)
                    sens_rows.append({"arm": arm, "model": m, "cost_bps": pc["cost_bps"], "band": pc["band"],
                                      "monitor_every": k,
                                      **E.perf(r_["nav"], p["rf"], r_["w"], r_["cost"], pc["cost_bps"])})
            ex_bh = bh["nav"].pct_change().dropna() - p["rf"].reindex(bh.index[1:]).fillna(0).to_numpy()
            for k, r_ in navs.items():
                row = {"arm": arm, "strategy": k, **E.perf(r_["nav"], p["rf"], r_["w"], r_["cost"], pc["cost_bps"])}
                if k != "BuyHold":
                    ex = r_["nav"].pct_change().dropna() - p["rf"].reindex(r_.index[1:]).fillna(0).to_numpy()
                    row.update({f"vs_buyhold_{kk}": vv for kk, vv in E.sharpe_diff_test(ex.to_numpy(), ex_bh.to_numpy()).items()})
                out_rows.append(row)
            pd.concat({k: v for k, v in navs.items()}, axis=1).to_parquet(res_dir / f"{arm}_nav.parquet")
        pd.DataFrame(out_rows).to_csv(res_dir / "T8_backtest.csv", index=False)
        pd.DataFrame(sens_rows).to_csv(res_dir / "T9_backtest_sensitivity.csv", index=False)
        self.log("[backtest] done")

    # ------------------------------------------------------------------ stage: figures
    def stage_figures(self):
        from .figures import make_all
        make_all(self)

    def all(self):
        self.stage_data()
        self.stage_diagnostics()
        self.stage_tune()
        self.stage_forecast()
        self.stage_evaluate()
        self.stage_backtest()
        self.stage_figures()
