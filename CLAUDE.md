# CLAUDE.md — working rules for this repository

Research code for "Incremental value of the VIX for forecasting portfolio volatility" (Thai term project).
Explanations, docs and report text are in Thai; code, identifiers and comments are in English.

## Layout
- `configs/protocol.yaml` — locked protocol of run `formal_v1`. Do not edit it. New experiments get a new file (e.g. `configs/formal_v2.yaml`) written and committed BEFORE any run.
- `src/volvix/` — one module per pipeline stage; `pipeline.py` wires the stages and enforces the freeze/test guards.
- `scripts/` — thin CLIs only; logic belongs in `src/volvix/`.
- `reports/thesis/content/*.txt` — the thesis text. Markup: `#CH n|title`, `## 1.1 …`, `### …`, `TBL: caption` + `| a | b |` rows, `FIG: file.png | caption`, `EQ: formula || (n)`, `NOTE:` (yellow editor note), `- ` bullets. Build with `node build_docx.js out.docx` (needs the `docx` npm package).
- Data, checkpoints and run outputs live outside Git (Google Drive `vix_term_project/`).

## Commands
- Tests: `python -m pytest -q`
- Synthetic end-to-end check: `python scripts/run_pipeline.py --root /tmp/vx --run-name synth --override configs/synthetic_e2e.yaml --snapshot synthetic --stages all`
- Formal run: see `docs/GUIDE_TH.md` (Colab) — reads files from Drive `input_files/`.

## Research rules (non-negotiable)
1. Target y_t = sample SD (ddof=1) of portfolio returns t+1..t+5 × √252. Only one Y.
2. Every deep model runs as Model A (no VIX) and Model B (A + VIX features); nothing else may differ.
3. Chronological splits with ≥5-day purge/embargo; scalers fit on the training fold only; never random K-fold.
4. Never tune, choose thresholds, or change rules using test data. The test set is opened once (`TEST_OPENED.json`). formal_v1 code = commit 892dcc7.
5. Never report numbers that were not produced by a run in this repo; cite the run name and commit.
6. `formal_v1` results are frozen: do not retrain, re-threshold or alter the backtest to change them.
7. Keep large files out of Git (`data/`, `runs/`, `*.pt`, `*.parquet`).
