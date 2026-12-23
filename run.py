"""Command line entry point.

python run.py --inputs <dir with the 5 input files> --root <output dir> --run-name formal_v2
python run.py --synthetic --root /tmp/vx --run-name synth          # pipeline check on fake data
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from volvix.data import synthetic_inputs  # noqa: E402
from volvix.pipeline import Run, load_config  # noqa: E402

STAGES = ["data", "diagnostics", "garch_r", "tune", "forecast", "evaluate", "backtest", "figures"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs" / "formal_v2.yaml"))
    ap.add_argument("--override", action="append", default=[], help="YAML merged over the config; repeatable")
    ap.add_argument("--inputs")
    ap.add_argument("--root", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--stages", default="all", help="comma list from " + ",".join(STAGES))
    ap.add_argument("--exploratory", action="store_true", help="allow a DRAFT config; outputs are labelled EXPLORATORY")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    overrides = list(a.override)
    inputs = a.inputs
    if a.synthetic:
        inputs = str(Path(a.root) / "synthetic_inputs")
        synthetic_inputs(Path(inputs))
        overrides = [str(Path(__file__).parent / "configs" / "synthetic_test.yaml")] + overrides
    cfg = load_config(a.config, *overrides)
    t0 = time.time()
    log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
    run = Run(cfg, a.root, a.run_name, inputs, exploratory=a.exploratory or a.synthetic, log=log)
    stages = STAGES if a.stages == "all" else a.stages.split(",")
    run.stage_data()                                     # always run: rebuilds the panel and windows in memory
    for s in stages:
        if s != "data":
            getattr(run, f"stage_{s}")()
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {run.dir}")
