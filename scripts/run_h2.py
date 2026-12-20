"""H2 runner. One CSV per (machine, model, train scheme, flag, seed); existing files are skipped (no --force).
Evaluation (frozen protocol):
  python scripts/run_h2.py --eval --models lstm_ae scca_ad --seeds 3
Debug / runtime profiling on machine-1-1 ONLY (no labels are read, no metrics are computed or written):
  python scripts/run_h2.py --debug --models lstm_ae scca_ad --schemes mixture --flags actual allobs --seeds 1 --epochs 2
"""
import argparse, json, time
from pathlib import Path

import pandas as pd

from maskaudit.data.load import load_smd
from maskaudit.h2 import pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/raw")
ap.add_argument("--eval", action="store_true", help="the 10 fixed evaluation machines (machine-1-1 refused)")
ap.add_argument("--debug", action="store_true", help="machine-1-1 only: profiling, finite checks, NO labels/metrics")
ap.add_argument("--machines", nargs="*", default=None, help="subset of the evaluation machines (with --eval)")
ap.add_argument("--models", nargs="+", default=["lstm_ae", "scca_ad"], choices=["lstm_ae", "scca_ad"])
ap.add_argument("--schemes", nargs="+", default=None)
ap.add_argument("--flags", nargs="+", default=["actual", "allobs"], choices=["actual", "allobs"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=None, help="debug only; evaluation uses the frozen config")
a = ap.parse_args()

assert P.draw_eval_machines() == P.EVAL_MACHINES, "fixed machine draw changed"
if a.eval == a.debug:
    ap.error("choose exactly one of --eval / --debug")
if a.debug and a.epochs is None:
    a.epochs = 2
if a.eval and a.epochs is not None:
    ap.error("--epochs is not allowed with --eval (frozen training config)")
machines = [P.DEBUG_MACHINE] if a.debug else (a.machines or P.EVAL_MACHINES)
if a.eval and (P.DEBUG_MACHINE in machines or any(m not in P.EVAL_MACHINES for m in machines)):
    ap.error("evaluation machines must come from the fixed 10-machine draw (machine-1-1 is debug-only)")
SCHEMES = {"lstm_ae": ["clean", "mcar30", "block30", "mnar30", "mixture"], "scca_ad": ["mixture"]}

import torch  # noqa: E402
from maskaudit.h2.train import TRAIN_CFG, make_err_fn, train_model  # noqa: E402  (torch imported only here)

out_root = Path("results") / ("h2_debug" if a.debug else "h2")
for m in machines:
    tr, te, y = load_smd(a.root, m)
    prep = P.prepare_machine(tr, te)
    labels = None if a.debug else y                 # debug mode never passes labels downstream
    for model_name in a.models:
        for scheme in (a.schemes or SCHEMES[model_name]):
            for flag in a.flags:
                for seed in range(a.seeds):
                    d = out_root / model_name; d.mkdir(parents=True, exist_ok=True)
                    f = d / f"{m}__{scheme}__{flag}__s{seed}.csv"
                    if f.exists():
                        print("skip (exists)", f); continue
                    cfg = {"epochs": a.epochs} if a.epochs else None
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    model, info = train_model(model_name, prep, m, seed, scheme=scheme, flag=flag, cfg=cfg)
                    t0 = time.time()
                    rows = P.evaluate_model(make_err_fn(model), prep, scheme, flag, model_name, m, seed, y=labels)
                    info.update(score_seconds=time.time() - t0, n_rows=len(rows), config={**TRAIN_CFG, **(cfg or {})},
                                n_params=sum(p.numel() for p in model.parameters()),
                                all_finite=all(r["finite"] for r in rows),
                                peak_gpu_mb=(torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None))
                    pd.DataFrame(rows).to_csv(f, index=False)
                    f.with_suffix(".json").write_text(json.dumps(info, indent=1))
                    print(f"{f.name}: {len(rows)} rows, train {info['train_seconds']:.0f}s, score {info['score_seconds']:.0f}s", flush=True)
