"""Run baselines on SMD machines and/or PSM. Writes results/baselines_<dataset>.csv.
Usage: python scripts/run_baselines.py --dataset smd --machines machine-1-1 [--all] [--seeds 3]"""
import argparse
from pathlib import Path
import pandas as pd
from maskaudit.data.load import load_psm, load_smd
from maskaudit.run import run_machine

SMD = [f"machine-1-{i}" for i in range(1, 9)] + [f"machine-2-{i}" for i in range(1, 10)] + [f"machine-3-{i}" for i in range(1, 12)]
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["smd", "psm"], default="smd")
ap.add_argument("--root", default="data/raw"); ap.add_argument("--machines", nargs="*", default=["machine-1-1"])
ap.add_argument("--all", action="store_true", help="all 28 SMD machines (tuning machine is excluded from final tables later)")
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--calibrate", choices=["train", "split"], default="train")
a = ap.parse_args()
rows = []
if a.dataset == "smd":
    for m in (SMD if a.all else a.machines):
        tr, te, y = load_smd(a.root, m); print("running", m, tr.shape, te.shape, flush=True)
        rows += run_machine(m, tr, te, y, seeds=tuple(range(a.seeds)), calibrate=a.calibrate)
else:
    tr, te, y = load_psm(a.root); rows += run_machine("psm", tr, te, y, seeds=tuple(range(a.seeds)), calibrate=a.calibrate)
out = Path("results") / f"baselines_{a.dataset}.csv"; out.parent.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False); print("wrote", out, len(rows), "rows")
