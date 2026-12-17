"""Run baselines; one CSV per machine so a Colab disconnect loses at most one machine (existing files are skipped).
Examples:
  python scripts/run_baselines.py --dataset smd --machines machine-1-1
  python scripts/run_baselines.py --dataset smd --all --seeds 3 --start 0 --stop 7      # batch of 7 machines
  python scripts/run_baselines.py --dataset smd --all --seeds 3 --calibrate train       # sensitivity
  python scripts/run_baselines.py --dataset psm --native drop_rows                       # PSM sensitivity
"""
import argparse
import time
from pathlib import Path
import pandas as pd
from maskaudit.data.load import load_psm, load_smd
from maskaudit.run import run_machine

SMD = [f"machine-1-{i}" for i in range(1, 9)] + [f"machine-2-{i}" for i in range(1, 10)] + [f"machine-3-{i}" for i in range(1, 12)]
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["smd", "psm"], default="smd")
ap.add_argument("--root", default="data/raw")
ap.add_argument("--machines", nargs="*", default=["machine-1-1"])
ap.add_argument("--all", action="store_true", help="all 28 SMD machines (machine-1-1 is the tuning machine; excluded in summaries)")
ap.add_argument("--start", type=int, default=0); ap.add_argument("--stop", type=int, default=None)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--calibrate", choices=["train", "split"], default="split")
ap.add_argument("--native", choices=["ffill", "drop_rows"], default="ffill")
ap.add_argument("--keep-constant", action="store_true", help="do NOT drop constant-in-train channels (sensitivity only)")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

tag = f"{a.dataset}_{a.calibrate}_{a.native}" + ("_keepconst" if a.keep_constant else "")
out_dir = Path("results") / "baselines" / tag; out_dir.mkdir(parents=True, exist_ok=True)
names = (SMD if a.all else a.machines)[a.start:a.stop] if a.dataset == "smd" else ["psm"]
for m in names:
    out = out_dir / f"{m}.csv"
    if out.exists() and not a.force:
        print("skip (exists)", out); continue
    t0 = time.time()
    tr, te, y = load_smd(a.root, m) if a.dataset == "smd" else load_psm(a.root)
    rows = run_machine(m, tr, te, y, seeds=tuple(range(a.seeds)), calibrate=a.calibrate,
                       native_policy=a.native, drop_constant=not a.keep_constant)
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(f"{m}: dropped {int(df.n_channels_dropped.iloc[0])}/{int(df.n_channels.iloc[0])} channels, "
          f"{len(df)} rows, {(time.time() - t0) / 60:.2f} min -> {out}", flush=True)
