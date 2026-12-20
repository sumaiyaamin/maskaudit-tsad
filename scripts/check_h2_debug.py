"""Pass/fail check of a machine-1-1 debug run (pipeline and runtime only; computes NO research metric).
  python scripts/check_h2_debug.py --expect-runs 8 --epochs 2
Exit code 0 = every criterion holds. Prints a runtime table and a projection for planning."""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from maskaudit.h2 import pipeline as P

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results/h2_debug"); ap.add_argument("--expect-runs", type=int, required=True)
ap.add_argument("--epochs", type=int, default=2); a = ap.parse_args()
FORBIDDEN = {"pr_auc", "roc_auc", "fa_per_1k", "event_recall", "delay"}
fails = []
def check(ok, msg):
    if not ok: fails.append(msg)

root = Path(a.dir); csvs = sorted(root.glob("*/*.csv")); check(len(csvs) == a.expect_runs, f"expected {a.expect_runs} runs, found {len(csvs)}")
check(not Path("results/h2").exists() or not any(Path("results/h2").glob("*/*.csv")), "results/h2 contains evaluation CSVs (debug must not write there)")
recs = []
for f in csvs:
    df = pd.read_csv(f, keep_default_na=False, na_values=[""]); j = json.loads(f.with_suffix(".json").read_text()); n = f.name
    check(not (FORBIDDEN & set(df.columns)), f"{n}: metric columns present {FORBIDDEN & set(df.columns)}")
    check(df.prevalence.isna().all(), f"{n}: prevalence (label-derived) is filled")
    check(set(df.machine) == {P.DEBUG_MACHINE}, f"{n}: machines {set(df.machine)}")
    check(len(df) == len(P.TEST_GRID) * 16, f"{n}: {len(df)} rows, expected {len(P.TEST_GRID) * 16} (no event scenarios in debug)")
    check(set(df.test_mech) == {m for m, _ in P.TEST_GRID}, f"{n}: scenarios {set(df.test_mech)}")
    check(set(df.window_rule) == set(P.RULES) and set(df.support) == set(P.SUPPORTS) and set(df.thr_mode) == {"clean", "matched"}
          and set(df.calibrated.astype(str)) == {"True", "False"}, f"{n}: variant grid incomplete")
    check(df.n_scored.nunique() == 1 and (df.finite.astype(str) == "True").all(), f"{n}: non-finite scores or varying n_scored")
    check(np.isfinite(df.threshold).all() and (df.score_min <= df.score_max).all(), f"{n}: bad thresholds/scores")
    check(len(j["loss"]) == a.epochs and np.isfinite(j["loss"]).all() and j["all_finite"], f"{n}: loss/finite check")
    check(j["config"]["epochs"] == a.epochs, f"{n}: epochs {j['config']['epochs']}")
    model, scheme, flag, seed = df.model.iloc[0], df.train_scheme.iloc[0], df.flag.iloc[0], int(df.seed.iloc[0])
    recs.append(dict(model=model, scheme=scheme, flag=flag, seed=seed, init=j["init_hash"], masks=tuple(j["mask_hashes"]), n_scored=int(df.n_scored.iloc[0]),
                     epoch_s=j["train_seconds"] / a.epochs, score_s=j["score_seconds"], params=j["n_params"], peak_mb=j.get("peak_gpu_mb"), device=j["device"],
                     final_loss=j["loss"][-1]))
R = pd.DataFrame(recs)
for (m, s, sd), g in R.groupby(["model", "scheme", "seed"]):
    if len(g) == 2:
        check(g.init.nunique() == 1 and g.masks.nunique() == 1, f"{m}/{s}/seed{sd}: actual vs allobs differ in initial weights or masks")
for (m, sd), g in R.groupby(["model", "seed"]):
    check(g.drop_duplicates("scheme").masks.nunique() == g.scheme.nunique(), f"{m}/seed{sd}: different schemes share masks")
check(R.n_scored.nunique() == 1, "n_scored differs between runs")
pd.set_option("display.width", 200); print(R.drop(columns=["init", "masks"]).round(2).to_string(index=False))
epochs_full = 30; ntrain = {"lstm_ae": 300, "scca_ad": 60}; tot = 0.0
for m, g in R.groupby("model"):
    per = (g.epoch_s.mean() * epochs_full + g.score_s.mean() * 7 / len(P.TEST_GRID)) / 60; tot += per * ntrain[m]
    print(f"projection {m}: {per:.1f} min per training (30 epochs, 7 scenarios) x {ntrain[m]} = {per * ntrain[m] / 60:.1f} h  [machine-1-1 size; not a research result]")
print(f"projected total ~ {tot / 60:.1f} h on this device")
print("DEBUG RUN OK" if not fails else "DEBUG RUN FAILED:\n  " + "\n  ".join(fails)); sys.exit(1 if fails else 0)
