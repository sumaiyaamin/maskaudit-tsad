"""Label-free fill-policy diagnostic on real data (run on Colab). Writes results/h2_diagnostics/fill_<machine>.csv.
Uses train/test VALUES and masks only; no labels. Example: python scripts/diagnose_fill.py --machines machine-1-4 machine-2-1"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from maskaudit.data.load import load_smd
from maskaudit.h2 import pipeline as P
from maskaudit.h2.fill_diag import fill_difference
from maskaudit.run import GapFactory

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/raw")
ap.add_argument("--machines", nargs="+", default=["machine-1-4"]); a = ap.parse_args()
out = Path("results/h2_diagnostics"); out.mkdir(parents=True, exist_ok=True)
for m in a.machines:
    tr, te, _ = load_smd(a.root, m); prep = P.prepare_machine(tr, te); gf = GapFactory(prep["Zfit"], calibrate="split")
    rows = []
    for mech, rate in P.TEST_GRID[1:]:
        M = gf.make(mech, prep["Zte"], rate, np.random.default_rng(P.scenario_seed(mech, rate, 0))) * prep["Mn_te"]
        rows.append(dict(machine=m, mech=mech, rate=rate, **fill_difference(prep["Zte"], M)))
    pd.DataFrame(rows).to_csv(out / f"fill_{m}.csv", index=False); print(pd.DataFrame(rows).T)
