"""Value drift between fit and test (standardised units). DIAGNOSIS ONLY: uses test values (never labels) and feeds nothing into
training masks. Tests whether long MAR/MNAR outages on test come from values leaving the fit range."""
import argparse
from pathlib import Path

import pandas as pd

from maskaudit.data.load import load_smd
from maskaudit.h2 import pipeline as P
from maskaudit.h2.fill_diag import drift_stats

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/raw"); ap.add_argument("--machines", nargs="+", default=P.EVAL_MACHINES)
a = ap.parse_args(); rows = []
for m in a.machines:
    tr, te, _ = load_smd(a.root, m); prep = P.prepare_machine(tr, te)
    rows.append(dict(machine=m, **drift_stats(prep["Zfit"], prep["Zte"])))
df = pd.DataFrame(rows); Path("results/h2_diagnostics").mkdir(parents=True, exist_ok=True)
df.to_csv("results/h2_diagnostics/drift.csv", index=False); print(df.round(3).to_string(index=False))
