"""Label-free outage / staleness diagnostic on the fixed H2 machines (run on Colab). No labels, no models.
Writes results/h2_diagnostics/runs_<machine>.csv. For each test mask (rates 10/30/50% for every mechanism) it reports
missing-run lengths, how stale the last observation is for missing entries (what a finite fill context cannot reach),
and row-wise outages (MAR removes many channels at once when the driver sits in its high state)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from maskaudit.data.load import load_smd
from maskaudit.h2 import pipeline as P
from maskaudit.h2.fill_diag import run_length_stats
from maskaudit.run import GapFactory

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/raw")
ap.add_argument("--machines", nargs="+", default=P.EVAL_MACHINES); a = ap.parse_args()
out = Path("results/h2_diagnostics"); out.mkdir(parents=True, exist_ok=True)
for m in a.machines:
    tr, te, _ = load_smd(a.root, m); prep = P.prepare_machine(tr, te); gf = GapFactory(prep["Zfit"], calibrate="split")
    rows = []
    for series, Z, Mn in (("test", prep["Zte"], prep["Mn_te"]), ("fit", prep["Zfit"], prep["Mn_fit"])):
        for mech in ("mcar", "block", "mar", "mnar"):
            for rate in (0.1, 0.3, 0.5):
                M = gf.make(mech, Z, rate, np.random.default_rng(P.scenario_seed(mech, rate, 0))) * Mn
                rows.append(dict(machine=m, series=series, mech=mech, rate=rate, driver=gf.driver, **run_length_stats(M)))
    df = pd.DataFrame(rows); df.to_csv(out / f"runs_{m}.csv", index=False)
    print(df[df.series == "test"][["machine", "mech", "rate", "run_p99", "run_max", "missing_entries_stale_gt_100",
                                   "missing_entries_stale_gt_500", "row_outage_max"]].to_string(index=False))
