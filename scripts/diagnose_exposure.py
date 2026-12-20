"""Training exposure vs test exposure to long outages (label-free). TRAIN-style masks are generated on the FIT series only
(fit-only calibration, several independent draws, as training epochs would); TEST-style masks are generated on the test series
for COMPARISON ONLY. Nothing from the test series is used to build or modify any training mask.
Reports realised missing-run lengths and window exposure (not the p>0.99 stretch, which is a property of the mechanism)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from maskaudit.data.load import load_smd
from maskaudit.h2 import pipeline as P
from maskaudit.h2.fill_diag import run_length_stats, window_exposure
from maskaudit.run import GapFactory

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/raw"); ap.add_argument("--draws", type=int, default=5)
ap.add_argument("--machines", nargs="+", default=P.EVAL_MACHINES); a = ap.parse_args()
out = Path("results/h2_diagnostics"); out.mkdir(parents=True, exist_ok=True)
for m in a.machines:
    tr, te, _ = load_smd(a.root, m); prep = P.prepare_machine(tr, te); gf = GapFactory(prep["Zfit"], calibrate="split")
    rows = []
    for series, Z, Mn in (("fit(train-style)", prep["Zfit"], prep["Mn_fit"]), ("test(comparison only)", prep["Zte"], prep["Mn_te"])):
        for mech in ("mcar", "block", "mar", "mnar"):
            for rate in (0.3, 0.5):
                stats = []
                for k in range(a.draws if series.startswith("fit") else 1):
                    M = gf.make(mech, Z, rate, np.random.default_rng(1000 * k + P.scenario_seed(mech, rate, 0))) * Mn
                    stats.append({**run_length_stats(M, contexts=(100, 500)), **window_exposure(M)})
                avg = pd.DataFrame(stats).mean().to_dict()
                rows.append(dict(machine=m, series=series, mech=mech, rate=rate, draws=len(stats), **avg))
    df = pd.DataFrame(rows); df.to_csv(out / f"exposure_{m}.csv", index=False)
    print(df[["machine", "series", "mech", "rate", "run_p99", "run_max", "missing_entries_stale_gt_100",
              "frac_windows_any_channel_fully_missing", "frac_windows_half_channels_fully_missing",
              "frac_missing_entries_last_obs_before_window"]].round(3).to_string(index=False))
