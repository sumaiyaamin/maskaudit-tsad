"""Label-free: why are MNAR/MAR outages so long? Separates 'intended consequence of the mechanism' from 'construction artefact'.
Run on Colab. Writes results/h2_diagnostics/mnar_<machine>.csv, separately for series = fit and series = test.
For MAR the 'driver' column is the driver channel (its step/level structure produces simultaneous outages of all other channels)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from maskaudit.data.load import load_smd
from maskaudit.h2 import pipeline as P
from maskaudit.h2.fill_diag import channel_missing_fractions, mnar_mechanism_stats
from maskaudit.run import GapFactory

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/raw")
ap.add_argument("--machines", nargs="+", default=P.EVAL_MACHINES); a = ap.parse_args()
out = Path("results/h2_diagnostics"); out.mkdir(parents=True, exist_ok=True)
for m in a.machines:
    tr, te, _ = load_smd(a.root, m); prep = P.prepare_machine(tr, te); gf = GapFactory(prep["Zfit"], calibrate="split")
    rows = []
    for series, Z, Mn in (("fit", prep["Zfit"], prep["Mn_fit"]), ("test", prep["Zte"], prep["Mn_te"])):
        for mech in ("mar", "mnar"):
            for rate in (0.1, 0.3, 0.5):
                M = gf.make(mech, Z, rate, np.random.default_rng(P.scenario_seed(mech, rate, 0))) * Mn
                st = mnar_mechanism_stats(Z, rate)
                if mech == "mar":   # MAR probability depends on the driver only; report the driver's own structure
                    st = mnar_mechanism_stats(Z[:, [gf.driver]], rate)
                rows.append(dict(machine=m, series=series, mech=mech, rate=rate, driver=gf.driver,
                                 n_channels_after_drop=Z.shape[1], realised_missing=float(1 - M.mean()),
                                 **st, **channel_missing_fractions(M)))
    df = pd.DataFrame(rows); df.to_csv(out / f"mnar_{m}.csv", index=False)
    print(df[["machine", "series", "mech", "rate", "frac_entries_near_deterministic", "longest_p_gt_hi_stretch",
              "n_channels_missing_ge_0.95", "n_channels_fully_missing", "n_channels_levellike_unique_lt_20"]].to_string(index=False))
