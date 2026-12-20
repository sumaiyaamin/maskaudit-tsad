"""Channel-level link between value drift and MNAR/MAR outages on the fixed H2 machines (diagnosis only: uses test VALUES, no labels,
nothing feeds training). Same prepare_machine() as the H2 pipeline (training-only channel drop and scaler).
Writes results/h2_diagnostics/channel_link_<machine>.csv (one row per channel, MNAR at rate 0.3) and prints a per-machine summary."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from maskaudit.data.load import load_smd
from maskaudit.h2 import pipeline as P
from maskaudit.h2.fill_diag import channel_link
from maskaudit.run import GapFactory

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/raw"); ap.add_argument("--machines", nargs="+", default=P.EVAL_MACHINES)
a = ap.parse_args(); out = Path("results/h2_diagnostics"); out.mkdir(parents=True, exist_ok=True); summ = []
for m in a.machines:
    tr, te, _ = load_smd(a.root, m); prep = P.prepare_machine(tr, te); gf = GapFactory(prep["Zfit"], calibrate="split")
    M = gf.make("mnar", prep["Zte"], 0.3, np.random.default_rng(P.scenario_seed("mnar", 0.3, 0))) * prep["Mn_te"]
    df = pd.DataFrame(channel_link(prep["Zfit"], prep["Zte"], M)); df.insert(0, "machine", m)
    df["original_channel"] = np.where(prep["keep"])[0]
    df.to_csv(out / f"channel_link_{m}.csv", index=False)
    o, p = df.out_stretch > 500, df.p_stretch_test > 500
    rho = spearmanr(df.out_stretch, df.p_stretch_test)[0] if df.out_stretch.nunique() > 1 and df.p_stretch_test.nunique() > 1 else np.nan
    top = df.sort_values("run_max_test", ascending=False).head(3)
    summ.append(dict(machine=m, n_channels=len(df), out_gt500=int(o.sum()), p_gt500=int(p.sum()), both=int((o & p).sum()),
                     out_only=int((o & ~p).sum()), p_only=int((~o & p).sum()), spearman_out_vs_p=round(float(rho), 2),
                     top3_runmax_channels=list(top.channel), top3_runmax=list(top.run_max_test),
                     top3_out_stretch=list(top.out_stretch), driver=gf.driver,
                     driver_out_stretch=int(df.out_stretch[gf.driver]), driver_p_stretch=int(df.p_stretch_test[gf.driver]),
                     median_fit_mad_z=round(float(df.fit_mad_z.median()), 3)))
s = pd.DataFrame(summ); s.to_csv(out / "channel_link_summary.csv", index=False); print(s.to_string(index=False))
