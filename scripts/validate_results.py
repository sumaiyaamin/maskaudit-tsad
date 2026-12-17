"""Validate baseline result CSVs. Usage: python scripts/validate_results.py <results/baselines dir> [--seeds 3]
Exit code 1 if any hard check fails."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--seeds-smd", type=int, default=3)
ap.add_argument("--seeds-psm", type=int, default=1)
ap.add_argument("--smd-tags", nargs="*", default=None,
                help="validate only these SMD result folders (e.g. smd_train_ffill smd_split_ffill_keepconst); PSM is skipped")
a = ap.parse_args()
root = Path(a.root)
SMD = [f"machine-{i}-{j}" for i, n in [(1, 8), (2, 9), (3, 11)] for j in range(1, n + 1)]
MECHS = [("none", 0.0)] + [(m, r) for m in ("mcar", "block", "mar", "mnar") for r in (0.1, 0.3, 0.5)] + [("event_leak", 0.0), ("event_mild", 0.0)]
MODELS = ([("pca", v, s) for v in ("filled", "true") for s in ("observed", "all")] +
          [("iforest", v, "all") for v in ("filled", "true")] + [("mask_only", "none", "n/a")])
KEY = ["machine", "mech", "rate", "seed", "model", "values", "support", "thr_mode"]
fails, warns, drift = [], [], []


def check(ok, msg, hard=True):
    if not ok:
        (fails if hard else warns).append(msg)


TAGS = ([(t, SMD, a.seeds_smd) for t in a.smd_tags] if a.smd_tags else
        [("smd_split_ffill", SMD, a.seeds_smd), ("psm_split_ffill", ["psm"], a.seeds_psm), ("psm_split_drop_rows", ["psm"], a.seeds_psm)])
for tag, machines, nseeds in TAGS:
    d = root / tag
    files = sorted(d.glob("*.csv")) if d.exists() else []
    check({f.stem for f in files} == set(machines), f"{tag}: machine files {len(files)} != expected {len(machines)}")
    expected = len(MECHS) * nseeds * len(MODELS) * 2
    for f in files:
        df = pd.read_csv(f, keep_default_na=False, na_values=[""]); n = f"{tag}/{f.name}"  # "n/a" is a real label, not NaN
        check(len(df) == expected, f"{n}: {len(df)} rows, expected {expected}")
        check(not df.duplicated(KEY).any(), f"{n}: duplicate rows on key")
        check(set(df.seed.unique()) == set(range(nseeds)), f"{n}: seeds {sorted(df.seed.unique())}")
        got = set(zip(df.mech, df.rate.round(2))); check(got == set(MECHS), f"{n}: scenario set differs: {got ^ set(MECHS)}")
        must = [c for c in df.columns if c not in ("delay", "event_recall", "dropped_channels")]
        check(not df[must].isna().any().any(), f"{n}: NaN in {list(df[must].columns[df[must].isna().any()])}")
        check(not np.isinf(df.select_dtypes("number")).any().any(), f"{n}: inf values")
        for c in ("pr_auc", "roc_auc", "event_recall", "missing", "synthetic_missing", "prevalence", "native_nan_train"):
            check(df[c].dropna().between(0, 1).all(), f"{n}: {c} outside [0,1]")
        check(df.fa_per_1k.between(0, 1000).all(), f"{n}: fa_per_1k outside [0,1000]")
        check((df.delay.dropna() >= 0).all(), f"{n}: negative delay")
        check(df.prevalence.nunique() == 1, f"{n}: prevalence not constant")
        # delay/event_recall consistency: delay missing iff nothing detected
        check(((df.event_recall == 0) == df.delay.isna()).all() or df.event_recall.isna().all(), f"{n}: delay/event_recall inconsistent", hard=False)
        # realised synthetic missingness vs nominal (label-independent and value-dependent only)
        p = df[df.mech.isin(["mcar", "block", "mar", "mnar"])].drop_duplicates(["mech", "rate", "seed"])
        dev = (p.synthetic_missing - p.rate).abs()
        if (df.calibration == "train").all():   # train-frozen intercepts: realised rates drift by design (sensitivity), so informational
            drift.append(dev.max())
        else:
            check(dev.max() < 0.05, f"{n}: realised-vs-nominal missing deviates up to {dev.max():.3f} ({p.loc[dev.idxmax(), 'mech']})")
            check(dev.max() < 0.02, f"{n}: realised-vs-nominal > 0.02 (max {dev.max():.3f})", hard=False)
        check((df.n_channels_dropped == 0).all() if "keepconst" in tag else True, f"{n}: keep-constant run dropped channels")
        check((df.calibration == ("train" if "_train_" in tag else "split")).all(), f"{n}: calibration column does not match folder {tag}")
        # oracle invariants: clean-value cells must not depend on the gap scenario
        for model, vals, sup in [("pca", "true", "all"), ("iforest", "true", "all")]:
            o = df[(df.model == model) & (df["values"] == vals) & (df.support == sup)]
            check(o.groupby("seed").pr_auc.nunique().max() == 1, f"{n}: oracle {model}/{vals}/{sup} varies with scenario")
        # threshold-free metrics identical across threshold modes
        pv = df.pivot_table(index=[c for c in KEY if c != "thr_mode"], columns="thr_mode", values="pr_auc")
        check(np.allclose(pv["clean"], pv["matched"]), f"{n}: pr_auc differs between thr modes")
        # gap-free sanity: mask_only is constant => ROC 0.5 and PR = prevalence
        g = df[(df.mech == "none") & (df.model == "mask_only")]
        check(np.allclose(g.roc_auc, 0.5) and np.allclose(g.pr_auc, g.prevalence), f"{n}: mask_only gap-free not at chance")
        # gap-free scenario must be identical across seeds (nothing random)
        for model in ("pca", "iforest"):
            gg = df[(df.mech == "none") & (df.model == model)]
            check(gg.groupby(["values", "support", "thr_mode"]).pr_auc.nunique().max() == 1, f"{n}: gap-free {model} varies by seed")
        check((df.n_channels_dropped == df.n_channels_dropped.iloc[0]).all(), f"{n}: n_channels_dropped inconsistent")
    if tag == "smd_split_ffill" and files:
        meta = pd.concat([pd.read_csv(f, usecols=["machine", "n_channels", "n_channels_dropped"]).iloc[:1] for f in files])
        print(f"{tag}: channels dropped per machine: min {meta.n_channels_dropped.min()} max {meta.n_channels_dropped.max()} "
              f"mean {meta.n_channels_dropped.mean():.2f} (of {int(meta.n_channels.iloc[0])})")
    print(f"{tag}: {len(files)} files checked")

# PSM policy comparison sanity: the two policies share test data, only the fit set differs
pf, pd_ = root / "psm_split_ffill/psm.csv", root / "psm_split_drop_rows/psm.csv"
if pf.exists() and pd_.exists():
    a_, b_ = pd.read_csv(pf, keep_default_na=False, na_values=[""]), pd.read_csv(pd_, keep_default_na=False, na_values=[""])
    check(abs(a_.native_nan_train.iloc[0] - b_.native_nan_train.iloc[0]) < 1e-12, "PSM policies: native NaN rate differs")
    check(b_.n_fit_rows.iloc[0] < a_.n_fit_rows.iloc[0], "PSM drop_rows did not remove any fit rows")
    print(f"PSM fit rows: ffill {int(a_.n_fit_rows.iloc[0])}  drop_rows {int(b_.n_fit_rows.iloc[0])}")
if drift:
    print(f"train-calibration drift (info only): max |realised - nominal| per machine: median {np.median(drift):.3f}, max {np.max(drift):.3f}")
print(f"\nHARD FAILURES: {len(fails)}"); [print("  FAIL", m) for m in fails]
print(f"WARNINGS: {len(warns)}"); [print("  warn", m) for m in warns[:40]]
sys.exit(1 if fails else 0)
