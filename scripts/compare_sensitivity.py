"""Compare sensitivity runs with the primary run. Usage: python scripts/compare_sensitivity.py
Reads results/summary (primary) and results/summary_sensitivity/<tag>, and raw per-machine CSVs for paired differences.
Writes results/summary_sensitivity/compare_<tag>_vs_primary_{effects,paired_raw}.csv and COMPARISON.md. Never writes to the primary folders."""
from pathlib import Path
import numpy as np
import pandas as pd
from maskaudit.stats import holm, paired_summary

RD = dict(keep_default_na=False, na_values=[""])
base, sumdir = Path("results/baselines"), Path("results/summary_sensitivity")
PRIM = "smd_split_ffill"; TAGS = ["smd_train_ffill", "smd_split_ffill_keepconst"]; EXCL = ["machine-1-1"]
KEYS = {"A": ["model", "values", "support", "metric", "scen"], "B_H1_single_switch": ["scen", "quantity"],
        "C_H3_thresholds": ["model", "values", "support", "metric", "scen", "contrast"], "D": ["scen", "metric"]}
FILES = {"A": "A_delta_vs_gapfree.csv", "B_H1_single_switch": "B_H1_single_switch_effects.csv",
         "C_H3_thresholds": "C_H3_thresholds.csv", "D": "D_RQ0_mask_only_vs_chance.csv"}


def load_raw(tag):
    d = pd.concat([pd.read_csv(f, **RD) for f in sorted((base / tag).glob("*.csv"))], ignore_index=True)
    d = d[~d.machine.isin(EXCL)].copy()
    d["scen"] = np.where(d.rate > 0, d.mech + "@" + (d.rate * 100).round().astype(int).astype(str), d.mech)
    return d


def machine_means(d):
    return d.groupby(["machine", "scen"] + ["model", "values", "support", "thr_mode"], as_index=False)[
        ["pr_auc", "roc_auc", "fa_per_1k", "event_recall"]].mean()


prim_raw = machine_means(load_raw(PRIM)); md = ["# Sensitivity comparison (generated)\n",
    "Primary = `smd_split_ffill` (split calibration, constant channels dropped). Unit = machine (27, machine-1-1 excluded).\n"]
for tag in TAGS:
    sens_raw = machine_means(load_raw(tag)); md.append(f"\n## `{tag}` vs primary\n")
    # 1. effect-level agreement (same statistics, recomputed on the sensitivity data)
    rows = []
    for t, fn in FILES.items():
        P = pd.read_csv(f"results/summary/{fn}", **RD); S = pd.read_csv(sumdir / tag / fn, **RD)
        if t == "A":
            P, S = P[~P.oracle], S[~S.oracle]
        if t == "C_H3_thresholds":
            P, S = P[P.model.isin(["pca", "iforest"])], S[S.model.isin(["pca", "iforest"])]
        if t == "B_H1_single_switch":
            keep = ["support_effect", "fill_effect", "H1: |support| - |fill|", "practical: observed-only minus score-all (filled)"]
            P, S = P[P.quantity.isin(keep)], S[S.quantity.isin(keep)]
        k = KEYS[t]; m = P.merge(S, on=k, suffixes=("_primary", "_sens"))
        m["table"] = t; m["diff"] = m.mean_sens - m.mean_primary if "mean_sens" in m else m["mean_sens"]
        rows.append(m)
    E = pd.concat(rows, ignore_index=True)
    E["sign_agree"] = np.sign(E["mean_primary"]) == np.sign(E["mean_sens"])
    E["sig_primary"], E["sig_sens"] = E.sig_holm_05_primary, E.sig_holm_05_sens
    E["sig_agree"] = E.sig_primary == E.sig_sens
    E["ci_overlap"] = (E.ci_lo_primary <= E.ci_hi_sens) & (E.ci_lo_sens <= E.ci_hi_primary)
    keepc = [c for c in E.columns if c in sum(KEYS.values(), []) or c in ("table", "mean_primary", "ci_lo_primary", "ci_hi_primary", "mean_sens",
             "ci_lo_sens", "ci_hi_sens", "diff", "sign_agree", "sig_primary", "sig_sens", "sig_agree", "ci_overlap")]
    E[keepc].to_csv(sumdir / f"compare_{tag}_vs_primary_effects.csv", index=False)
    md.append("Effect-level agreement (all statistics in tables A, B, C, D recomputed on the sensitivity data):\n\n| table | rows | same sign | same Holm significance | CIs overlap |\n|---|---|---|---|---|\n")
    for t, g in E.groupby("table"):
        md.append(f"| {t} | {len(g)} | {g.sign_agree.mean():.0%} | {g.sig_agree.mean():.0%} | {g.ci_overlap.mean():.0%} |\n")
    big = E[(E.sig_primary) & (~E.sign_agree | ~E.sig_sens)]
    md.append(f"\nPrimary-significant rows that did NOT replicate (sign flip or lost significance): {len(big)} of {int(E.sig_primary.sum())}.\n")
    if len(big):
        md.append("\n" + big[["table", "scen"] + [c for c in ("model", "quantity", "metric", "contrast") if c in big]].assign(
            primary=big.mean_primary.round(3), sens=big.mean_sens.round(3)).head(25).to_markdown(index=False) + "\n") if hasattr(big, "to_markdown") else None
    # 2. raw paired differences per cell and scenario
    j = prim_raw.merge(sens_raw, on=["machine", "scen", "model", "values", "support", "thr_mode"], suffixes=("_p", "_s"))
    j = j[j.thr_mode == "clean"]
    rr = []
    for (scen, model, v, s), g in j.groupby(["scen", "model", "values", "support"]):
        for metric in ("pr_auc", "roc_auc"):
            rr.append({"scen": scen, "model": model, "values": v, "support": s, "metric": metric,
                       **paired_summary(g[f"{metric}_s"].values - g[f"{metric}_p"].values)})
    R = pd.DataFrame(rr); R["p_holm"] = holm(R.p.values); R["sig_holm_05"] = R.p_holm < 0.05
    R.to_csv(sumdir / f"compare_{tag}_vs_primary_paired_raw.csv", index=False)
    dep = R[(R.metric == "pr_auc") & (R["values"] != "true")]
    md.append(f"\nPaired per-machine change in PR-AUC (sensitivity minus primary), deployable cells: median {dep['mean'].median():+.4f}, "
              f"largest |mean change| {dep['mean'].abs().max():.3f} ({dep.loc[dep['mean'].abs().idxmax(), 'scen']}, "
              f"{dep.loc[dep['mean'].abs().idxmax(), 'model']}/{dep.loc[dep['mean'].abs().idxmax(), 'support']}); "
              f"{int(dep.sig_holm_05.sum())} of {len(dep)} cells significantly different after Holm.\n")
(sumdir / "COMPARISON.md").write_text("".join(md))
print("".join(md)[:6000])
