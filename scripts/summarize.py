"""Statistical summary of baseline results.
Usage: python scripts/summarize.py <results/baselines dir> [--out results/summary] [--exclude machine-1-1]
Unit of analysis = SMD machine (seed-averaged); tuning machine excluded. PSM is one entity: descriptive only.
Inference: percentile bootstrap 95% CI of the mean over machines; two-sided Wilcoxon signed-rank vs 0;
Holm correction within each table (a 'family' of tests = all rows of that table)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from maskaudit.stats import decompose_2x2, holm, paired_summary

ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--out", default="results/summary")
ap.add_argument("--exclude", nargs="*", default=["machine-1-1"])
ap.add_argument("--smd-tag", default="smd_split_ffill", help="SMD result folder (primary by default; use a sensitivity folder to summarise it)")
ap.add_argument("--no-psm", action="store_true", help="skip the PSM table (sensitivity folders have no PSM)")
a = ap.parse_args()
root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
RD = dict(keep_default_na=False, na_values=[""])
smd = pd.concat([pd.read_csv(f, **RD) for f in sorted((root / a.smd_tag).glob("*.csv"))], ignore_index=True)
smd_all = smd; smd = smd[~smd.machine.isin(a.exclude)]
M = smd.machine.nunique()
smd["scen"] = np.where(smd.rate > 0, smd.mech + "@" + (smd.rate * 100).round().astype(int).astype(str), smd.mech)
CELL = ["model", "values", "support"]; METRICS = ["pr_auc", "roc_auc", "fa_per_1k", "event_recall", "delay"]
# machine-level means over seeds
ml = smd.groupby(["machine", "scen", "mech", "family"] + CELL + ["thr_mode"], as_index=False)[METRICS + ["prevalence"]].mean()
sd_seed = smd.groupby(["machine", "scen"] + CELL + ["thr_mode"]).pr_auc.std().groupby(level=0).mean().mean()
SCENS = [s for s in ml.scen.unique() if s != "none"]
fam = ml.drop_duplicates("scen").set_index("scen").family.to_dict()


def wide(df, value, cols):
    return df.pivot_table(index="machine", columns=cols, values=value)


def finish(rows, name):
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t.p.values); t["sig_holm_05"] = t.p_holm < 0.05
    t.to_csv(out / f"{name}.csv", index=False)
    return t


# A. change against the gap-free reference (threshold-free metrics)
rows = []
for (model, v, s), g in ml[ml.thr_mode == "clean"].groupby(CELL):
    for metric in ("pr_auc", "roc_auc"):
        w = g.pivot_table(index="machine", columns="scen", values=metric)
        for sc in SCENS:
            rows.append({"model": model, "values": v, "support": s, "metric": metric, "scen": sc, "family": fam[sc],
                         "oracle": v == "true", **paired_summary(w[sc] - w["none"])})
A = finish(rows, "A_delta_vs_gapfree")

# B. H1: single-switch effects for PCA (support = score observed only; fill = filled values), PR-AUC
pca = ml[(ml.model == "pca") & (ml.thr_mode == "clean")]
P = {(v, s): pca[(pca["values"] == v) & (pca.support == s)].pivot_table(index="machine", columns="scen", values="pr_auc")
     for v in ("filled", "true") for s in ("observed", "all")}
rows, fr = [], []
for sc in SCENS:
    base = P[("true", "all")][sc]
    sup = P[("true", "observed")][sc] - base; fil = P[("filled", "all")][sc] - base
    joint = P[("filled", "observed")][sc] - base
    for name, d in [("support_effect", sup), ("fill_effect", fil), ("joint_effect", joint),
                    ("interaction", joint - sup - fil), ("practical: observed-only minus score-all (filled)", P[("filled", "observed")][sc] - P[("filled", "all")][sc]),
                    ("H1: |support| - |fill|", sup.abs() - fil.abs())]:
        rows.append({"scen": sc, "family": fam[sc], "quantity": name, **paired_summary(d)})
    y = np.stack([[P[(v, s)][sc].values for s in ("observed", "all")] for v in ("filled", "true")])  # (values, support, machine)
    f = decompose_2x2(y); fr.append({"scen": sc, "family": fam[sc], "var_values(fill)": f["A"], "var_support": f["B"],
                                     "var_interaction": f["AxB"], "var_machine_specific": f["residual"]})
B = finish(rows, "B_H1_single_switch_effects"); BV = pd.DataFrame(fr); BV.to_csv(out / "B_H1_variance_fractions.csv", index=False)

# C. H3: frozen ("clean") vs recalibrated ("matched") thresholds, change against the gap-free row
rows = []
for (model, v, s), g in ml[ml["values"] == "filled"].groupby(CELL):
    if model == "mask_only":
        continue
    for metric in ("fa_per_1k", "event_recall"):
        wc = g[g.thr_mode == "clean"].pivot_table(index="machine", columns="scen", values=metric)
        wm = g[g.thr_mode == "matched"].pivot_table(index="machine", columns="scen", values=metric)
        for sc in SCENS:
            rows.append({"model": model, "values": v, "support": s, "metric": metric, "scen": sc, "family": fam[sc],
                         "contrast": "frozen: scenario - gap-free", **paired_summary(wc[sc] - wc["none"])})
            rows.append({"model": model, "values": v, "support": s, "metric": metric, "scen": sc, "family": fam[sc],
                         "contrast": "recalibrated - frozen (same scenario)", **paired_summary(wm[sc] - wc[sc])})
C = finish(rows, "C_H3_thresholds")

# D. RQ0: mask-only detector (sees no values) against chance
mo = ml[(ml.model == "mask_only") & (ml.thr_mode == "clean")]
rows = []
for sc in SCENS:
    g = mo[mo.scen == sc].set_index("machine")
    rows.append({"scen": sc, "family": fam[sc], "metric": "roc_auc - 0.5", **paired_summary(g.roc_auc - 0.5)})
    rows.append({"scen": sc, "family": fam[sc], "metric": "pr_auc - prevalence", **paired_summary(g.pr_auc - g.prevalence)})
D = finish(rows, "D_RQ0_mask_only_vs_chance")

# E. PSM (one entity, one seed): descriptive only
psm = {} if a.no_psm else {k: pd.read_csv(root / f"psm_split_{k}" / "psm.csv", **RD) for k in ("ffill", "drop_rows")}
for k, d in psm.items():
    d["scen"] = np.where(d.rate > 0, d.mech + "@" + (d.rate * 100).round().astype(int).astype(str), d.mech)
cols = CELL + ["scen", "thr_mode"]
if psm:
  E = (psm["ffill"].set_index(cols)[["pr_auc", "roc_auc", "fa_per_1k", "event_recall"]]
       .join(psm["drop_rows"].set_index(cols)[["pr_auc", "roc_auc", "fa_per_1k", "event_recall"]], lsuffix="_ffill", rsuffix="_droprows")
       .reset_index())
  for m in ("pr_auc", "roc_auc", "fa_per_1k", "event_recall"):
    E[f"{m}_policy_diff"] = E[f"{m}_droprows"] - E[f"{m}_ffill"]
  E.to_csv(out / "E_PSM_descriptive_both_native_policies.csv", index=False)
# realised synthetic missing rate per scenario (matters for the train-calibration sensitivity)
(smd.groupby(["scen", "family"]).synthetic_missing.mean().reset_index().rename(columns={"synthetic_missing": "mean_realised_missing"})
    .to_csv(out / "F_realised_missing_by_scenario.csv", index=False))

# ---- markdown report
f3 = lambda x: f"{x:+.3f}"


def md(df, cols):
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(str(r[c]) for c in cols) + " |\n"
    return s


def fmt(t):
    t = t.copy()
    t["mean [95% CI]"] = [f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in zip(t["mean"], t.ci_lo, t.ci_hi)]
    t["p_holm"] = [f"{p:.3g}" for p in t.p_holm]; t["sig"] = np.where(t.sig_holm_05, "yes", "")
    return t


rep = [f"# Baseline summary (generated) - folder `{a.smd_tag}`\n\nSMD: {M} machines (excluded: {', '.join(a.exclude)}), seed-averaged, 3 seeds. "
       f"Mean within-machine seed SD of PR-AUC: {sd_seed:.4f}. Channels dropped per machine (training-only rule): "
       f"min {int(smd_all.groupby('machine').n_channels_dropped.first().min())}, max {int(smd_all.groupby('machine').n_channels_dropped.first().max())}.\n"
       "CIs: bootstrap over machines. p: Wilcoxon signed-rank; p_holm: Holm within each table.\n",
       "## RQ0 - mask-only detector vs chance (D)\n", md(fmt(D), ["scen", "family", "metric", "mean [95% CI]", "p_holm", "sig"]),
       "\n## H1 - single-switch effects on PR-AUC, PCA (B)\n(support_effect = score observed entries only with true values; fill_effect = filled values, score all)\n",
       md(fmt(B[B.quantity.isin(["support_effect", "fill_effect", "H1: |support| - |fill|"])]), ["scen", "family", "quantity", "mean [95% CI]", "p_holm", "sig"]),
       "\nVariance fractions (within-machine SS of PR-AUC over the 2x2 values x support cells):\n",
       md(BV.round(3), list(BV.columns)),
       "\n## Change against the gap-free reference, deployable cells, PR-AUC (A)\n",
       md(fmt(A[(~A.oracle) & (A.metric == "pr_auc")]), ["model", "values", "support", "scen", "mean [95% CI]", "p_holm", "sig"]),
       "\n## H3 - thresholds (C), PCA filled/all and IForest\n",
       md(fmt(C[(C.model.isin(["pca", "iforest"])) & ((C.support == "all"))]), ["model", "metric", "scen", "contrast", "mean [95% CI]", "p_holm", "sig"])]
(out / "SUMMARY.md").write_text("\n".join(rep))
print(f"wrote {out}/ (A-F csv + SUMMARY.md); machines used: {M}")
