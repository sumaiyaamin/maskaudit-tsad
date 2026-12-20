"""Pre-registered primary H2 analysis (numpy/pandas; no torch). Implements PROTOCOL_H2.md section 6 exactly.
Canonical row: LSTM-AE / window-mean / support all / raw (uncalibrated) / thr_mode clean. PR-AUC does not depend on the threshold, so the
`matched` twin of each cell is only asserted to be identical and then dropped: every (machine, scheme, flag, seed, scenario) is ONE observation."""
import numpy as np
import pandas as pd

from .. import stats

CELL = dict(window_rule="window_mean", support="all", calibrated=False)
KEY = ["machine", "model", "train_scheme", "flag", "seed", "test_mech"]
SINGLE = ("clean", "mcar30", "block30", "mnar30")
SCEN = {"clean": "none", "mcar30": "mcar", "block30": "block", "mnar30": "mnar"}      # matched pairs
SHIFT_SCEN = ("mcar", "block", "mnar", "mar")                                         # SCCA-AD shifted set
PREDICTED = {"matched": +1, "shifted": -1, "matched_minus_shifted": +1}               # predicted sign of the mean delta (H1 alternatives)


def read_csv(p):
    return pd.read_csv(p, keep_default_na=False, na_values=[""])


def canonical_rows(df, model):
    """One row per KEY for the primary cell of `model`; raises if the clean and matched PR-AUC of any cell differ or a cell is not unique."""
    d = df[(df.model == model) & (df.window_rule == CELL["window_rule"]) & (df.support == CELL["support"]) & (df.calibrated.astype(str) == "False")]
    g = d.groupby(KEY).pr_auc.agg(["min", "max", "size"])
    if len(g) == 0:
        raise ValueError(f"no rows for {model}")
    if not (g["size"] == 2).all():
        raise ValueError("each primary cell must have exactly one clean and one matched row")
    if not ((g["max"] - g["min"]).abs() <= 1e-12).all():
        raise ValueError("PR-AUC differs between clean and matched threshold rows (it must be threshold-independent)")
    out = d[d.thr_mode == "clean"]
    assert not out.duplicated(KEY).any() and len(out) == len(g)
    return out


def machine_deltas(canon, scheme, seeds=3):
    """delta = PR-AUC(actual) - PR-AUC(allobs), seeds averaged first. Index (machine, test_mech)."""
    d = canon[canon.train_scheme == scheme]
    if not (d.groupby(["machine", "test_mech", "flag"]).seed.nunique() == seeds).all():
        raise ValueError(f"{scheme}: every machine/scenario/flag needs {seeds} seeds")
    p = d.groupby(["machine", "test_mech", "flag"]).pr_auc.mean().unstack("flag")
    if p.isna().any().any():
        raise ValueError(f"{scheme}: missing flag")
    return p["actual"] - p["allobs"]


def contrasts(canon_lstm, seeds=3):
    """Per machine: matched = mean delta over the 4 diagonal cells; shifted = mean over the 12 off-diagonal cells (scenarios none/mcar/block/mnar); difference."""
    rows = {}
    for s in SINGLE:
        for m, v in machine_deltas(canon_lstm, s, seeds).items():
            if m[1] in SCEN.values():
                rows[(m[0], s, m[1])] = v
    c = pd.Series(rows)
    out = {}
    for mach in sorted({k[0] for k in c.index}):
        cell = {(s, t): c[(mach, s, t)] for s in SINGLE for t in SCEN.values()}
        mt = np.mean([v for (s, t), v in cell.items() if SCEN[s] == t]); sh = np.mean([v for (s, t), v in cell.items() if SCEN[s] != t])
        assert sum(SCEN[s] == t for (s, t) in cell) == 4 and sum(SCEN[s] != t for (s, t) in cell) == 12
        out[mach] = dict(matched=mt, shifted=sh, matched_minus_shifted=mt - sh)
    return pd.DataFrame(out).T


def pseudomedian(x):
    """Hodges-Lehmann estimator: median of the Walsh averages (x_i + x_j)/2, i <= j. The location parameter the Wilcoxon signed-rank test is about."""
    x = np.asarray(x, dtype=float); i, j = np.triu_indices(len(x))
    return float(np.median((x[i] + x[j]) / 2))


def signed_rank_exact_p(d, max_n=16):
    """Two-sided p of the Wilcoxon signed-rank test by EXHAUSTIVE sign-flip enumeration (independent of SciPy's `method="auto"`, whose handling of ties
    and zeros depends on version and on n). Zero differences (exactly 0) are discarded; tied absolute values get average ranks; if no non-zero difference
    remains the p-value is 1. Statistic |W+ - n(n+1)/4| (W+ = sum of ranks of the positive differences); p = share of all 2^n sign assignments at least as extreme."""
    from scipy.stats import rankdata
    d = np.asarray(d, dtype=float); d = d[d != 0]; n = len(d)
    if n == 0:
        return 1.0
    if n > max_n:
        raise ValueError(f"exhaustive enumeration limited to {max_n} non-zero differences (got {n}); the protocol has 10 machines")
    r = rankdata(np.abs(d))                                            # average ranks for ties (multiples of 0.5: exact in floating point)
    signs = (np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1
    dev = np.abs(signs @ r - r.sum() / 2)
    obs = abs(r[d > 0].sum() - r.sum() / 2)
    return float(np.mean(dev >= obs - 1e-9))


def primary_tests(C, alpha=0.05):
    """Three primary contrasts. p = signed_rank_exact_p (two-sided; null = distribution of the contrast SYMMETRIC ABOUT 0, NOT mean = 0; exhaustive sign flips,
    average ranks for ties, exact zeros discarded, all-zero -> p = 1). `pseudomedian` = Hodges-Lehmann location estimate (descriptive; a zero pseudomedian alone does
    not establish the symmetry null). `ci_lo/ci_hi` = percentile bootstrap 95% CI of the MEAN over machines (5,000 resamples, seed 0). Holm (step-down) over the 3 p-values.
    `supported` = mean AND pseudomedian have the predicted sign, Holm-adjusted p < alpha, and the CI excludes 0 on the predicted side.
    Attainability of adjusted p < 0.05: n_nonzero >= 7 at any Holm rank (min 3 x 2/128 = 0.046875); n_nonzero = 6 only as the largest of the 3 p-values (min 0.03125; as the
    smallest p it is 3 x 2/64 = 0.09375); n_nonzero <= 5 never (min raw 2/32)."""
    def summ(x):
        x = np.asarray(x, dtype=float); lo, hi = stats.bootstrap_ci(x, seed=0)
        return dict(n=len(x), n_nonzero=int((x != 0).sum()), mean=float(x.mean()), ci_lo=lo, ci_hi=hi, p=signed_rank_exact_p(x), pseudomedian=pseudomedian(x))
    res = {k: summ(C[k].to_numpy()) for k in PREDICTED}
    adj = stats.holm([res[k]["p"] for k in PREDICTED])
    for k, a in zip(PREDICTED, adj):
        r = res[k]; r["p_holm"] = a; sign = PREDICTED[k]
        r["supported"] = bool(np.sign(r["mean"]) == sign and np.sign(r["pseudomedian"]) == sign and a < alpha and (r["ci_lo"] > 0 if sign > 0 else r["ci_hi"] < 0))
    import scipy
    out = pd.DataFrame(res).T
    out.attrs.update(scipy=scipy.__version__, wilcoxon="analysis.signed_rank_exact_p (exhaustive sign flips, average ranks, zeros discarded)", holm="maskaudit.stats.holm")
    return out


def scca_success(canon_lstm, canon_scca, seeds=3, n_boot=5000):
    """D = (LSTM-AE shifted drop) - (SCCA-AD shifted drop); N = PR-AUC(SCCA-AD, none) - PR-AUC(LSTM-AE, none). Mixture-trained, flag actual."""
    def per_machine(canon, model):
        d = canon[(canon.train_scheme == "mixture") & (canon.flag == "actual")]
        if not (d.groupby(["machine", "test_mech"]).seed.nunique() == seeds).all():
            raise ValueError(f"{model}: needs {seeds} seeds per machine/scenario")
        p = d.groupby(["machine", "test_mech"]).pr_auc.mean().unstack("test_mech")
        return p["none"], p["none"] - p[list(SHIFT_SCEN)].mean(axis=1)
    ln, ld = per_machine(canon_lstm, "lstm_ae"); sn, sd = per_machine(canon_scca, "scca_ad")
    if list(ln.index) != list(sn.index):
        raise ValueError("models must cover the same machines")
    D, N = (ld - sd).to_numpy(), (sn - ln).to_numpy()
    d_lo, d_hi = stats.bootstrap_ci(D, n=n_boot); n_lo, n_hi = stats.bootstrap_ci(N, n=n_boot)
    c1 = bool(D.mean() >= 0.02 and d_lo > 0.02); c2 = bool(n_lo > -0.02)
    return dict(D_mean=float(D.mean()), D_ci=(d_lo, d_hi), N_mean=float(N.mean()), N_ci=(n_lo, n_hi), cond_i=c1, cond_ii=c2, supported=c1 and c2)
