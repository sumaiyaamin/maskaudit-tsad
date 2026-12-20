import numpy as np
import pandas as pd
import pytest
from maskaudit.h2 import analysis as A

MACH = [f"m{i}" for i in range(10)]
SCEN = ["none", "mcar", "block", "mnar", "mar", "event_leak", "event_mild"]


def build(model, schemes, pr, seeds=3, thr_noise=0.0):
    """pr(machine_idx, scheme, flag, scen, seed) -> PR-AUC; emits the clean AND matched row for the primary cell plus distractor cells."""
    rows = []
    for i, m in enumerate(MACH):
        for s in schemes:
            for f in ("actual", "allobs"):
                for sd in range(seeds):
                    for sc in SCEN:
                        for rule in ("window_mean", "last"):
                            for sup in ("all", "observed"):
                                for cal in (False, True):
                                    for thr in ("clean", "matched"):
                                        v = pr(i, s, f, sc, sd)
                                        if (rule, sup, cal) != ("window_mean", "all", False):
                                            v = 0.99                       # distractors must never be selected
                                        rows.append(dict(machine=m, model=model, train_scheme=s, flag=f, seed=sd, test_mech=sc, window_rule=rule, support=sup,
                                                         calibrated=cal, thr_mode=thr, pr_auc=v + (thr_noise if thr == "matched" else 0.0)))
    return pd.DataFrame(rows)


SINGLE = list(A.SINGLE)


def _noise(sd_, *key):          # deterministic per cell, so the clean and matched twins carry identical values
    import zlib
    return np.random.default_rng(zlib.crc32(repr(key).encode())).normal(0, sd_)


def pr_flag(i, s, f, sc, sd, matched_gain=0.05, shifted_loss=0.03):
    base = 0.4 + 0.01 * i + 0.001 * sd
    if f == "allobs":
        return base
    return base + (matched_gain if A.SCEN[s] == sc else -shifted_loss) if sc in A.SCEN.values() else base


def test_canonical_selects_exactly_one_row_per_cell():
    df = build("lstm_ae", SINGLE, pr_flag); c = A.canonical_rows(df, "lstm_ae")
    assert len(c) == 10 * 4 * 2 * 3 * 7 and not c.duplicated(A.KEY).any() and (c.thr_mode == "clean").all()
    assert (c.window_rule == "window_mean").all() and (c.support == "all").all() and (c.calibrated.astype(str) == "False").all()
    assert (c.pr_auc < 0.9).all()                                                    # no distractor cell leaked in


def test_canonical_rejects_threshold_dependent_pr_auc_and_missing_twin():
    with pytest.raises(ValueError, match="threshold-independent"):
        A.canonical_rows(build("lstm_ae", SINGLE, pr_flag, thr_noise=1e-6), "lstm_ae")
    df = build("lstm_ae", SINGLE, pr_flag); df = df[~((df.thr_mode == "matched") & (df.machine == "m0") & (df.seed == 0) & (df.test_mech == "none") & (df.train_scheme == "clean") & (df.flag == "actual"))]
    with pytest.raises(ValueError, match="exactly one clean and one matched"):
        A.canonical_rows(df, "lstm_ae")


def test_contrasts_and_primary_tests_known_effect():
    C = A.contrasts(A.canonical_rows(build("lstm_ae", SINGLE, pr_flag), "lstm_ae"))
    assert np.allclose(C.matched, 0.05) and np.allclose(C.shifted, -0.03) and np.allclose(C.matched_minus_shifted, 0.08)
    noisy = lambda i, s, f, sc, sd: pr_flag(i, s, f, sc, sd) + (_noise(0.005, i, s, sc, sd) if f == "actual" else 0)
    T = A.primary_tests(A.contrasts(A.canonical_rows(build("lstm_ae", SINGLE, noisy), "lstm_ae")))
    assert T.supported.all() and (T.p_holm >= T.p).all() and T.loc["shifted", "ci_hi"] < 0 < T.loc["matched", "ci_lo"]


def test_wrong_direction_is_not_supported_even_if_significant():
    flipped = lambda i, s, f, sc, sd: pr_flag(i, s, f, sc, sd, matched_gain=-0.05, shifted_loss=-0.03)
    noisy = lambda i, s, f, sc, sd: flipped(i, s, f, sc, sd) + (_noise(0.003, i, s, sc, sd) if f == "actual" else 0)
    T = A.primary_tests(A.contrasts(A.canonical_rows(build("lstm_ae", SINGLE, noisy), "lstm_ae")))
    assert not T.loc["matched", "supported"] and not T.loc["shifted", "supported"] and T.loc["matched", "p"] < 0.05


def test_two_sided_wilcoxon_is_used():
    from maskaudit import stats
    d = np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.07, -0.02, -0.04, -0.05, -0.06])
    assert stats.wilcoxon_vs_zero(d) == stats.wilcoxon_vs_zero(-d) < 0.05 and stats.wilcoxon_vs_zero(d) > 0.001   # two-sided: p of the mirrored data is equal


def test_incomplete_seeds_or_cells_rejected():
    df = build("lstm_ae", SINGLE, pr_flag, seeds=2)
    with pytest.raises(ValueError, match="seeds"):
        A.contrasts(A.canonical_rows(df, "lstm_ae"))


def mix(gap_l, gap_s, none_l=0.5, none_s=0.5):
    def make(none, gap):
        def f(i, s, flag, sc, sd):
            return none + 0.001 * i if sc == "none" else none + 0.001 * i - gap
        return f
    return A.canonical_rows(build("lstm_ae", ["mixture"], make(none_l, gap_l)), "lstm_ae"), A.canonical_rows(build("scca_ad", ["mixture"], make(none_s, gap_s)), "scca_ad")


def test_scca_success_rule_thresholds():
    l, s = mix(0.10, 0.07); r = A.scca_success(l, s)                      # D = 0.03, N = 0
    assert r["cond_i"] and r["cond_ii"] and r["supported"] and abs(r["D_mean"] - 0.03) < 1e-9
    l, s = mix(0.10, 0.085); r = A.scca_success(l, s)                     # D = 0.015 < 0.02
    assert not r["cond_i"] and not r["supported"]
    l, s = mix(0.10, 0.07, none_s=0.46); r = A.scca_success(l, s)         # N = -0.04: non-inferiority fails
    assert r["cond_i"] is True and not r["cond_ii"] and not r["supported"]
    l, s = mix(0.10, 0.0799); r = A.scca_success(l, s)                    # D = 0.0201 but CI is a point at 0.0201 > 0.02 -> supported
    assert r["supported"]
    l, s = mix(0.10, 0.08); r = A.scca_success(l, s)                      # D = 0.02 exactly: CI lower bound == 0.02, not strictly above
    assert not r["cond_i"]


def test_pseudomedian_is_hodges_lehmann_and_differs_from_the_mean():
    assert abs(A.pseudomedian([1, 2, 3]) - 2.0) < 1e-12                       # Walsh averages 1,1.5,2,2,2.5,3 -> median 2
    skew = [0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.03, 0.04, 0.05, 0.60]      # one outlier machine
    assert A.pseudomedian(skew) < np.mean(skew) - 0.03


def test_primary_table_reports_pseudomedian_and_requires_its_sign():
    C = A.contrasts(A.canonical_rows(build("lstm_ae", SINGLE, pr_flag), "lstm_ae")); T = A.primary_tests(C)
    assert "pseudomedian" in T and np.allclose(T.loc["matched", "pseudomedian"], 0.05) and T.loc["shifted", "pseudomedian"] < 0
    # mean positive but pseudomedian negative (one huge outlier machine): must NOT be "supported"
    C2 = C.copy(); C2["matched"] = [-0.02] * 9 + [0.90]
    T2 = A.primary_tests(C2); assert T2.loc["matched", "mean"] > 0 > T2.loc["matched", "pseudomedian"] and not T2.loc["matched", "supported"]


def _brute_p(d):
    """Independent reference written separately from the implementation: python loops over all sign assignments."""
    import itertools
    from scipy.stats import rankdata
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0:
        return 1.0
    r = rankdata(np.abs(d)); mean = r.sum() / 2; obs = abs(r[d > 0].sum() - mean)
    vals = [sum(rr for rr, s in zip(r, sg) if s) for sg in itertools.product([0, 1], repeat=len(d))]
    return sum(abs(v - mean) >= obs - 1e-9 for v in vals) / len(vals)


CASES = [[-.05, .02, .031, -.044, .052, .063, .017, .081, -.009, .1],          # no ties
         [-.05, .02, .02, -.04, .05, .06, .05, .08, -.01, .1],                   # tied absolute values
         [0, .02, -.03, .04, .05, -.06, .07, .08, .09, .1],                      # one zero (discarded)
         [0, .02, -.02, .04, .05, -.06, .05, .08, .09, .1],                      # ties and a zero
         [0, 0, 0, .02, -.02, .04, .05, -.06, .05, .08],                         # three zeros, ties
         [.01] * 4 + [-.01] * 3 + [.02, .03, -.03]]                              # heavy ties


@pytest.mark.parametrize("d", CASES)
def test_signed_rank_p_is_exhaustive_and_matches_independent_reference_and_scipy(d):
    from maskaudit import stats
    p = A.signed_rank_exact_p(d)
    assert abs(p - _brute_p(d)) < 1e-12
    assert abs(p - stats.wilcoxon_vs_zero(d)) < 1e-12          # SciPy 'auto' agrees here (n <= 13); the primary table does not depend on it


def test_all_zero_is_explicit_and_minimum_p_by_n():
    assert A.signed_rank_exact_p(np.zeros(10)) == 1.0 and A.signed_rank_exact_p([]) == 1.0
    assert abs(A.signed_rank_exact_p(np.arange(1, 11) * 0.01) - 2 / 1024) < 1e-15
    assert abs(A.signed_rank_exact_p(np.arange(1, 7) * 0.01) - 2 / 64) < 1e-15 and abs(A.signed_rank_exact_p(np.arange(1, 8) * 0.01) - 2 / 128) < 1e-15
    with pytest.raises(ValueError, match="exhaustive"):
        A.signed_rank_exact_p(np.arange(1, 20) * 0.01)


def test_holm_attainability_by_number_of_nonzero_differences():
    """n_nonzero <= 5: raw p >= 2/32 > 0.05, never. n = 6: min raw 2/64 = 0.03125, attainable only as the LARGEST of the 3 p-values (Holm factor 1) with the other two rejected;
    as the smallest p its adjusted value is 0.09375. n >= 7: min raw 2/128, adjusted 0.046875 even as the smallest p, so attainable at any Holm rank."""
    from maskaudit import stats
    assert 2 / 32 > 0.05
    assert stats.holm([2 / 64, 0.8, 0.9])[0] == pytest.approx(0.09375) and stats.holm([2 / 128, 0.8, 0.9])[0] == pytest.approx(0.046875)
    assert stats.holm([0.002, 0.002, 2 / 64])[2] == pytest.approx(0.03125)
    base = A.contrasts(A.canonical_rows(build("lstm_ae", SINGLE, pr_flag), "lstm_ae")).copy()
    quiet = [0.01, -0.02, 0.015, -0.012, 0.03, -0.025, 0.005, -0.008, 0.02, -0.018]          # large p: matched has the smallest p
    C = base.copy(); C["shifted"] = quiet; C["matched_minus_shifted"] = quiet[::-1]
    C["matched"] = [0.0] * 4 + [0.05, 0.06, 0.07, 0.08, 0.09, 0.10]                           # 6 non-zero, all positive
    T = A.primary_tests(C); assert T.loc["matched", "n_nonzero"] == 6 and abs(T.loc["matched", "p_holm"] - 0.09375) < 1e-9 and not T.loc["matched", "supported"]
    C["matched"] = [0.0] * 3 + [0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11]                     # 7 non-zero
    T = A.primary_tests(C); assert abs(T.loc["matched", "p"] - 2 / 128) < 1e-15 and abs(T.loc["matched", "p_holm"] - 0.046875) < 1e-12


def test_holm_values_and_primary_table_uses_them():
    from maskaudit import stats
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]) and np.allclose(stats.holm([0.5, 0.2, 0.001]), [0.5, 0.4, 0.003])
    rng = np.random.default_rng(0)
    noisy = lambda i, s, f, sc, sd: pr_flag(i, s, f, sc, sd) + (_noise(0.02, i, s, sc, sd) if f == "actual" else 0)
    T = A.primary_tests(A.contrasts(A.canonical_rows(build("lstm_ae", SINGLE, noisy), "lstm_ae")))
    assert np.allclose(T.p_holm.astype(float), stats.holm(T.p.astype(float))) and (T.p_holm.astype(float) >= T.p.astype(float)).all()
    assert T.p.astype(float).between(2 / 1024 - 1e-12, 1).all()


def test_primary_table_records_scipy_version():
    import scipy
    T = A.primary_tests(A.contrasts(A.canonical_rows(build("lstm_ae", SINGLE, pr_flag), "lstm_ae")))
    assert T.attrs["scipy"] == scipy.__version__ and "exact" in T.attrs["wilcoxon"]
