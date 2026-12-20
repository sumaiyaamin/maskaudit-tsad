import subprocess, sys
import numpy as np
import pytest

from maskaudit.h2 import pipeline as P


def synth(T_tr=1500, T_te=900, D=5, seed=0):
    rng = np.random.default_rng(seed)
    def ar(T):
        z = np.zeros((T, D)); e = rng.standard_normal((T, D))
        for t in range(1, T): z[t] = 0.9 * z[t - 1] + e[t]
        return z
    tr, te = ar(T_tr), ar(T_te); tr[:, 0] = 3.0                         # constant channel -> dropped
    y = np.zeros(T_te, int); y[400:430] = 1; te[400:430] += 4.0
    return tr, te, y


def err_fn(x, m):                      # model-free stand-in: squared filled value
    return (x ** 2).astype(np.float32)


def run(prep, y, **kw):
    return P.evaluate_model(err_fn, prep, "mcar30", "actual", "fake", "machine-x", 0, y=y, L=50, val_stride=5, **kw)


def test_fixed_machine_draw_and_debug_machine():
    assert P.draw_eval_machines() == P.EVAL_MACHINES and len(set(P.EVAL_MACHINES)) == 10
    assert P.DEBUG_MACHINE not in P.EVAL_MACHINES
    assert len(P.all_smd_machines()) == 28


def test_relation_labels():
    assert P.relation("mcar30", "mcar") == "matched" and P.relation("mcar30", "mnar") == "shifted"
    assert P.relation("clean", "none") == "matched" and P.relation("clean", "mcar") == "shifted"
    assert P.relation("mnar30", "mar") == "shifted" and P.relation("mixture", "mcar") == "mixture"


def test_scenario_seed_matches_baseline_formula():
    import zlib
    assert P.scenario_seed("mnar", 0.3, 2) == 2 * 1009 + 30 * 31 + zlib.crc32(b"mnar") % 997


def test_prepare_uses_training_data_only():
    tr, te, y = synth()
    a = P.prepare_machine(tr, te, window=50)
    te2 = te * 7 + 100                                                   # radically different test data
    b = P.prepare_machine(tr, te2, window=50)
    for k in ("keep", "Zfit", "Zval", "Mn_fit", "Mn_val", "init"):
        assert np.array_equal(a[k], b[k]), k
    assert not a["keep"][0] and a["n_dropped"] == 1
    assert len(a["Zfit"]) + 50 + len(a["Zval"]) <= len(tr)               # one-window gap between fit and validation rows


def test_scores_never_depend_on_labels_and_thresholds_never_on_test():
    tr, te, y = synth()
    prep = P.prepare_machine(tr, te, window=50)
    r_lab = run(prep, y); r_nolab = run(prep, None)
    assert "pr_auc" in r_lab[0] and "pr_auc" not in r_nolab[0]           # debug mode computes no metrics
    non_event = [i for i, r in enumerate(r_lab) if r["test_mech"] not in P.EVENT_SCENARIOS]
    assert len(non_event) == len(r_nolab)
    for i, r in zip(non_event, r_nolab):
        assert r_lab[i]["threshold"] == r["threshold"] and r_lab[i]["score_max"] == r["score_max"]
    y_shuffled = np.random.default_rng(1).permutation(y)
    r_shuf = run(prep, y_shuffled, with_events=False)
    assert [r["threshold"] for r in r_shuf] == [r["threshold"] for r in r_lab if r["test_mech"] not in P.EVENT_SCENARIOS]
    # thresholds come from validation data only: changing TEST data leaves them identical, changing VALIDATION changes them
    prep_te = dict(prep, Zte=prep["Zte"] * 3.0)
    assert [r["threshold"] for r in run(prep_te, y, with_events=False)] == [r["threshold"] for r in r_shuf]
    prep_va = dict(prep, Zval=prep["Zval"] * 3.0)
    assert [r["threshold"] for r in run(prep_va, y, with_events=False)] != [r["threshold"] for r in r_shuf]


def test_row_grid_and_pre_registered_rules():
    tr, te, y = synth(); prep = P.prepare_machine(tr, te, window=50)
    rows = run(prep, y)
    assert len(rows) == (5 + 2) * 2 * 2 * 2 * 2                          # scenarios x rules x supports x calibrated x thr modes
    assert {r["window_rule"] for r in rows} == {"window_mean", "last"} and P.RULES[0] == "window_mean"
    assert {r["thr_mode"] for r in rows} == {"clean", "matched"} and {r["calibrated"] for r in rows} == {True, False}
    assert {r["support"] for r in rows} == {"observed", "all"}
    assert all(r["n_scored"] == len(te) - 50 + 1 for r in rows) and all(r["finite"] for r in rows)
    none = [r for r in rows if r["test_mech"] == "none"]
    assert all(abs(r["missing"]) < 1e-9 for r in none)
    assert {r["relation"] for r in rows if r["test_mech"] == "mcar"} == {"matched"}
    assert {r["relation"] for r in rows if r["test_mech"] == "mar"} == {"shifted"}


def test_calibration_masks_are_label_free_fixed_and_cover_0_to_60():
    tr, te, y = synth(); prep = P.prepare_machine(tr, te, window=50)
    a = P.calibration_masks(prep["Zval"], prep["Mn_val"], 5); b = P.calibration_masks(prep["Zval"], prep["Mn_val"], 5)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    rates = [1 - m.mean() for m in a]
    assert rates[0] == 0 and 0.5 < rates[-1] < 0.7


def test_runner_guards():
    base = [sys.executable, "scripts/run_h2.py"]
    for args in (["--eval", "--machines", "machine-1-1"], ["--eval", "--debug"], [], ["--eval", "--epochs", "3"],
                 ["--eval", "--machines", "machine-2-3"]):
        r = subprocess.run(base + args, capture_output=True, text=True, env={**__import__('os').environ, 'PYTHONPATH': 'src'})
        assert r.returncode == 2, (args, r.stderr[-300:])


def test_fill_difference_diagnostic_and_context_removes_boundary_gap():
    from maskaudit.h2.fill_diag import fill_difference
    from maskaudit.gaps import generators as g
    tr, te, y = synth(T_te=3000); prep = P.prepare_machine(tr, te, window=50)
    Z = prep["Zte"]
    M = g.block(len(Z), Z.shape[1], 0.5, np.random.default_rng(0), 10)
    r = fill_difference(Z, M, L=50, context=50, stride=5)
    assert r["in_window_frac_of_missing_differing"] > r["with_context_frac_of_missing_differing"] >= 0
    assert r["in_window_frac_differing_first10_steps"] > r["in_window_frac_of_missing_differing"]   # concentrated at window starts
    full = fill_difference(Z, np.ones_like(M), L=50, context=50, stride=5)
    assert full["n_missing_entries"] == 0 and full["in_window_frac_of_missing_differing"] == 0.0


def test_run_length_stats_and_staleness():
    from maskaudit.h2.fill_diag import run_length_stats, staleness
    M = np.ones((1000, 2), np.float32); M[100:400, 0] = 0; M[500:510, 1] = 0
    st = staleness(M)
    assert st[99, 0] == 0 and st[100, 0] == 1 and st[399, 0] == 300 and st[400, 0] == 0
    r = run_length_stats(M, contexts=(100, 200))
    assert r["run_max"] == 300 and r["n_runs"] == 2
    assert abs(r["missing_entries_stale_gt_100"] - 200 / 310) < 1e-9          # 300-run: steps 101..300 are >100 stale
    assert abs(r["missing_entries_stale_gt_200"] - 100 / 310) < 1e-9


def test_window_exposure():
    from maskaudit.h2.fill_diag import window_exposure
    M = np.ones((600, 3), np.float32); M[100:400, 0] = 0
    r = window_exposure(M, L=100, stride=50)
    ends = np.arange(99, 600, 50)
    exp = np.mean([(M[e - 99:e + 1, 0] == 0).all() for e in ends])
    assert abs(r["frac_windows_any_channel_fully_missing"] - exp) < 1e-9 and r["frac_windows_half_channels_fully_missing"] == 0.0
    assert 0 < r["frac_missing_entries_last_obs_before_window"] <= 1
    assert window_exposure(np.ones((600, 3)))["frac_windows_any_channel_fully_missing"] == 0.0


def test_drift_stats():
    from maskaudit.h2.fill_diag import drift_stats
    rng = np.random.default_rng(0); Zf = rng.standard_normal((5000, 3)); Zt = rng.standard_normal((3000, 3)); Zt[1000:1800, 1] += 8
    r = drift_stats(Zf, Zt)
    assert r["longest_outside_stretch"] >= 780 and r["n_channels_stretch_gt_500"] == 1
    same = drift_stats(Zf, rng.standard_normal((3000, 3)))
    assert same["longest_outside_stretch"] < 10 and same["n_channels_outside_gt_5pct"] == 0


def test_channel_link_identifies_the_shifted_channel():
    from maskaudit.h2.fill_diag import channel_link
    from maskaudit.gaps import generators as g
    rng = np.random.default_rng(0); Zf = rng.standard_normal((5000, 3)); Zt = rng.standard_normal((6000, 3)); Zt[2000:3500, 1] += 8
    M = g.apply_mnar(Zt, g.fit_mnar(Zt, 0.3, 2.0), np.random.default_rng(1))
    r = channel_link(Zf, Zt, M)
    assert r["out_stretch"][1] >= 1400 and r["out_stretch"][0] < 20 and r["p_stretch_test"][1] > 1000
    assert r["run_max_test"][1] == r["run_max_test"].max() and r["p_stretch_fit"].max() < 50
