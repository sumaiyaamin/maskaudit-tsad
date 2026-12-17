import numpy as np
from maskaudit.run import run_machine
from maskaudit.synthetic import make_series, inject


def test_run_machine_smoke_and_rq0():
    full = make_series(T=5000, seed=0)
    te, y = inject(full[2500:], n_events=6)
    rows = run_machine("syn", full[:2500], te, y, mechs=("mcar", "mar"), rates=(0.3,), n_estimators=10)
    import pandas as pd
    d = pd.DataFrame(rows)
    assert {"pca", "iforest", "mask_only"} <= set(d.model)
    assert d.pr_auc.between(0, 1).all() and np.isfinite(d.fa_per_1k).all()
    mo = d[(d.model == "mask_only") & (d.mech == "mcar")]
    assert abs(mo.roc_auc.iloc[0] - 0.5) < 0.1          # RQ0: mask alone is uninformative under MCAR
    ev = d[(d.mech == "event_leak") & (d.model == "mask_only")]
    assert ev.roc_auc.iloc[0] > 0.7                      # but event-linked dropout leaks the label (RQ4 motivation)


def test_native_nans_handled_and_kept_distinct():
    full = make_series(T=5000, seed=0)
    te, y = inject(full[2500:], n_events=6)
    tr = full[:2500].copy(); tr[100:130, 2] = np.nan; tr[0, 5] = np.nan; te[50:60, 1] = np.nan
    rows = run_machine("nan", tr, te, y, mechs=("mcar",), rates=(0.3,), n_estimators=10, events=())
    d = __import__("pandas").DataFrame(rows)
    assert np.isfinite(d.pr_auc).all() and (d.native_nan_train > 0).all() and (d.native_nan_test > 0).all()
    none = d[(d.mech == "none") & (d.model == "mask_only")].iloc[0]
    assert none.synthetic_missing == 0 and none.missing > 0         # native gaps are kept, not hidden
    m = d[d.mech == "mcar"].iloc[0]
    assert m.missing > m.synthetic_missing - 1e-9


def test_constant_channel_driver_and_no_warnings():
    import warnings
    full = make_series(T=3000, seed=0); full[:, 3] = 1.0
    te, y = inject(full[1500:], n_events=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert run_machine("c", full[:1500], te, y, mechs=("mar",), rates=(0.3,), n_estimators=10, events=())


def test_split_calibration_hits_nominal_under_shift():
    full = make_series(T=6000, seed=0)
    te, y = inject(full[3000:] * 1.0 + 1.5, n_events=4)   # value drift at test time
    for cal, ok in (("train", False), ("split", True)):
        rows = run_machine("s", full[:3000], te, y, mechs=("mnar",), rates=(0.3,), n_estimators=10, events=(), calibrate=cal)
        r = [x for x in rows if x["mech"] == "mnar"][0]
        assert (abs(r["synthetic_missing"] - 0.3) < 0.03) == ok


def _syn(T=5000, seed=0, n_events=6):
    full = make_series(T=T, seed=seed)
    te, y = inject(full[T // 2:], n_events=n_events)
    return full[: T // 2].copy(), te, y


def test_select_channels_uses_training_data_only_and_reports():
    from maskaudit.run import select_channels
    tr, te, y = _syn()
    tr[:, 3] = 7.0; tr[:, 4] = np.nan; tr[10:20, 5] = np.nan      # const, all-NaN, partially NaN (kept)
    te_a = te.copy(); te_b = te.copy(); te_b[:, 3] += np.random.default_rng(0).standard_normal(len(te))  # varies in test
    keep = select_channels(tr)
    assert not keep[3] and not keep[4] and keep[5]
    assert np.array_equal(select_channels(tr), keep)               # independent of any test array by construction
    rows = run_machine("k", tr, te_b, y, mechs=("mcar",), rates=(0.3,), n_estimators=10, events=())
    assert rows[0]["n_channels_dropped"] == 2 and rows[0]["n_channels"] == tr.shape[1]
    assert rows[0]["dropped_channels"] == "3,4"
    rows_a = run_machine("k", tr, te_a, y, mechs=("mcar",), rates=(0.3,), n_estimators=10, events=())
    assert rows_a[0]["dropped_channels"] == rows[0]["dropped_channels"]   # test-set variation cannot change the choice


def test_keep_constant_sensitivity_switch():
    tr, te, y = _syn(); tr[:, 3] = 7.0
    rows = run_machine("k", tr, te, y, mechs=("mcar",), rates=(0.3,), n_estimators=10, events=(), drop_constant=False)
    assert rows[0]["n_channels_dropped"] == 0


def test_native_drop_rows_sensitivity():
    tr, te, y = _syn(); tr[100:160, 2] = np.nan; tr[400:410, 6] = np.nan
    a = run_machine("n", tr, te, y, mechs=("mcar",), rates=(0.3,), n_estimators=10, events=(), native_policy="ffill")
    b = run_machine("n", tr, te, y, mechs=("mcar",), rates=(0.3,), n_estimators=10, events=(), native_policy="drop_rows")
    assert a[0]["n_fit_rows"] == a[0]["n_fit_rows_before_native_drop"]
    assert b[0]["n_fit_rows"] == b[0]["n_fit_rows_before_native_drop"] - 70 and b[0]["native_policy"] == "drop_rows"
    assert abs(a[0]["native_nan_train"] - b[0]["native_nan_train"]) < 1e-12   # same data, different fitting policy


def test_event_variants_and_families():
    import pandas as pd
    tr, te, y = _syn(T=8000, n_events=10)
    d = pd.DataFrame(run_machine("e", tr, te, y, mechs=("mcar", "mnar"), rates=(0.3,), n_estimators=10))
    fam = d.groupby("mech").family.first().to_dict()
    assert fam["event_leak"] == fam["event_mild"] == "label_correlated" and fam["mcar"] == "label_independent"
    assert fam["mnar"] == "value_dependent"
    leak = d[(d.mech == "event_leak") & (d.model == "mask_only")].roc_auc.iloc[0]
    mild = d[(d.mech == "event_mild") & (d.model == "mask_only")].roc_auc.iloc[0]
    assert leak > 0.9 and 0.55 < mild < leak


def test_default_calibration_is_split():
    import pandas as pd
    tr, te, y = _syn(T=6000, n_events=4)
    rows = run_machine("s", tr, te + 1.5, y, mechs=("mnar",), rates=(0.3,), n_estimators=10, events=())
    d = pd.DataFrame(rows)
    assert (d.calibration == "split").all()
    assert abs(d[d.mech == "mnar"].synthetic_missing.iloc[0] - 0.3) < 0.03
