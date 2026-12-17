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
    ev = d[(d.mech == "event") & (d.model == "mask_only")]
    assert ev.roc_auc.iloc[0] > 0.7                      # but event-linked dropout leaks the label (RQ4 motivation)


def test_native_nans_handled_and_kept_distinct():
    full = make_series(T=5000, seed=0)
    te, y = inject(full[2500:], n_events=6)
    tr = full[:2500].copy(); tr[100:130, 2] = np.nan; tr[0, 5] = np.nan; te[50:60, 1] = np.nan
    rows = run_machine("nan", tr, te, y, mechs=("mcar",), rates=(0.3,), n_estimators=10, event=False)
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
        assert run_machine("c", full[:1500], te, y, mechs=("mar",), rates=(0.3,), n_estimators=10, event=False)


def test_split_calibration_hits_nominal_under_shift():
    full = make_series(T=6000, seed=0)
    te, y = inject(full[3000:] * 1.0 + 1.5, n_events=4)   # value drift at test time
    for cal, ok in (("train", False), ("split", True)):
        rows = run_machine("s", full[:3000], te, y, mechs=("mnar",), rates=(0.3,), n_estimators=10, event=False, calibrate=cal)
        r = [x for x in rows if x["mech"] == "mnar"][0]
        assert (abs(r["synthetic_missing"] - 0.3) < 0.03) == ok
