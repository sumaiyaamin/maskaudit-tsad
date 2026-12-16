import numpy as np
from maskaudit import metrics as mt
from maskaudit.data.split import train_val_split, fit_scaler
from maskaudit.models.mask_only import missing_fraction_score
from maskaudit.gaps.generators import mcar
from maskaudit.stats import holm


def test_perfect_and_chance_auc():
    y = np.r_[np.zeros(50), np.ones(50)]
    assert mt.roc_auc(y, y) == 1.0 and mt.pr_auc(y, y) == 1.0


def test_event_recall_delay_and_fa():
    y = np.zeros(100, int); y[40:50] = 1; y[80:90] = 1
    s = np.zeros(100); s[43] = 1; s[5] = 1
    rec, delay = mt.event_recall_and_delay(y, s, 0.5)
    assert rec == 0.5 and delay == 3.0
    assert abs(mt.false_alarms_per_1k(y, s, 0.5) - 1000 / 80) < 1e-9


def test_point_adjust_inflates():
    y = np.zeros(20, int); y[5:15] = 1
    pred = np.zeros(20, bool); pred[7] = True
    assert mt.prf1(y, mt.point_adjust(y, pred))[1] == 1.0 and mt.prf1(y, pred)[1] == 0.1


def test_split_no_overlap_and_gap():
    X = np.arange(1000)[:, None].astype(float)
    tr, va = train_val_split(X, 0.2, gap=100)
    assert tr[-1, 0] + 100 < va[0, 0] + 1 and len(set(tr.ravel()) & set(va.ravel())) == 0


def test_scaler_train_only_and_constant_channel():
    X = np.c_[np.arange(10.0), np.ones(10)]
    mu, sd = fit_scaler(X)
    assert sd[1] == 1.0 and np.isclose(mu[0], 4.5)


def test_rq0_mask_only_at_chance_under_random_gaps():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.1).astype(int)       # labels independent of mask
    M = mcar(5000, 10, 0.3, rng)
    assert abs(mt.roc_auc(y, missing_fraction_score(M)) - 0.5) < 0.05


def test_holm_monotone():
    a = holm([0.01, 0.04, 0.03])
    assert np.allclose(a, [0.03, 0.06, 0.06])
