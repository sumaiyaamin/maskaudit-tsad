import numpy as np
from maskaudit.gaps import generators as g

rng = np.random.default_rng(0)
Z = rng.standard_normal((20000, 6))


def miss(M):
    return 1 - M.mean()


def test_mcar_rate():
    assert abs(miss(g.mcar(20000, 6, 0.3, rng)) - 0.3) < 0.01


def test_block_rate_and_length():
    M = g.block(20000, 6, 0.3, rng, mean_len=10)
    assert abs(miss(M) - 0.3) < 0.03
    runs = []
    col = (M[:, 0] == 0).astype(int)
    d = np.diff(np.r_[0, col, 0])
    runs = np.where(d == -1)[0] - np.where(d == 1)[0]
    assert 7 < runs.mean() < 13


def test_mar_driver_never_removed_and_rate():
    p = g.fit_mar(Z, 0.3, 2.0, driver=2)
    M = g.apply_mar(Z, p, rng)
    assert M[:, 2].all()
    others = np.delete(M, 2, axis=1)
    assert abs((1 - others.mean()) - 0.3) < 0.01


def test_mnar_depends_on_own_value():
    p = g.fit_mnar(Z, 0.3, 2.0)
    M = g.apply_mnar(Z, p, rng)
    assert abs(miss(M) - 0.3) < 0.01
    hi = Z > 1.0
    assert (1 - M[hi]).mean() > (1 - M[~hi]).mean() + 0.2


def test_frozen_intercepts_reused_on_new_data():
    p = g.fit_mnar(Z, 0.3, 2.0)
    Z2 = np.random.default_rng(5).standard_normal((20000, 6))
    assert abs(miss(g.apply_mnar(Z2, p, rng)) - 0.3) < 0.02


def test_event_linked_more_missing_inside_events():
    y = np.zeros(20000, int); y[5000:8000] = 1
    M = g.event_linked(y, 6, 0.1, 0.5, rng)
    assert (1 - M[y == 1]).mean() > (1 - M[y == 0]).mean() + 0.3


def test_sigmoid_no_overflow_and_matches_reference():
    import warnings
    x = np.array([-1e4, -800.0, -30.0, -1.0, 0.0, 1.0, 30.0, 800.0, 1e4])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = g._sigmoid(x)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    ok = np.abs(x) < 30
    assert np.allclose(p[ok], 1 / (1 + np.exp(-x[ok])), atol=1e-12, rtol=0)
    assert p[0] == 0.0 and p[-1] == 1.0


def test_extreme_values_do_not_break_mnar_masks():
    import warnings
    Zx = np.random.default_rng(3).standard_normal((5000, 4)); Zx[:50, 1] = 1e6; Zx[50:100, 2] = -1e6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = g.apply_mnar(Zx, g.fit_mnar(Zx, 0.3, 2.0), np.random.default_rng(0))
    assert set(np.unique(M)) <= {0.0, 1.0} and M[:50, 1].sum() == 0   # certain deletion at +1e6, no NaN
