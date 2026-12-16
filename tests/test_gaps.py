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
