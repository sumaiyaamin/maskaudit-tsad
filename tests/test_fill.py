import numpy as np
from maskaudit import fill


def _data(seed=0):
    r = np.random.default_rng(seed)
    X = r.standard_normal((300, 4)); M = (r.random((300, 4)) > 0.4).astype(np.float32)
    return X, M


def test_ffill_is_causal():
    X, M = _data()
    init = np.zeros(4)
    a = fill.causal_ffill(X, M, init)
    X2 = X.copy(); X2[150:] += 100.0  # change the future
    b = fill.causal_ffill(X2, M, init)
    assert np.allclose(a[:150], b[:150])


def test_fill_ignores_values_at_missing_positions():
    X, M = _data()
    Xp = np.where(M > 0, X, np.nan)  # poison missing entries
    for out in (fill.causal_ffill(Xp, M, np.zeros(4)), fill.mean_fill(Xp, M, np.zeros(4)), fill.zero_fill(Xp, M)):
        assert np.isfinite(out).all()


def test_ffill_values_and_leading_gap():
    X = np.array([[1.0], [2.0], [3.0]]); M = np.array([[0], [1], [0]], dtype=np.float32)
    assert fill.causal_ffill(X, M, np.array([9.0])).ravel().tolist() == [9.0, 2.0, 2.0]


def test_time_since_last_seen():
    M = np.array([[1], [0], [0], [1], [0]], dtype=np.float32)
    assert fill.time_since_last_seen(M).ravel().tolist() == [0, 1, 2, 0, 1]
