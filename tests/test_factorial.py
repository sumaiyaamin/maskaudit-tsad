import numpy as np
from maskaudit.factorial import ALL_CELLS, prepare
from maskaudit.scoring import point_scores
from maskaudit.stats import main_effect_fractions


def test_eight_cells():
    assert len(ALL_CELLS) == 8 and len({c.name for c in ALL_CELLS}) == 8


def test_identity_without_gaps():
    """With no gaps, every cell must give identical inputs and weights."""
    r = np.random.default_rng(0)
    X = r.standard_normal((50, 3)); M = np.ones_like(X)
    ref = prepare(X, M, X, ALL_CELLS[0])
    for c in ALL_CELLS:
        for a, b in zip(prepare(X, M, X, c), ref):
            assert np.array_equal(a, b)


def test_support_switch_changes_weights_only():
    r = np.random.default_rng(1)
    X = r.standard_normal((50, 3)); M = (r.random((50, 3)) > 0.5).astype(np.float32)
    c_obs, c_all = [c for c in ALL_CELLS if c.values == "filled" and c.flag == "actual"]
    xi1, mi1, w1 = prepare(X, M, X, c_obs); xi2, mi2, w2 = prepare(X, M, X, c_all)
    assert np.array_equal(xi1, xi2) and np.array_equal(mi1, mi2) and not np.array_equal(w1, w2)


def test_observed_only_score_ignores_missing_error():
    x = np.zeros((1, 3)); xhat = np.array([[0.0, 5.0, 0.0]]); m = np.array([[1, 0, 1]], float)
    assert point_scores(x, xhat, m)[0] == 0.0
    assert point_scores(x, xhat, np.ones_like(m))[0] > 0


def test_variance_decomposition_isolates_support():
    n = 20
    s = np.zeros((2, 2, 2, n)); s[:, :, 1, :] = 1.0  # only support matters
    f = main_effect_fractions(s + 1e-9 * np.random.default_rng(0).standard_normal(s.shape))
    assert f["support"] > 0.99 and f["values"] < 0.01 and f["flag"] < 0.01


def test_decompose_2x2():
    from maskaudit.stats import decompose_2x2
    r = np.random.default_rng(0); n = 30
    y = np.zeros((2, 2, n)); y[:, 1, :] = 1.0                  # only factor B matters
    f = decompose_2x2(y + 1e-9 * r.standard_normal(y.shape))
    assert f["B"] > 0.99 and f["A"] < 0.01 and f["AxB"] < 0.01
    y2 = np.zeros((2, 2, n)); y2[1, 1, :] = 1.0                # pure interaction plus main effects
    f2 = decompose_2x2(y2)
    assert abs(f2["A"] + f2["B"] + f2["AxB"] + f2["residual"] - 1) < 1e-9 and f2["AxB"] > 0.3
