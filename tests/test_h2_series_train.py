"""Numpy-only tests of the series-level training data (no torch needed)."""
import numpy as np
import pytest

from maskaudit import fill
from maskaudit.h2 import pipeline as P
from maskaudit.h2 import train_series as T
from test_h2_pipeline import synth


@pytest.fixture(scope="module")
def prep():
    tr, te, y = synth(T_tr=3000, T_te=900)
    return P.prepare_machine(tr, te, window=50)


def windows(a, ends, L):
    return a[ends[:, None] - (L - 1) + np.arange(L)[None, :]]


def test_exact_fill_match_including_outage_longer_than_100_steps():
    rng = np.random.default_rng(0); Z = rng.standard_normal((1200, 3)); init = np.zeros(3)
    M = np.ones((1200, 3), np.float32); M[300:800, 0] = 0; M[100:1000, 1] = 0          # 500- and 900-step outages
    x = T.fill_inputs(Z, M, init)
    ref = fill.causal_ffill(Z, M, init)
    assert np.array_equal(x, ref)
    L = 100; ends = np.array([450, 699, 799, 1050])                                         # windows starting 150+ steps after the last observation
    w = windows(x, ends, L)
    assert np.array_equal(w, windows(ref, ends, L))
    assert (w[0, :, 0] == Z[299, 0]).all()                    # window 351..450 of channel 0 holds the value seen at step 299 (>= 50 back)
    assert (w[1, :, 1] == Z[99, 1]).all()                      # channel 1: last observation 600 steps before the window end
    assert (windows(x, np.array([299]), L)[0, :, 1] == Z[99, 1]).all()  # last observation > 100 steps before the window start


def test_epoch_arrays_use_the_test_time_fill_and_series_masks(prep):
    gf = T.make_gap_factory(prep)
    for scheme in T.SERIES_SCHEMES:
        E = T.prepare_epoch(prep, scheme, gf, "m", 0, 0)
        assert np.array_equal(E["x_in"], fill.causal_ffill(prep["Zfit"], E["m_in"], prep["init"]))
        assert np.array_equal(E["m_in"], E["m_true"]) and E["u"].sum() == 0 and np.array_equal(E["target"], prep["Zfit"])
        assert E["m_true"].shape == prep["Zfit"].shape
        ends = P.window_ends(len(prep["Zfit"]), 50, 10)
        assert windows(E["x_in"], ends, 50).shape == (len(ends), 50, prep["Zfit"].shape[1])      # the model gets L steps only
        assert ends.max() < len(prep["Zfit"])                                                   # inside the fit rows


def test_training_masks_use_the_same_generators_as_test_scenarios(prep):
    gf = T.make_gap_factory(prep); Z, Mn = prep["Zfit"], prep["Mn_fit"]
    for scheme, mech in T.SCHEME_TO_MECH.items():
        E = T.prepare_epoch(prep, scheme, gf, "m", 3, 2)
        direct = gf.make(mech, Z, 0.3, np.random.default_rng(T.mask_seed("m", scheme, 3, 2))) * Mn
        assert np.array_equal(E["m_true"], direct)                                  # same code path, same calibration
        assert abs((1 - E["m_true"]).mean() - 0.3) < (0.05 if mech == "block" else 0.02), scheme   # target rate (block: 4-channel chain, noisier)
    assert np.array_equal(T.prepare_epoch(prep, "clean", gf, "m", 0, 0)["m_true"], Mn)


def test_series_mask_is_not_per_window(prep):
    gf = T.make_gap_factory(prep)
    M = T.prepare_epoch(prep, "block30", gf, "m", 0, 0)["m_true"]
    runs = []
    for j in range(M.shape[1]):
        d = np.diff(np.r_[0, (M[:, j] == 0).astype(np.int8), 0]); runs += list(np.where(d == -1)[0] - np.where(d == 1)[0])
    assert max(runs) > 30 and len(M) > 1000                                          # chain runs through the whole series


def test_seed_policy():
    base = T.mask_seed("m", "mcar30", 0, 1)
    assert base == T.mask_seed("m", "mcar30", 0, 1)                                      # reproducible
    assert len({base, T.mask_seed("m", "mcar30", 1, 1), T.mask_seed("m", "mcar30", 0, 2), T.mask_seed("m", "mnar30", 0, 1),
                T.mask_seed("n", "mcar30", 0, 1)}) == 5                                  # independent across seed/epoch/scheme/machine
    assert T.init_seed("m", "lstm_ae", "mcar30", 0) == T.init_seed("m", "lstm_ae", "mcar30", 0)
    assert len({T.init_seed("m", "lstm_ae", "mcar30", 0), T.init_seed("m", "scca_ad", "mcar30", 0),
                T.init_seed("m", "lstm_ae", "mnar30", 0), T.init_seed("m", "lstm_ae", "mcar30", 1)}) == 4
    import inspect
    for f in (T.mask_seed, T.hide_seed, T.init_seed, T.batch_seed):
        assert "flag" not in inspect.signature(f).parameters                              # flag cannot influence them


def test_masks_identical_across_calls_and_models(prep):
    gf = T.make_gap_factory(prep)
    a = T.prepare_epoch(prep, "mnar30", gf, "m", 0, 5); b = T.prepare_epoch(prep, "mnar30", T.make_gap_factory(prep), "m", 0, 5)
    assert T.digest(a["m_true"]) == T.digest(b["m_true"]) and np.array_equal(a["x_in"], b["x_in"])
    assert T.digest(a["m_true"]) != T.digest(T.prepare_epoch(prep, "mnar30", gf, "m", 0, 6)["m_true"])
    assert T.digest(a["m_true"]) != T.digest(T.prepare_epoch(prep, "mnar30", gf, "m", 1, 5)["m_true"])


def test_no_dependence_on_validation_or_test_rows(prep):
    gf = T.make_gap_factory(prep)
    a = T.prepare_epoch(prep, "mnar30", gf, "m", 0, 0, hide_rate=0.2)
    prep2 = dict(prep, Zval=prep["Zval"] * 9, Zte=prep["Zte"] * 9, Mn_val=prep["Mn_val"] * 0, Mn_te=prep["Mn_te"] * 0)
    b = T.prepare_epoch(prep2, "mnar30", T.make_gap_factory(prep2), "m", 0, 0, hide_rate=0.2)
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_extra_hiding_series_level(prep):
    gf = T.make_gap_factory(prep)
    E = T.prepare_epoch(prep, "mcar30", gf, "m", 0, 0, hide_rate=0.2, gamma=1.0)
    m, u = E["m_true"], E["u"]
    assert ((u == 1) <= (m == 1)).all() and abs(u.sum() / m.sum() - 0.2) < 0.01        # only observed entries, ~20%
    assert np.array_equal(E["m_in"], m * (1 - u))
    assert np.array_equal(E["x_in"], fill.causal_ffill(prep["Zfit"], E["m_in"], prep["init"]))   # refill = the same causal fill
    assert np.array_equal(E["weight"], m * (1 + u))                                     # visible 1, hidden 2, missing 0
    assert (E["weight"][m == 0] == 0).all() and set(np.unique(E["weight"])) <= {0.0, 1.0, 2.0}
    assert np.array_equal(E["x_in"][E["m_in"] > 0], prep["Zfit"][E["m_in"] > 0])        # visible entries keep their true values
    assert np.array_equal(T.prepare_epoch(prep, "mcar30", gf, "m", 0, 0, hide_rate=0.2)["u"], u)   # reproducible


def test_unknown_scheme_is_value_error_and_mixture_is_not_implemented(prep):
    gf = T.make_gap_factory(prep)
    for bad in ("actual", "allobs", "bogus", "mcar50"):
        with pytest.raises(ValueError):
            T.draw_series_mask(bad, gf, prep["Zfit"], prep["Mn_fit"], np.random.default_rng(0))
        with pytest.raises(ValueError):
            T.check_scheme(bad)
    with pytest.raises(NotImplementedError):
        T.draw_series_mask("mixture", gf, prep["Zfit"], prep["Mn_fit"], np.random.default_rng(0))
    with pytest.raises(NotImplementedError):
        T.check_scheme("mixture")
    assert not issubclass(NotImplementedError, ValueError)            # the two cases are distinguishable
    for ok in T.SERIES_SCHEMES:
        T.check_scheme(ok)
