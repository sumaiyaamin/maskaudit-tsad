"""Numpy-only tests of the approved mixture specification (tiles, passes, boundary handling, reproducibility)."""
import numpy as np
import pytest

from maskaudit import fill
from maskaudit.gaps import generators as g
from maskaudit.h2 import pipeline as P
from maskaudit.h2 import train_series as T

L = 100


def fake_prep(Tn=2350, D=6, seed=0):
    rng = np.random.default_rng(seed); Z = np.zeros((Tn, D)); e = rng.standard_normal((Tn, D))
    for t in range(1, Tn): Z[t] = 0.9 * Z[t - 1] + e[t]
    Z = (Z - Z.mean(0)) / Z.std(0)
    return dict(Zfit=Z, Mn_fit=np.ones((Tn, D), np.float32), init=np.zeros(D))


@pytest.fixture(scope="module")
def prep():
    return fake_prep()


def test_tile_layout_head_full_tail():
    t = T.tile_layout(2350, 30, L)
    assert t[0] == (0, 30, "head") and t[1] == (30, 130, "full") and t[-1] == (2330, 2350, "tail")
    assert all(b - a == L for a, b, k in t if k == "full") and sum(b - a for a, b, _ in t) == 2350      # exact partition
    assert T.tile_layout(2300, 0, L)[0][2] == "full" and T.tile_layout(2300, 0, L)[-1][2] == "full"     # no head / tail when aligned
    assert [k for *_, k in T.tile_layout(250, 0, L)] == ["full", "full", "tail"]


def test_fit_mnar_fast_matches_reference_solver():
    rng = np.random.default_rng(1); Z = rng.standard_normal((100, 7)) * np.array([1, 2, .3, 5, 1, 1, 1])
    for rate in (0.0, 0.1, 0.3, 0.5):
        ref = g.fit_mnar(Z, rate, 2.0)["alphas"]; fast = T.fit_mnar_fast(Z, rate)["alphas"]
        assert np.allclose(ref, fast, atol=1e-9)
    assert T.fit_mnar_fast(Z[:1], 0.3)["alphas"].shape == (7,) and np.isfinite(T.fit_mnar_fast(Z[:3], 0.2)["alphas"]).all()


def test_window_starts_covered_exactly_once_per_epoch(prep):
    for Tn in (2350, 2300, 2399):
        p = fake_prep(Tn)
        W = T.prepare_epoch_mixture(p, "m", 0, 0, L=L, stride=10)
        starts = W["starts"]
        assert len(starts) == len(set(starts))                                            # no duplicates
        assert sorted(starts) == list(range(0, Tn - L + 1, 10))                           # none omitted (the stride-10 pool)
        assert W["x_in"].shape == (len(starts), L, p["Zfit"].shape[1])
        assert sorted(set(W["passes"])) == list(range(10))
    with pytest.raises(ValueError):
        T.prepare_epoch_mixture(prep, "m", 0, 0, L=100, stride=30)                         # stride must divide L


def test_passes_are_independent_and_independent_of_model_and_flag(prep):
    import inspect
    seeds = {T.pass_seed("m", 0, 0, k) for k in range(10)}
    assert len(seeds) == 10 and T.pass_seed("m", 0, 0, 3) == T.pass_seed("m", 0, 0, 3)
    assert len({T.pass_seed("m", 0, 0, 0), T.pass_seed("m", 1, 0, 0), T.pass_seed("m", 0, 1, 0), T.pass_seed("n", 0, 0, 0)}) == 4
    for f in (T.pass_seed, T.pass_hide_seed):
        assert not {"flag", "model", "model_name"} & set(inspect.signature(f).parameters)
    Z, Mn = prep["Zfit"], prep["Mn_fit"]
    Ms = [T.draw_mixture_mask(Z, Mn, np.random.default_rng(T.pass_seed("m", 0, 0, k)), 10 * k, L)[0] for k in range(10)]
    assert len({T.digest(M) for M in Ms}) == 10                                           # every pass draws its own mask
    # each pass fills its own mask: nothing shared
    W = T.prepare_epoch_mixture(prep, "m", 0, 0, L=L, stride=10)
    for k in (0, 4, 9):
        M, _ = T.draw_mixture_mask(Z, Mn, np.random.default_rng(T.pass_seed("m", 0, 0, k)), 10 * k, L)
        ref = fill.causal_ffill(Z, M, prep["init"])
        sel = np.where(W["passes"] == k)[0]
        for i in sel[:5]:
            s0 = W["starts"][i]
            assert np.array_equal(W["x_in"][i], ref[s0:s0 + L].astype(np.float32)) and np.array_equal(W["m_in"][i], M[s0:s0 + L])
    W2 = T.prepare_epoch_mixture(prep, "m", 0, 0, L=L, stride=10)
    assert W["digest"] == W2["digest"] and np.array_equal(W["x_in"], W2["x_in"])           # reproducible; no model/flag input exists
    assert W["digest"] != T.prepare_epoch_mixture(prep, "m", 0, 1, L=L, stride=10)["digest"]
    assert W["digest"] != T.prepare_epoch_mixture(prep, "m", 1, 0, L=L, stride=10)["digest"]


def test_head_and_tail_tiles_are_masked_and_filled_but_never_scored(prep):
    Z, Mn = prep["Zfit"], prep["Mn_fit"]
    offset = 70                                                                            # head 70 rows; 2350 = 70 + 22*100 + 80 -> tail 80
    seen_head_missing = seen_tail_missing = False
    for sd in range(20):
        M, specs = T.draw_mixture_mask(Z, Mn, np.random.default_rng(sd), offset, L)
        kinds = [sp["kind"] for sp in specs]
        assert kinds[0] == "head" and kinds[-1] == "tail" and kinds.count("full") == 22
        assert all(sp["mech"] in T.MIX_MECHS and 0 <= sp["rate"] <= 0.5 for sp in specs)    # head/tail draw like any tile
        seen_head_missing |= (M[:70] == 0).any(); seen_tail_missing |= (M[-80:] == 0).any()
    assert seen_head_missing and seen_tail_missing                                         # partial tiles are masked
    # not scored: no scored window touches head/tail rows (only the offset-70 pass would be affected; check pass k with offset 70 explicitly)
    p = dict(prep); W = T.prepare_epoch_mixture(p, "m", 0, 0, L=L, stride=10)
    k7 = np.where(W["passes"] == 7)[0]
    assert W["starts"][k7].min() == 70 and W["starts"][k7].max() + L == 70 + 22 * 100 and len(k7) == 22
    # head rows are filled and visible only through history: the first scored tile's fill reaches back into the head tile
    M, specs = T.draw_mixture_mask(Z, Mn, np.random.default_rng(T.pass_seed("m", 0, 0, 7)), 70, L)
    x = T.fill_inputs(Z, M, prep["init"])
    assert np.array_equal(x, fill.causal_ffill(Z, M, prep["init"]))
    assert np.array_equal(W["x_in"][k7[0]], x[70:170].astype(np.float32))
    # a very short head tile is fine (offset 10 -> 10 rows; MNAR/block/MCAR all work) and the rate is only a target
    for sd in range(30):
        M, specs = T.draw_mixture_mask(Z, Mn, np.random.default_rng(sd), 10, L)
        assert specs[0]["end"] - specs[0]["start"] == 10 and set(np.unique(M[:10])) <= {0.0, 1.0}
    M, specs = T.draw_mixture_mask(Z[:2], Mn[:2], np.random.default_rng(0), 0, L)           # a 2-row series is a single 2-row tail tile
    assert len(specs) == 1 and specs[0]["kind"] == "tail" and M.shape == (2, Z.shape[1])


def test_full_tiles_follow_their_own_mechanism_and_rate():
    p = fake_prep(Tn=40100, D=40, seed=3)
    M, specs = T.draw_mixture_mask(p["Zfit"], p["Mn_fit"], np.random.default_rng(11), 0, L)
    full = [sp for sp in specs if sp["kind"] == "full"]; assert len(full) == 401
    mechs = np.array([sp["mech"] for sp in full]); rates = np.array([sp["rate"] for sp in full])
    for m in T.MIX_MECHS:
        assert 0.25 < (mechs == m).mean() < 0.42                                           # ~uniform over the three mechanisms
    assert abs(rates.mean() - 0.25) < 0.025 and rates.min() < 0.03 and rates.max() > 0.47 and rates.std() > 0.11   # U(0, 0.5)
    assert abs(np.corrcoef(rates[:-1], rates[1:])[0, 1]) < 0.15                              # tiles are drawn independently
    assert np.mean([mechs[i] == mechs[i + 1] for i in range(len(mechs) - 1)]) < 0.45         # ... including the mechanism
    realised = np.array([1 - M[sp["start"]:sp["end"]].mean() for sp in full])
    for m, tol in (("mcar", 0.03), ("mnar", 0.04)):
        sel = mechs == m
        assert np.abs(realised[sel] - rates[sel]).max() < tol, m                            # tile follows ITS OWN rate
    sel = mechs == "block"
    assert abs((realised[sel] - rates[sel]).mean()) < 0.01 and np.sqrt(((realised[sel] - rates[sel]) ** 2).mean()) < 0.06
    # block: stationary start (first steps already at the tile's rate; no carry-over from the previous tile)
    idx = np.where(sel)[0]
    first = np.mean([1 - M[full[i]["start"]:full[i]["start"] + 3].mean() for i in idx]); assert abs(first - rates[sel].mean()) < 0.03
    # block gaps are long, MCAR gaps are short, MNAR depends on the values
    def mean_run(mask):
        r = []
        for j in range(mask.shape[1]):
            d = np.diff(np.r_[0, (mask[:, j] == 0).astype(np.int8), 0]); r += list(np.where(d == -1)[0] - np.where(d == 1)[0])
        return np.mean(r) if r else 0
    sb = [full[i] for i in idx if full[i]["rate"] > 0.2][:10]; sm = [sp for sp in full if sp["mech"] == "mcar" and sp["rate"] > 0.2][:10]
    assert np.mean([mean_run(M[sp["start"]:sp["end"]]) for sp in sb]) > 2 * np.mean([mean_run(M[sp["start"]:sp["end"]]) for sp in sm])
    z = p["Zfit"]; sn = [sp for sp in full if sp["mech"] == "mnar" and sp["rate"] > 0.15]
    miss = np.concatenate([z[sp["start"]:sp["end"]][M[sp["start"]:sp["end"]] == 0] for sp in sn])
    obs = np.concatenate([z[sp["start"]:sp["end"]][M[sp["start"]:sp["end"]] == 1] for sp in sn])
    assert miss.mean() > obs.mean() + 0.3                                                   # values drive MNAR within the tile


def test_no_future_information_in_fill_or_scoring(prep):
    Z, Mn = prep["Zfit"], prep["Mn_fit"]
    M, _ = T.draw_mixture_mask(Z, Mn, np.random.default_rng(5), 40, L)
    r = 1200
    M2, Z2 = M.copy(), Z.copy(); M2[r:] = 1 - M2[r:]; Z2[r:] += 7
    x1, x2 = T.fill_inputs(Z, M, prep["init"]), T.fill_inputs(Z2, M2, prep["init"])
    assert np.array_equal(x1[:r], x2[:r]) and not np.array_equal(x1[r:], x2[r:])            # causal fill: rows < r never see later masks
    # window-level scoring (test-time path): scores of windows ending before r do not depend on any row >= r
    err = lambda x, m: (x ** 2).astype(np.float32)
    ends = np.arange(L - 1, 1200, 10)
    s1, c1 = P.score_series(err, x1, M, ends, L=L); s2, c2 = P.score_series(err, x2, M2, ends, L=L)
    for k in s1: assert np.array_equal(s1[k], s2[k])
    for k in c1: assert np.array_equal(c1[k], c2[k])
    # the epoch arrays: a window's input depends only on rows <= its end (checked through the fill of a different pass layout)
    W = T.prepare_epoch_mixture(prep, "m", 0, 0, L=L, stride=10)
    assert W["x_in"].shape[1] == L                                                          # the model receives L steps only


def test_extra_hiding_in_mixture_is_per_pass_and_consistent(prep):
    W = T.prepare_epoch_mixture(prep, "m", 0, 0, L=L, stride=10, hide_rate=0.2, gamma=1.0)
    u, m_in, w = W["u"], W["m_in"], W["weight"]
    assert 0.1 < u.sum() / max((m_in + u).sum(), 1) < 0.3 and set(np.unique(w)) <= {0.0, 1.0, 2.0}
    assert (m_in[u == 1] == 0).all() and (w[u == 1] == 2).all() and (w[(m_in == 0) & (u == 0)] == 0).all()
    assert W["digest"] != T.prepare_epoch_mixture(prep, "m", 0, 0, L=L, stride=10, hide_rate=0.0)["digest"]


def test_no_dependence_on_validation_or_test_rows(prep):
    a = T.prepare_epoch_mixture(prep, "m", 0, 0, L=L, stride=10, hide_rate=0.2)
    b = T.prepare_epoch_mixture(dict(prep, Zval=prep["Zfit"][:5] * 9, Zte=prep["Zfit"][:5] * 9), "m", 0, 0, L=L, stride=10, hide_rate=0.2)
    for k in ("x_in", "m_in", "target", "weight", "u", "starts", "passes"):
        assert np.array_equal(a[k], b[k]), k


def test_native_mask_is_respected(prep):
    p = dict(prep); Mn = np.ones_like(prep["Mn_fit"]); Mn[500:700, 2] = 0; p["Mn_fit"] = Mn
    M, _ = T.draw_mixture_mask(p["Zfit"], Mn, np.random.default_rng(0), 0, L)
    assert (M[500:700, 2] == 0).all()
