import numpy as np
import pytest

torch = pytest.importorskip("torch")

from maskaudit.fill import time_since_last_seen as np_tsl  # noqa: E402
from maskaudit.h2.models import (SCCAAD, LSTMAE, causal_refill, count_parameters, make_model,  # noqa: E402
                                 masked_recon_loss, time_since_last_seen_window)

B, L, D = 4, 24, 6
MODELS = ["lstm_ae", "scca_ad"]


def batch(seed=0, rate=0.3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, L, D, generator=g)
    m = (torch.rand(B, L, D, generator=g) >= rate).float()
    return x, m


def small(name, flag="actual", **kw):
    torch.manual_seed(0)
    if name == "scca_ad":
        kw = {"channels": 16, "heads": 2, "dilations": (1, 2, 4), **kw}
    else:
        kw = {"hidden": 16, "latent": 8, **kw}
    return make_model(name, D, flag=flag, **kw)


# ---------- helpers ----------
def test_tsl_matches_numpy_reference_within_window():
    x, m = batch()
    got = time_since_last_seen_window(m).numpy()
    for b in range(B):
        ref = np_tsl(m[b].numpy())              # counts from 0 at window start; leading gaps = t + 1 in torch version
        last = -np.ones(D)
        exp = np.zeros((L, D))
        for t in range(L):
            last = np.where(m[b, t].numpy() > 0, t, last)
            exp[t] = (t - last) / L
        np.testing.assert_allclose(got[b], exp, atol=1e-6)
        assert (got[b][m[b].numpy() > 0] == 0).all()
        # where an observation exists earlier in the window, it agrees with the numpy series-level counter
        has_prev = np.cumsum(m[b].numpy(), axis=0) > 0
        np.testing.assert_allclose((got[b] * L)[has_prev], ref[has_prev], atol=1e-5)


def test_tsl_window_boundary_documented_behaviour():
    m = torch.ones(1, L, 2); m[0, :, 0] = 0; m[0, 5:, 1] = 0           # ch0 never observed; ch1 observed only at steps 0..4
    tsl = time_since_last_seen_window(m)[0]
    t = torch.arange(L).float()
    assert torch.allclose(tsl[:, 0], (t + 1) / L)                       # no observation in window: (t+1)/L, reaches 1.0 at the end
    assert tsl[-1, 0].item() == 1.0
    assert (tsl[:5, 1] == 0).all() and torch.allclose(tsl[5:, 1], (t[5:] - 4) / L)
    assert tsl.min() >= 0 and tsl.max() <= 1.0


def test_causal_refill_is_causal_and_keeps_observed():
    x, m = batch(1)
    y = causal_refill(x, m)
    assert torch.equal(y[m > 0], x[m > 0])
    x2 = x.clone(); x2[:, -1] += 100.0                    # changing the last step must not alter earlier outputs
    assert torch.equal(causal_refill(x2, m)[:, :-1], y[:, :-1])
    # missing entry takes the last observed value; no earlier observation -> 0
    xx = torch.tensor([[[5.0], [9.0], [9.0]]]); mm = torch.tensor([[[1.0], [0.0], [0.0]]])
    assert causal_refill(xx, mm).flatten().tolist() == [5.0, 5.0, 5.0]
    mm0 = torch.zeros(1, 3, 1)
    assert causal_refill(xx, mm0).abs().sum() == 0


def test_masked_loss_weights_and_empty_window():
    r, t = torch.ones(1, 2, 2), torch.zeros(1, 2, 2)
    assert torch.isclose(masked_recon_loss(r, t, torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])), torch.tensor(1.0))
    r.requires_grad_(True)
    loss = masked_recon_loss(r, t, torch.zeros(1, 2, 2))
    loss.backward()
    assert loss.item() == 0.0 and torch.isfinite(r.grad).all() and r.grad.abs().sum() == 0


# ---------- shapes, forward, gradients ----------
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("flag", ["actual", "allobs"])
def test_shapes_finite_and_loss(name, flag):
    model = small(name, flag); x, m = batch()
    y = model(x, m)
    assert y.shape == (B, L, D) and torch.isfinite(y).all()
    assert model.squared_error(x, m).shape == (B, L, D)
    loss = model.training_loss(x, m, torch.Generator().manual_seed(0))
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0
    assert count_parameters(model) > 0


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("flag", ["actual", "allobs"])
def test_gradient_flow(name, flag):
    model = small(name, flag); x, m = batch()
    model.training_loss(x, m, torch.Generator().manual_seed(0)).backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
    nonzero = sum(float(g.abs().sum()) > 0 for g in grads.values())
    assert nonzero >= 0.9 * len(grads), {n: float(g.abs().sum()) for n, g in grads.items()}
    first = {"lstm_ae": "encoder.weight_ih_l0", "scca_ad": "inp.weight"}[name]
    assert float(grads[first].abs().sum()) > 0          # gradient reaches the input layer


def test_overfit_tiny_batch_loss_decreases():
    for name in MODELS:
        model = small(name); _, m = batch(3, 0.2)
        tt = torch.linspace(0, 6.28, L).view(1, L, 1)
        x = torch.sin(tt + torch.arange(D).view(1, 1, D) * 0.5).expand(B, L, D).contiguous()   # smooth, learnable
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        gen = torch.Generator().manual_seed(0)
        l0 = None
        for _ in range(60):
            opt.zero_grad(); loss = model.training_loss(x, m, gen); loss.backward(); opt.step()
            l0 = l0 if l0 is not None else loss.item()
        assert loss.item() < 0.8 * l0, (name, l0, loss.item())


# ---------- mask-flag behaviour ----------
@pytest.mark.parametrize("name", MODELS)
def test_allobs_output_is_independent_of_the_mask(name):
    model = small(name, "allobs").eval(); x, _ = batch()
    m1 = torch.ones(B, L, D); m2 = batch(5, 0.5)[1]
    with torch.no_grad():
        assert torch.equal(model(x, m1), model(x, m2))          # same filled values, different true masks -> same output
    v, mm, tsl = model.model_inputs(x, m2)
    assert torch.equal(mm, torch.ones_like(m2)) and tsl.abs().sum() == 0 and torch.equal(v, x)


@pytest.mark.parametrize("name", MODELS)
def test_actual_output_depends_on_the_mask(name):
    model = small(name, "actual").eval(); x, _ = batch()
    m1 = torch.ones(B, L, D); m2 = batch(5, 0.5)[1]
    with torch.no_grad():
        assert not torch.allclose(model(x, m1), model(x, m2))
    v, mm, tsl = model.model_inputs(x, m2)
    assert torch.equal(mm, m2) and tsl.abs().sum() > 0


@pytest.mark.parametrize("name", MODELS)
def test_flags_share_architecture_and_state_dict(name):
    a, b = small(name, "actual"), small(name, "allobs")
    assert count_parameters(a) == count_parameters(b)
    assert list(a.state_dict()) == list(b.state_dict())
    b.load_state_dict(a.state_dict())
    x, m = batch()
    with torch.no_grad():                                     # with no gaps both flags see the same inputs except tsl=0 == tsl=0
        ones = torch.ones(B, L, D)
        assert torch.allclose(a.eval()(x, ones), b.eval()(x, ones), atol=1e-6)


@pytest.mark.parametrize("name", MODELS)
def test_loss_uses_true_mask_under_both_flags(name):
    # the flag changes what the model sees, never which entries are scored: values at missing entries are irrelevant
    for flag in ("actual", "allobs"):
        model = small(name, flag, **({"use_hiding": False} if name == "scca_ad" else {})).eval()
        x, m = batch()
        x2 = x.clone(); x2[m == 0] = 1e3                       # change only the entries the loss ignores in the TARGET
        with torch.no_grad():
            r = model(x, m)
        t1 = masked_recon_loss(r, x, m); t2 = masked_recon_loss(r, x2, m)
        assert torch.isclose(t1, t2)


# ---------- SCCA-AD specifics ----------
def test_attention_bias_values_and_flag():
    model = small("scca_ad", "actual", bias_lambda=1.0, eps=1e-2)
    m = torch.ones(2, L, D); m[0, :, 0] = 0; m[0, : L // 2, 1] = 0
    bias = model.attention_bias(m)
    assert bias.shape == (2, L, D) and torch.isfinite(bias).all()
    e = 1e-2
    assert torch.allclose(bias[0, :, 0], torch.full((L,), float(np.log(e))), atol=1e-5)      # never observed
    t = torch.arange(1, L + 1).float()
    r1 = torch.where(torch.arange(L) < L // 2, torch.zeros(L), (torch.arange(L) - L // 2 + 1).float()) / t
    assert torch.allclose(bias[0, :, 1], torch.log(r1 + e), atol=1e-5)                       # cumulative share, channel-specific
    assert torch.allclose(bias[1], torch.full((L, D), float(np.log(1 + e))), atol=1e-5)
    assert (bias[0, -1, 0] < bias[0, -1, 1]) and (bias[0, -1, 1] < bias[0, -1, 2])
    assert small("scca_ad", "allobs").attention_bias(m).abs().sum() == 0                       # exactly zero under allobs
    assert small("scca_ad", "actual", use_bias=False).attention_bias(m).abs().sum() == 0


def test_attention_bias_uses_no_future_mask():
    model = small("scca_ad", "actual")
    m = (torch.rand(3, L, D, generator=torch.Generator().manual_seed(2)) > 0.4).float()
    k = L // 2
    m2 = m.clone(); m2[:, k:] = 1.0 - m2[:, k:]
    assert torch.equal(model.attention_bias(m)[:, :k], model.attention_bias(m2)[:, :k])
    assert not torch.equal(model.attention_bias(m)[:, k:], model.attention_bias(m2)[:, k:])


def test_attention_bias_lowers_attention_to_sparse_channels():
    model = small("scca_ad", "actual", bias_lambda=2.0).eval(); x, _ = batch()
    for p in (model.q, model.k):                                   # zero content logits -> attention is the bias only
        torch.nn.init.zeros_(p.weight)
    torch.nn.init.zeros_(model.q.bias)
    m = torch.ones(1, L, D); m[0, :, 0] = 0
    captured = {}
    orig = torch.softmax
    def spy(t, dim=-1, **kw):
        out = orig(t, dim=dim, **kw)
        captured["a"] = out
        return out
    torch.softmax = spy
    try:
        with torch.no_grad():
            model(x[:1], m)
    finally:
        torch.softmax = orig
    a = captured["a"]                                              # (B, L, Dq, Dk, H)
    assert torch.allclose(a.sum(dim=3), torch.ones_like(a.sum(dim=3)), atol=1e-5)
    assert (a[..., 0, :] < a[..., 1, :]).all()                     # sparse channel 0 gets less weight than channel 1


@pytest.mark.parametrize("flag", ["actual", "allobs"])
def test_numerically_stable_with_degenerate_masks(flag):
    model = small("scca_ad", flag, eps=1e-6, bias_lambda=5.0); x, _ = batch()
    for m in (torch.zeros(B, L, D), torch.ones(B, L, D)):
        y = model(x, m)
        assert torch.isfinite(y).all()
        loss = model.training_loss(x, m, torch.Generator().manual_seed(0))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    big = model(x * 1e3, torch.ones(B, L, D)); assert torch.isfinite(big).all()


def test_lstm_stable_with_degenerate_masks():
    for flag in ("actual", "allobs"):
        model = small("lstm_ae", flag); x, _ = batch()
        for m in (torch.zeros(B, L, D), torch.ones(B, L, D)):
            loss = model.training_loss(x, m)
            assert torch.isfinite(loss); loss.backward()


@pytest.mark.parametrize("flag", ["actual", "allobs"])
@pytest.mark.parametrize("k", [1, L // 2, L - 1])
def test_scca_full_model_is_causal_in_values_and_mask(flag, k):
    """Change BOTH values and mask from step k on (attention bias, tsl, CNN, attention, head all included):
    outputs before step k must be bit-for-bit unchanged."""
    model = small("scca_ad", flag).eval(); x, m = batch(11, 0.4)
    x2, m2 = x.clone(), m.clone()
    x2[:, k:] += 10.0; m2[:, k:] = 1.0 - m2[:, k:]
    with torch.no_grad():
        a, b = model(x, m), model(x2, m2)
    assert torch.allclose(a[:, :k], b[:, :k], atol=1e-6, rtol=0)
    if flag == "actual":
        assert not torch.allclose(a[:, k:], b[:, k:])             # the change is visible at/after k (test can fail)


def test_causality_test_detects_a_leak():
    """Sanity: a window-level share (the earlier design) would FAIL the causality check above."""
    model = small("scca_ad", "actual").eval(); x, m = batch(11, 0.4)
    orig = model.attention_bias
    def leaky(mm):
        share = mm.float().mean(dim=1, keepdim=True).expand_as(mm)
        return model.bias_lambda * torch.log(share + model.eps)
    model.attention_bias = leaky
    m2 = m.clone(); m2[:, -5:] = 1.0 - m2[:, -5:]
    with torch.no_grad():
        assert not torch.allclose(model(x, m)[:, :-5], model(x, m2)[:, :-5], atol=1e-6)
    model.attention_bias = orig


def test_lstm_ae_is_window_level_not_causal():
    model = small("lstm_ae", "actual").eval(); x, m = batch(); x2 = x.clone(); x2[:, -3:] += 10.0
    with torch.no_grad():
        assert not torch.allclose(model(x, m)[:, :-3], model(x2, m)[:, :-3])   # documented: whole-window bottleneck


def test_extra_hiding_properties():
    model = small("scca_ad", "actual", hide_rate=0.2, gamma=1.0)
    x = torch.randn(64, 50, D); m = (torch.rand(64, 50, D) > 0.3).float()
    xi, mi, u = model.hide_extra(x, m, torch.Generator().manual_seed(0))
    assert ((u == 1) <= (m == 1)).all()                              # hides only observed entries
    assert torch.equal(mi, m * (1 - u))
    frac = u.sum() / m.sum()
    assert 0.17 < frac.item() < 0.23
    assert torch.equal(xi[mi > 0], x[mi > 0])
    g1 = model.hide_extra(x, m, torch.Generator().manual_seed(7))[2]
    g2 = model.hide_extra(x, m, torch.Generator().manual_seed(7))[2]
    assert torch.equal(g1, g2)                                       # reproducible
    off = small("scca_ad", "actual", use_hiding=False)
    assert off.hide_extra(x, m)[2].abs().sum() == 0


def test_hidden_entries_are_upweighted_in_the_loss():
    model = small("scca_ad", "actual", gamma=1.0).eval()
    x, m = batch()
    gen = torch.Generator().manual_seed(0)
    xi, mi, u = model.hide_extra(x, m, torch.Generator().manual_seed(0))
    with torch.no_grad():
        recon = model(xi, mi)
        expected = masked_recon_loss(recon, x, m * (1 + 1.0 * u))
        got = model.training_loss(x, m, gen)
    assert torch.isclose(expected, got, atol=1e-6)


def test_make_model_and_invalid_args():
    assert isinstance(make_model("lstm_ae", D), LSTMAE) and isinstance(make_model("scca_ad", D), SCCAAD)
    with pytest.raises(ValueError):
        make_model("nope", D)
    with pytest.raises(ValueError):
        LSTMAE(D, flag="bogus")
    with pytest.raises(ValueError):
        SCCAAD(D, channels=15, heads=4)


def test_real_width_forward_smoke():
    # SMD-like size: 38 channels, window 100, default configuration
    torch.manual_seed(0)
    model = SCCAAD(38).eval(); x = torch.randn(2, 100, 38); m = (torch.rand(2, 100, 38) > 0.5).float()
    with torch.no_grad():
        assert model(x, m).shape == (2, 100, 38)
    assert LSTMAE(38).eval()(x, m).shape == (2, 100, 38)


def test_scca_extra_hiding_is_invisible_to_allobs_and_visible_to_actual():
    """PROTOCOL_H2 section 4: under allobs the model is mask-blind even for artificially hidden entries (it sees only the refilled values);
    under actual it sees m_in = 0 there. Hidden entries are upweighted in the loss through u, which is a loss weight, never a model input."""
    x, m = batch(); gen = torch.Generator().manual_seed(3)
    for flag, blind in (("allobs", True), ("actual", False)):
        model = small("scca_ad", flag, hide_rate=0.2).eval()
        x_in, m_in, u = model.hide_extra(x, m, gen)
        assert u.sum() > 0 and (m_in[u > 0] == 0).all() and (m[u > 0] == 1).all()          # hidden entries were observed
        w = m * (1 + model.gamma * u); tgt = x
        with torch.no_grad():
            a = model(x_in, m_in); b = model(x_in, m)                                       # same values, mask with / without the hiding
        assert torch.equal(a, b) == blind
        if blind:
            v, mm, tsl = model.model_inputs(x_in, m_in)
            assert (mm == 1).all() and (tsl == 0).all() and torch.equal(v, x_in)
            assert torch.equal(model.loss_prepared(x_in, m_in, tgt, w), model.loss_prepared(x_in, m, tgt, w))
        assert (w[u > 0] == 1 + model.gamma).all() and (w[(u == 0) & (m > 0)] == 1).all()
