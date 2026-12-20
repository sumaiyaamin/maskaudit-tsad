import numpy as np
import pytest

torch = pytest.importorskip("torch")

from maskaudit.h2 import pipeline as P  # noqa: E402
from maskaudit.h2.train import make_err_fn, train_model  # noqa: E402
from test_h2_pipeline import synth  # noqa: E402


@pytest.mark.parametrize("name,scheme,flag", [("lstm_ae", "mnar30", "actual"), ("scca_ad", "mixture", "allobs")])
def test_train_and_evaluate_end_to_end_small(name, scheme, flag):
    tr, te, y = synth(); prep = P.prepare_machine(tr, te, window=50)
    model, info = train_model(name, prep, "machine-x", 0, scheme=scheme, flag=flag,
                              cfg=dict(epochs=2, window=50, context=50, stride=20), device="cpu", log=lambda *_: None)
    assert len(info["loss"]) == 2 and all(np.isfinite(info["loss"]))
    rows = P.evaluate_model(make_err_fn(model), prep, scheme, flag, name, "machine-x", 0, y=y, L=50, val_stride=10, batch=64)
    assert len(rows) == 112 and all(r["finite"] for r in rows) and all(0 <= r["pr_auc"] <= 1 for r in rows)


CFG = dict(epochs=1, window=50, context=50, stride=20)


def _train(prep, **kw):
    return train_model("lstm_ae", prep, "m", 0, cfg=CFG, device="cpu", log=lambda *_: None, **kw)


def test_scheme_and_flag_cannot_be_swapped_regression():
    """Regression: train_model("lstm_ae", "mixture", "actual", ...) once passed the scheme as the model flag."""
    tr, te, y = synth(); prep = P.prepare_machine(tr, te, window=50)
    with pytest.raises(TypeError):                         # positional scheme/flag is no longer possible
        train_model("lstm_ae", prep, "m", 0, "mixture", "actual")
    model, _ = _train(prep, scheme="mixture", flag="actual")      # the exact call from the failing test, now by keyword
    assert model.flag == "actual"
    model2, _ = _train(prep, scheme="clean", flag="allobs")
    assert model2.flag == "allobs"
    with pytest.raises(ValueError):                         # a scheme name given as the flag is rejected by the model
        _train(prep, scheme="actual", flag="mixture")


def test_training_is_reproducible_and_uses_fit_rows_only():
    tr, te, y = synth(); prep = P.prepare_machine(tr, te, window=50)
    a = _train(prep, scheme="mixture", flag="actual")[1]["loss"]
    b = _train(prep, scheme="mixture", flag="actual")[1]["loss"]
    assert a == b
    prep2 = dict(prep, Zval=prep["Zval"] * 9, Zte=prep["Zte"] * 9)       # changing val/test rows must not change training
    assert a == _train(prep2, scheme="mixture", flag="actual")[1]["loss"]


def test_context_steps_are_not_scored_or_hidden():
    from maskaudit.h2.models import SCCAAD, LSTMAE
    torch.manual_seed(0); B, C, L, D = 3, 10, 20, 4
    x = torch.randn(B, C + L, D); m = (torch.rand(B, C + L, D) > 0.3).float()
    for model in (SCCAAD(D, channels=16, heads=2, dilations=(1, 2)), LSTMAE(D, hidden=8, latent=4)):
        l1 = model.training_loss(x, m, torch.Generator().manual_seed(1), context=C)
        assert torch.isfinite(l1)
    scca = SCCAAD(D, channels=16, heads=2, dilations=(1, 2), hide_rate=0.5)
    _, _, u = scca.hide_extra(x, m, torch.Generator().manual_seed(0), protect=C)
    assert u[:, :C].abs().sum() == 0 and u[:, C:].sum() > 0
