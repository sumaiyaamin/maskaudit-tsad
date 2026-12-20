import numpy as np
import pytest

torch = pytest.importorskip("torch")

from maskaudit.h2 import pipeline as P  # noqa: E402
from maskaudit.h2.train import make_err_fn, train_model  # noqa: E402
from test_h2_pipeline import synth  # noqa: E402


@pytest.mark.parametrize("name,scheme,flag", [("lstm_ae", "mnar30", "actual"), ("scca_ad", "mixture", "allobs")])
def test_train_and_evaluate_end_to_end_small(name, scheme, flag):
    tr, te, y = synth(); prep = P.prepare_machine(tr, te, window=50)
    model, info = train_model(name, flag, scheme, prep, "machine-x", 0, cfg=dict(epochs=2, window=50, stride=20), device="cpu",
                              log=lambda *_: None)
    assert len(info["loss"]) == 2 and all(np.isfinite(info["loss"]))
    rows = P.evaluate_model(make_err_fn(model), prep, scheme, flag, name, "machine-x", 0, y=y, L=50, val_stride=10, batch=64)
    assert len(rows) == 112 and all(r["finite"] for r in rows) and all(0 <= r["pr_auc"] <= 1 for r in rows)


def test_training_is_reproducible_and_uses_fit_rows_only():
    tr, te, y = synth(); prep = P.prepare_machine(tr, te, window=50)
    cfg = dict(epochs=1, window=50, stride=20)
    a = train_model("lstm_ae", "mixture", "actual", prep, "m", 0, cfg, "cpu", lambda *_: None)[1]["loss"]
    b = train_model("lstm_ae", "mixture", "actual", prep, "m", 0, cfg, "cpu", lambda *_: None)[1]["loss"]
    assert a == b
    prep2 = dict(prep, Zval=prep["Zval"] * 9, Zte=prep["Zte"] * 9)       # changing val/test rows must not change training
    c = train_model("lstm_ae", "mixture", "actual", prep2, "m", 0, cfg, "cpu", lambda *_: None)[1]["loss"]
    assert a == c
