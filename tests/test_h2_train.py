import numpy as np
import pytest

torch = pytest.importorskip("torch")

from maskaudit.h2 import pipeline as P  # noqa: E402
from maskaudit.h2.train import make_err_fn, train_model  # noqa: E402
from test_h2_pipeline import synth  # noqa: E402

CFG = dict(epochs=2, window=50, stride=20)


def _train(name, prep, scheme, flag, seed=0, cfg=CFG, machine="m"):
    return train_model(name, prep, machine, seed, scheme=scheme, flag=flag, cfg=cfg, device="cpu", log=lambda *_: None)


@pytest.fixture(scope="module")
def prep():
    tr, te, y = synth(); return P.prepare_machine(tr, te, window=50), y


@pytest.mark.parametrize("name,scheme,flag", [("lstm_ae", "mnar30", "actual"), ("scca_ad", "mcar30", "allobs"),
                                              ("scca_ad", "block30", "actual"), ("lstm_ae", "clean", "allobs")])
def test_train_and_evaluate_end_to_end_small(prep, name, scheme, flag):
    pr, y = prep
    model, info = _train(name, pr, scheme, flag)
    assert len(info["loss"]) == 2 and all(np.isfinite(info["loss"])) and model.flag == flag
    rows = P.evaluate_model(make_err_fn(model), pr, scheme, flag, name, "machine-x", 0, y=y, L=50, val_stride=10, batch=64)
    assert len(rows) == 112 and all(r["finite"] for r in rows) and all(0 <= r["pr_auc"] <= 1 for r in rows)


def test_scheme_and_flag_cannot_be_swapped_regression(prep):
    """Regression: train_model("lstm_ae", "mixture", "actual", ...) once passed the scheme as the model flag."""
    pr, _ = prep
    with pytest.raises(TypeError):
        train_model("lstm_ae", pr, "m", 0, "mcar30", "actual")
    assert _train("lstm_ae", pr, "mcar30", "actual")[0].flag == "actual"
    with pytest.raises(ValueError):
        _train("lstm_ae", pr, "actual", "mcar30")                     # a flag name given as the scheme: unknown scheme
    with pytest.raises(ValueError):
        _train("lstm_ae", pr, "bogus", "actual")                      # any unknown scheme
    with pytest.raises(ValueError):
        _train("lstm_ae", pr, "mcar30", "mixture")                    # a scheme name given as the flag: rejected by the model
    mcfg = dict(epochs=1, window=50, stride=25)
    assert _train("lstm_ae", pr, "mixture", "actual", cfg=mcfg)[0].flag == "actual"      # mixture is implemented (tiled passes)


@pytest.mark.parametrize("name", ["lstm_ae", "scca_ad"])
def test_actual_and_allobs_share_masks_and_initial_weights(prep, name):
    pr, _ = prep
    _, a = _train(name, pr, "mnar30", "actual"); _, b = _train(name, pr, "mnar30", "allobs")
    assert a["init_hash"] == b["init_hash"] and a["mask_hashes"] == b["mask_hashes"]        # flag-independent
    assert a["loss"] != b["loss"]                                                          # but they train differently
    _, c = _train(name, pr, "mnar30", "actual", seed=1)
    assert c["init_hash"] != a["init_hash"] and c["mask_hashes"] != a["mask_hashes"]        # seeds stay independent
    assert len(set(a["mask_hashes"])) == len(a["mask_hashes"])                              # epochs draw different masks


def test_true_masks_are_identical_across_models(prep):
    """LSTM-AE and SCCA-AD see the same TRUE training masks (SCCA-AD's extra hiding is a separate draw on top)."""
    from maskaudit.h2 import train_series as T
    pr, _ = prep; gf = T.make_gap_factory(pr)
    assert T.digest(T.prepare_epoch(pr, "block30", gf, "m", 0, 0)["m_true"]) == \
        T.digest(T.prepare_epoch(pr, "block30", gf, "m", 0, 0, hide_rate=0.2)["m_true"])


def test_training_is_reproducible_and_uses_fit_rows_only(prep):
    pr, _ = prep
    a = _train("lstm_ae", pr, "mcar30", "actual")[1]["loss"]
    assert a == _train("lstm_ae", pr, "mcar30", "actual")[1]["loss"]
    pr2 = dict(pr, Zval=pr["Zval"] * 9, Zte=pr["Zte"] * 9)           # changing val/test rows must not change training
    assert a == _train("lstm_ae", pr2, "mcar30", "actual")[1]["loss"]


def test_loss_prepared_matches_masked_loss():
    from maskaudit.h2.models import LSTMAE, SCCAAD, masked_recon_loss
    torch.manual_seed(0); B, L, D = 3, 20, 4
    x = torch.randn(B, L, D); m = (torch.rand(B, L, D) > 0.3).float(); w = m * 2
    for model in (LSTMAE(D, hidden=8, latent=4), SCCAAD(D, channels=16, heads=2, dilations=(1, 2))):
        model.eval()
        assert torch.isclose(model.loss_prepared(x, m, x, w), masked_recon_loss(model(x, m), x, w))


@pytest.mark.parametrize("name", ["lstm_ae", "scca_ad"])
def test_mixture_trains_with_flag_independent_masks_and_weights(prep, name):
    pr, y = prep; cfg = dict(epochs=2, window=50, stride=25)
    m1, a = _train(name, pr, "mixture", "actual", cfg=cfg); _, b = _train(name, pr, "mixture", "allobs", cfg=cfg)
    assert a["init_hash"] == b["init_hash"] and a["mask_hashes"] == b["mask_hashes"] and a["loss"] != b["loss"]
    assert len(set(a["mask_hashes"])) == 2 and all(np.isfinite(a["loss"]))
    assert _train(name, pr, "mixture", "actual", seed=1, cfg=cfg)[1]["mask_hashes"] != a["mask_hashes"]
    rows = P.evaluate_model(make_err_fn(m1), pr, "mixture", "actual", name, "machine-x", 0, y=y, L=50, val_stride=10, batch=64)
    assert len(rows) == 112 and all(r["finite"] for r in rows) and {r["relation"] for r in rows} == {"mixture"}


def test_frozen_config_matches_runner_validator_config():
    from maskaudit.h2 import jobs as J
    from maskaudit.h2.train import TRAIN_CFG
    assert dict(TRAIN_CFG) == J.FROZEN_CFG
