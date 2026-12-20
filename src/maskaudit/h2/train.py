"""Training for H2 models (torch). Frozen configuration; NO validation-based or label-based model selection: every model
trains for exactly TRAIN_CFG['epochs'] epochs and the final weights are used. Validation rows are never trained on.
Masks are SERIES-LEVEL (see train_series.py): one mask per epoch over the fit series, filled with the test-time causal fill;
masks, window order and initial weights are independent of the mask flag, so actual vs allobs differ only in what the model sees."""
import time

import numpy as np
import torch

from .models import make_model
from .train_series import (batch_seed, check_scheme, digest, init_seed, make_gap_factory, prepare_epoch,
                           prepare_epoch_mixture)

TRAIN_CFG = dict(epochs=30, batch=64, lr=1e-3, grad_clip=1.0, window=100, stride=10)   # frozen (not tuned)
ARCH = {"lstm_ae": {}, "scca_ad": {}}                                                  # defaults = frozen architecture


def state_digest(model):
    import hashlib
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def train_model(model_name, prep, machine, seed, *, scheme, flag, cfg=None, device=None, log=print):
    """scheme (training mask scheme) and flag (mask-flag input mode) are KEYWORD-ONLY so they cannot be swapped."""
    check_scheme(scheme)        # ValueError for an unknown name, NotImplementedError for mixture (recognised, not implemented)
    cfg = {**TRAIN_CFG, **(cfg or {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Z = prep["Zfit"]                                          # FIT rows only
    L, D = cfg["window"], Z.shape[1]
    torch.manual_seed(init_seed(machine, model_name, scheme, seed))      # flag-independent initialisation
    model = make_model(model_name, D, flag=flag, **ARCH[model_name]).to(device)
    init_hash = state_digest(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gf = make_gap_factory(prep)
    hide, gamma = (model.hide_rate, model.gamma) if model_name == "scca_ad" and model.use_hiding else (0.0, 1.0)
    ends = np.arange(L - 1, len(Z), cfg["stride"]); off = np.arange(L)
    hist, mask_hashes, t0 = [], [], time.time()
    for ep in range(cfg["epochs"]):
        if scheme == "mixture":     # windows of L // stride independent passes (tiles); each pass has its own mask and causal fill
            W = prepare_epoch_mixture(prep, machine, seed, ep, L=L, stride=cfg["stride"], hide_rate=hide, gamma=gamma)
            n_win = len(W["x_in"]); mask_hashes.append(W["digest"])
            tens = lambda name, sel: torch.from_numpy(W[name][sel]).to(device)
        else:                       # one series-level mask over the fit series; windows (stride) cut from the filled series
            E = prepare_epoch(prep, scheme, gf, machine, seed, ep, hide_rate=hide, gamma=gamma)
            mask_hashes.append(digest(E["m_true"], E["u"]))
            n_win = len(ends)
            tens = lambda name, sel: torch.from_numpy(E[name][ends[sel, None] - (L - 1) + off[None, :]].astype(np.float32)).to(device)
        model.train(); perm = np.random.default_rng(batch_seed(machine, model_name, scheme, seed, ep)).permutation(n_win)
        tot, n = 0.0, 0
        for i in range(0, len(perm), cfg["batch"]):
            sel = perm[i:i + cfg["batch"]]
            opt.zero_grad()
            loss = model.loss_prepared(tens("x_in", sel), tens("m_in", sel), tens("target", sel), tens("weight", sel))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]); opt.step()
            tot += loss.detach().item() * len(sel); n += len(sel)
        hist.append(tot / n)
    log(f"  trained {model_name}/{scheme}/{flag} seed{seed}: loss {hist[0]:.4f} -> {hist[-1]:.4f} in {time.time()-t0:.0f}s")
    return model, dict(loss=hist, train_seconds=time.time() - t0, init_hash=init_hash, mask_hashes=mask_hashes,
                       device=str(device))


def make_err_fn(model, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    def err_fn(x, m):
        with torch.no_grad():
            return model.squared_error(torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)).cpu().numpy()
    return err_fn
