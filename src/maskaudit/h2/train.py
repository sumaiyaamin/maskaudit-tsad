"""Training for H2 models (torch). Frozen configuration; NO validation-based or label-based model selection: every model
trains for exactly TRAIN_CFG['epochs'] epochs and the final weights are used. Validation rows are never trained on."""
import time

import numpy as np
import torch

from .models import causal_refill, make_model
from .train_masks import sample_masks

TRAIN_CFG = dict(epochs=30, batch=64, lr=1e-3, grad_clip=1.0, window=100, stride=10)   # frozen (needs approval, not tuned)
ARCH = {"lstm_ae": {}, "scca_ad": {}}                                                  # defaults = frozen architecture


def run_seed(*parts):
    import zlib
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def train_model(model_name, flag, scheme, prep, machine, seed, cfg=None, device=None, log=print):
    cfg = {**TRAIN_CFG, **(cfg or {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    s = run_seed(machine, model_name, scheme, flag, seed)
    torch.manual_seed(s); rng = np.random.default_rng(s)
    Z, Mn = prep["Zfit"], prep["Mn_fit"]                      # FIT rows only
    L, D = cfg["window"], Z.shape[1]
    model = make_model(model_name, D, flag=flag, **ARCH[model_name]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    ends = np.arange(L - 1, len(Z), cfg["stride"]); off = np.arange(L)
    gen = torch.Generator(device=device).manual_seed(s)
    hist, t0 = [], time.time()
    for ep in range(cfg["epochs"]):
        model.train(); perm = rng.permutation(len(ends)); tot, n = 0.0, 0
        for i in range(0, len(perm), cfg["batch"]):
            idx = ends[perm[i:i + cfg["batch"]], None] - (L - 1) + off[None, :]
            zw, mn = Z[idx].astype(np.float32), Mn[idx].astype(np.float32)
            m = sample_masks(scheme, zw, rng) * mn               # training mask AND native mask
            mt_ = torch.from_numpy(m).to(device)
            x = causal_refill(torch.from_numpy(zw).to(device), mt_)   # in-window refill of missing entries (documented)
            opt.zero_grad(); loss = model.training_loss(x, mt_, gen)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]); opt.step()
            tot += float(loss) * len(idx); n += len(idx)
        hist.append(tot / n)
    log(f"  trained {model_name}/{scheme}/{flag} seed{seed}: loss {hist[0]:.4f} -> {hist[-1]:.4f} in {time.time()-t0:.0f}s")
    return model, dict(loss=hist, train_seconds=time.time() - t0, seed_used=s, device=str(device))


def make_err_fn(model, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    def err_fn(x, m):
        with torch.no_grad():
            return model.squared_error(torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)).cpu().numpy()
    return err_fn
