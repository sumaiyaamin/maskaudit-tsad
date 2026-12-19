"""Training-mask schemes for mask-trained models. Masks: 1 = observed, 0 = missing; arrays (N, L, D)."""
import numpy as np
from scipy.special import expit

from ..gaps import generators as g

SCHEMES = ("clean", "mcar30", "block30", "mnar30", "mixture")


def _mnar_window(Zw, rate, beta, rng):
    """Per-window MNAR: per-channel intercepts solved on this window's own values (label-free), then sampled."""
    lo, hi = np.full(Zw.shape[1], -40.0), np.full(Zw.shape[1], 40.0)
    s = beta * Zw
    for _ in range(40):
        mid = (lo + hi) / 2
        low = expit(mid[None, :] + s).mean(axis=0) < rate
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    p = expit(((lo + hi) / 2)[None, :] + s)
    return (rng.random(Zw.shape) >= p).astype(np.float32)


def sample_masks(scheme, Zw, rng, beta=2.0, mean_len=10, max_rate=0.5):
    """scheme in SCHEMES; "mixture": per window mechanism uniform in {mcar, block, mnar}, rate U(0, max_rate)."""
    N, L, D = Zw.shape
    if scheme == "clean":
        return np.ones((N, L, D), np.float32)
    out = np.empty((N, L, D), np.float32)
    for i in range(N):
        if scheme == "mixture":
            mech, rate = ("mcar", "block", "mnar")[rng.integers(3)], float(rng.uniform(0.0, max_rate))
        else:
            mech, rate = scheme[:-2], 0.30
        if rate < 1e-6:
            out[i] = 1.0
        elif mech == "mcar":
            out[i] = g.mcar(L, D, rate, rng)
        elif mech == "block":
            out[i] = g.block(L, D, rate, rng, mean_len)
        else:
            out[i] = _mnar_window(Zw[i], rate, beta, rng)
    return out
