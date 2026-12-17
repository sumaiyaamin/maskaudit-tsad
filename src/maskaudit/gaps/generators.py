"""Gap generators. Convention: mask M has 1 = observed, 0 = missing; arrays are (T, D).

MAR/MNAR intercepts are solved on the TRAINING split so the expected missing rate hits
the target, then frozen and re-used for validation and test.
"""
import numpy as np
from scipy.special import expit as _sigmoid  # stable for any |x|; the old 1/(1+exp(-x)) overflowed for x < -709


def _solve_alpha(score, rate):
    lo, hi = -40.0, 40.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(mid + score).mean() < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mcar(T, D, rate, rng):
    return (rng.random((T, D)) >= rate).astype(np.float32)


def block(T, D, rate, rng, mean_len=10):
    """Two-state Markov chain per channel; stationary missing share = rate."""
    p_end = 1.0 / mean_len
    p_start = rate * p_end / (1.0 - rate)
    s = rng.random(D) < rate
    out = np.empty((T, D), dtype=np.float32)
    for t in range(T):
        u = rng.random(D)
        s = np.where(s, u >= p_end, u < p_start)
        out[t] = ~s
    return out


def fit_mar(Z_train, rate, beta, driver):
    alphas = np.array([_solve_alpha(beta * Z_train[:, driver], rate) for _ in range(Z_train.shape[1])])
    return {"alphas": alphas, "beta": beta, "driver": driver}


def apply_mar(Z, params, rng):
    d = params["driver"]
    p = _sigmoid(params["alphas"][None, :] + params["beta"] * Z[:, [d]])
    p[:, d] = 0.0  # driver channel is never removed
    return (rng.random(p.shape) >= p).astype(np.float32)


def fit_mnar(Z_train, rate, beta):
    alphas = np.array([_solve_alpha(beta * Z_train[:, j], rate) for j in range(Z_train.shape[1])])
    return {"alphas": alphas, "beta": beta}


def apply_mnar(Z, params, rng):
    p = _sigmoid(params["alphas"][None, :] + params["beta"] * Z)
    return (rng.random(p.shape) >= p).astype(np.float32)


def event_linked(labels, D, rate_out, rate_in, rng):
    """TEST ONLY: dropout is more likely while an anomaly is active. Never use for training."""
    p = np.where(np.asarray(labels) > 0, rate_in, rate_out)[:, None]
    return (rng.random((len(labels), D)) >= p).astype(np.float32)
