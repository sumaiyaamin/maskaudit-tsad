"""Synthetic correlated multichannel data for smoke tests (NOT a result dataset)."""
import numpy as np


def make_series(T=6000, D=12, k=3, seed=0):
    r = np.random.default_rng(seed)
    W = r.standard_normal((k, D))
    lat = np.zeros((T, k)); e = r.standard_normal((T, k))
    for t in range(1, T):  # stationary AR(1) latent factors
        lat[t] = 0.98 * lat[t - 1] + 0.2 * e[t]
    X = np.sin(np.linspace(0, 40, T))[:, None] * r.standard_normal(k)[None] @ W + lat @ W
    return X + 0.1 * r.standard_normal((T, D))


def inject(X, n_events=8, length=40, shift=3.0, seed=1):
    r = np.random.default_rng(seed)
    X = X.copy(); y = np.zeros(len(X), int)
    for s in r.choice(np.arange(200, len(X) - 200, 80), n_events, replace=False):
        ch = r.choice(X.shape[1], 3, replace=False)
        X[s : s + length, ch] += shift * X.std(axis=0)[ch]; y[s : s + length] = 1
    return X, y
