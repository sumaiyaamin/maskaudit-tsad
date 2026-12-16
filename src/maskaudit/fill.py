"""Fill rules. All fills are causal (past-only) and ignore values at missing positions."""
import numpy as np


def causal_ffill(X, M, init):
    """Forward fill from the last observed value; `init` (D,) = training mean for leading gaps."""
    out = np.empty_like(X, dtype=np.float64)
    last = np.asarray(init, dtype=np.float64).copy()
    for t in range(len(X)):
        obs = M[t] > 0
        last = np.where(obs, np.where(obs, X[t], 0.0), last)
        out[t] = last
    return out


def mean_fill(X, M, mean):
    return np.where(M > 0, np.where(M > 0, X, 0.0), np.asarray(mean)[None, :])


def zero_fill(X, M):
    return np.where(M > 0, np.where(M > 0, X, 0.0), 0.0)


def time_since_last_seen(M):
    out = np.zeros(M.shape, dtype=np.float32)
    c = np.zeros(M.shape[1], dtype=np.float32)
    for t in range(len(M)):
        c = np.where(M[t] > 0, 0.0, c + 1.0)
        out[t] = c
    return out
