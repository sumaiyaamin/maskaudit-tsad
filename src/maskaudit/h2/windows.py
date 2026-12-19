import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def make_windows(Z, length=100, stride=1):
    """Z (T, D) -> windows (N, L, D) and the index of each window's LAST timestep. Windows are views/copies of the series."""
    w = sliding_window_view(Z, length, axis=0).transpose(0, 2, 1)[::stride]
    ends = np.arange(length - 1, len(Z), stride)[: len(w)]
    return np.ascontiguousarray(w), ends


def window_scores(err, weights, rule="window_mean"):
    """err, weights: (N, L, D). Pre-registered primary rule = "window_mean" (weighted mean error over the whole window);
    sensitivity rule = "last" (error at the last timestep only). Score is assigned to the window's last timestep.
    Windows with no support score 0."""
    if rule == "window_mean":
        num, den = (weights * err).sum(axis=(1, 2)), weights.sum(axis=(1, 2))
    elif rule == "last":
        num, den = (weights[:, -1] * err[:, -1]).sum(axis=1), weights[:, -1].sum(axis=1)
    else:
        raise ValueError(rule)
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)


def coverage(mask, rule="window_mean"):
    """Observed share under the TRUE mask, over the same support the score uses (whole window, or last timestep)."""
    return mask.mean(axis=(1, 2)) if rule == "window_mean" else mask[:, -1].mean(axis=1)
