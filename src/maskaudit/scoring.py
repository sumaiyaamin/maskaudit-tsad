import numpy as np


def masked_mse(x, xhat, m):
    """Training loss: sum m (x - xhat)^2 / sum m."""
    return float((m * (x - xhat) ** 2).sum() / max(float(m.sum()), 1.0))


def point_scores(x, xhat, w):
    """Per-timestep score s_t = sum_j w (x - xhat)^2 / sum_j w. Rows with no support score 0."""
    num = (w * (x - xhat) ** 2).sum(axis=1)
    den = w.sum(axis=1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
