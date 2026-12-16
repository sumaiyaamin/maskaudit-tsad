import numpy as np


def quantile_threshold(normal_val_scores, q=0.99):
    """No test labels involved: threshold comes from normal validation scores only."""
    return float(np.quantile(normal_val_scores, q))
