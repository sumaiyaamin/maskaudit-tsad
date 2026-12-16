import numpy as np


def train_val_split(X, val_fraction=0.2, gap=100):
    """Validation = last `val_fraction` of the (normal) training series, after a `gap` rows buffer."""
    n_val = int(len(X) * val_fraction)
    cut = len(X) - n_val
    return X[: cut - gap], X[cut:]


def fit_scaler(X_train):
    """Scaler uses training data only (NaN-aware, so it is valid on observed entries)."""
    mu = np.nanmean(X_train, axis=0)
    sd = np.nanstd(X_train, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)  # constant channels stay finite
    return mu, sd


def apply_scaler(X, mu, sd):
    return (X - mu) / sd
