"""PCA and Isolation Forest as ``err_fn(x, m) -> (B, L, D)`` adapters, so the baselines are re-scored through EXACTLY the H2 pipeline
(`pipeline.evaluate_model`): same timestamps (windows ending at 99..T-1), same window rules, supports, support calibration,
clean/matched 0.99-quantile thresholds, test masks and seeds. Models are fitted once per machine on the same fit rows as the primary
baselines (`run_machine`: PCA 95% variance, IsolationForest 50 trees, random_state=0), on clean filled data, never on test data.
Isolation Forest has no per-entry error: its row score (-score_samples) is broadcast over channels, so support "observed" averages the
same row score over observed entries (reported for grid uniformity; the support contrast is not meaningful for it)."""
import numpy as np
from sklearn.ensemble import IsolationForest

from ..models.pca_recon import PCARecon

BASELINES = ("pca", "iforest")
TRAIN_SCHEME, FLAG = "clean", "none"      # fitted on clean fit rows; there is no mask flag


def fit_baselines(Zfit, n_estimators=50):
    return dict(pca=PCARecon(0.95).fit(Zfit), iforest=IsolationForest(n_estimators=n_estimators, random_state=0).fit(Zfit))


def make_err_fn(name, fitted):
    mdl = fitted[name]

    def err_fn(x, m):
        B, L, D = x.shape
        rows = x.reshape(B * L, D).astype(np.float64)
        if name == "pca":
            return ((rows - mdl.reconstruct(rows)) ** 2).reshape(B, L, D).astype(np.float32)
        s = -mdl.score_samples(rows)                                  # higher = more anomalous (as in run_machine)
        return np.broadcast_to(s.reshape(B, L, 1), (B, L, D)).astype(np.float32).copy()
    return err_fn
