import numpy as np


class SupportCalibrator:
    """z = (score - median_bin) / (IQR_bin + eps) over equal-count coverage bins, fitted on NORMAL validation windows only
    (never on test data or labels). Test coverage outside the fitted range uses the nearest bin."""

    def __init__(self, n_bins=5, eps=1e-8):
        self.n_bins, self.eps = n_bins, eps

    def fit(self, scores, cov):
        scores, cov = np.asarray(scores, float), np.asarray(cov, float)
        edges = np.unique(np.quantile(cov, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
        self.edges = edges
        idx = np.searchsorted(edges, cov, side="right")
        g_med, g_iqr = np.median(scores), np.subtract(*np.quantile(scores, [0.75, 0.25]))
        self.med = np.full(len(edges) + 1, g_med); self.iqr = np.full(len(edges) + 1, g_iqr)
        for b in range(len(edges) + 1):
            s = scores[idx == b]
            if len(s) >= 5:
                self.med[b] = np.median(s); self.iqr[b] = np.subtract(*np.quantile(s, [0.75, 0.25]))
        self.iqr = np.maximum(self.iqr, 1e-6 * (abs(g_iqr) + 1e-12))
        return self

    def transform(self, scores, cov):
        idx = np.searchsorted(self.edges, np.asarray(cov, float), side="right")
        return (np.asarray(scores, float) - self.med[idx]) / (self.iqr[idx] + self.eps)
