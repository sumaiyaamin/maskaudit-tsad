import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(values, n=5000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean; the resampling unit is whatever the caller passes (here: machines)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcoxon_vs_zero(d):
    """Two-sided Wilcoxon signed-rank test of paired differences against 0; p=1 if every difference is 0."""
    d = np.asarray(d, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d).pvalue)


def paired_summary(d, seed=0):
    d = np.asarray(d, dtype=float)
    lo, hi = bootstrap_ci(d, seed=seed)
    return {"n": len(d), "mean": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "p": wilcoxon_vs_zero(d)}


def decompose_2x2(y):
    """y: (2,2,n) = factor A x factor B x machine. Fractions of the within-machine sum of squares
    attributable to A, B, A*B, and the rest (machine-specific effects)."""
    y = np.asarray(y, dtype=float)
    n = y.shape[2]
    yc = y - y.mean(axis=(0, 1), keepdims=True)
    total = (yc ** 2).sum()
    if total <= 0:
        return {"A": 0.0, "B": 0.0, "AxB": 0.0, "residual": 0.0}
    A = yc.mean(axis=(1, 2)); B = yc.mean(axis=(0, 2)); cell = yc.mean(axis=2)
    ss_a = 2 * n * (A ** 2).sum(); ss_b = 2 * n * (B ** 2).sum()
    ss_ab = n * ((cell - A[:, None] - B[None, :]) ** 2).sum()
    return {"A": float(ss_a / total), "B": float(ss_b / total), "AxB": float(ss_ab / total),
            "residual": float(max(0.0, 1 - (ss_a + ss_b + ss_ab) / total))}


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_wilcoxon(a, b):
    return float(wilcoxon(a, b).pvalue)


def main_effect_fractions(scores):
    """scores: array (2,2,2,n) = value x flag x support x replicate (machine/seed).
    Returns the share of total sum of squares for each factor's main effect."""
    s = np.asarray(scores, dtype=float)
    grand = s.mean()
    total = ((s - grand) ** 2).sum()
    out = {}
    for ax, name in enumerate(("values", "flag", "support")):
        other = tuple(i for i in range(4) if i != ax)
        lvl = s.mean(axis=other)
        out[name] = float((s.size / 2) * ((lvl - grand) ** 2).sum() / total) if total > 0 else 0.0
    return out
