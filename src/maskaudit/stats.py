import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(values, n=2000, alpha=0.05, seed=0):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, len(v)).mean() for _ in range(n)])
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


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
