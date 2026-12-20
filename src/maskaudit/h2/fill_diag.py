"""Label-free diagnostic: how often (and by how much) does the in-window fill differ from the series-level causal fill that
test time uses, and how much of that difference does a fill-context of C extra steps remove?"""
import numpy as np

from .. import fill


def _refill_windows(Z, M, ends, span):
    """Causal last-observed fill inside windows [end-span+1, end]; 0 where nothing observed earlier in the span."""
    off = np.arange(span); idx = ends[:, None] - (span - 1) + off[None, :]
    x, m = Z[idx], M[idx]
    B, S, D = m.shape
    t = np.broadcast_to(np.arange(S)[None, :, None], m.shape)
    last = np.maximum.accumulate(np.where(m > 0, t, -1), axis=1)
    g = np.take_along_axis(x, np.clip(last, 0, None), axis=1)
    return np.where(last >= 0, g, 0.0)


def fill_difference(Z, M, L=100, context=100, stride=10, init=None):
    """Z (T, D) standardised values, M (T, D) true mask. Compared on the last L steps of each window, over MISSING entries.
    in_window = fill using only the L window steps (0 if none); with_context = fill using context + L steps.
    reference = series-level causal fill (what test time uses)."""
    T, D = Z.shape
    init = np.zeros(D) if init is None else init
    ref = fill.causal_ffill(Z, M, init)
    S = context + L
    ends = np.arange(S - 1, T, stride)
    off = np.arange(L); widx = ends[:, None] - (L - 1) + off[None, :]
    miss = M[widx] == 0
    r = ref[widx]
    out = {"n_missing_entries": int(miss.sum()), "n_entries": int(miss.size)}
    for name, span in (("in_window", L), ("with_context", S)):
        f = _refill_windows(Z, M, ends, span)[:, -L:]
        diff = (np.abs(f - r) > 1e-12) & miss
        out[f"{name}_frac_of_missing_differing"] = float(diff.sum() / max(miss.sum(), 1))
        out[f"{name}_frac_of_all_entries_differing"] = float(diff.sum() / miss.size)
        out[f"{name}_mean_abs_diff_when_differing"] = float(np.abs(f - r)[diff].mean()) if diff.any() else 0.0
        early = diff[:, :10].sum() / max(miss[:, :10].sum(), 1)
        out[f"{name}_frac_differing_first10_steps"] = float(early)
    return out
