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


def staleness(M):
    """Series-level time since last observation for every entry (0 if observed; t + 1 if never observed so far). Vectorised."""
    T, D = M.shape
    t = np.arange(T)[:, None]
    last = np.maximum.accumulate(np.where(M > 0, t, -1), axis=0)
    return (t - last).astype(np.int64)


def run_length_stats(M, contexts=(100, 200, 500, 1000), row_frac=0.5):
    """Label-free outage statistics of a mask (T, D): per-channel missing-run lengths, staleness of missing entries (how far
    back the last observation is), and row-wise outages (consecutive rows with >= row_frac of channels missing)."""
    T, D = M.shape
    miss = M == 0
    runs = []
    for j in range(D):
        v = np.r_[0, miss[:, j].astype(np.int8), 0]
        d = np.diff(v); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        runs.append(e - s)
    runs = np.concatenate(runs) if runs else np.array([0])
    st = staleness(M)[miss]
    out = {"missing_frac": float(miss.mean()), "n_runs": int(len(runs)),
           "run_median": float(np.median(runs)) if len(runs) else 0.0,
           "run_p90": float(np.quantile(runs, 0.9)) if len(runs) else 0.0,
           "run_p99": float(np.quantile(runs, 0.99)) if len(runs) else 0.0,
           "run_max": int(runs.max()) if len(runs) else 0}
    for c in contexts:
        out[f"missing_entries_stale_gt_{c}"] = float((st > c).mean()) if len(st) else 0.0
    rows = (miss.mean(axis=1) >= row_frac).astype(np.int8)
    d = np.diff(np.r_[0, rows, 0]); rr = np.where(d == -1)[0] - np.where(d == 1)[0]
    out["row_outage_max"] = int(rr.max()) if len(rr) else 0
    out["row_outage_frac_rows"] = float(rows.mean())
    return out


def mnar_mechanism_stats(Z, rate, beta=2.0, hi=0.99):
    """Is a long MNAR/MAR outage an intended consequence of the mechanism or a construction artefact?
    Uses the SAME code path as the masks: intercepts via gaps.generators.fit_mnar on the series being masked (split calibration).
    Per channel: mean missing probability (should equal `rate`), share of entries whose missing probability is
    near-deterministic (>hi or <1-hi), the longest stretch with p > hi (these produce the longest outages), the number of distinct
    values and the share of time at the modal value (level-like channels)."""
    from ..gaps import generators as g
    from scipy.special import expit
    params = g.fit_mnar(Z, rate, beta)
    p = expit(params["alphas"][None, :] + beta * Z)
    T, D = Z.shape
    det_hi, det_lo = p > hi, p < 1 - hi
    longest = []
    for j in range(D):
        v = np.r_[0, det_hi[:, j].astype(np.int8), 0]; d = np.diff(v)
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        longest.append(int((e - s).max()) if len(s) else 0)
    uniq = np.array([len(np.unique(np.round(Z[:, j], 6))) for j in range(D)])
    modal = np.array([np.max(np.unique(np.round(Z[:, j], 6), return_counts=True)[1]) / T for j in range(D)])
    exp_missing = p.mean(axis=0)
    return {"p_mean_min": float(exp_missing.min()), "p_mean_max": float(exp_missing.max()),
            "frac_entries_near_deterministic": float((det_hi | det_lo).mean()),
            "frac_entries_p_gt_hi": float(det_hi.mean()),
            "n_channels_with_p_gt_hi_stretch_gt_500": int((np.array(longest) > 500).sum()),
            "longest_p_gt_hi_stretch": int(max(longest)),
            "n_channels_expected_missing_gt_0.95": int((exp_missing > 0.95).sum()),
            "n_channels_levellike_unique_lt_20": int((uniq < 20).sum()),
            "median_modal_share": float(np.median(modal))}


def channel_missing_fractions(M):
    f = 1.0 - M.mean(axis=0)
    return {"max_channel_missing_frac": float(f.max()), "n_channels_missing_ge_0.95": int((f >= 0.95).sum()),
            "n_channels_fully_missing": int((f >= 1.0).sum()), "n_channels": int(len(f))}


def window_exposure(M, L=100, stride=10):
    """What a model is actually exposed to, window by window (windows of L steps at `stride`), for a mask M (T, D):
    share of windows with at least one channel completely missing; with >= 50% of channels completely missing;
    share of missing entries whose last observation lies BEFORE the window (fill must reach back beyond the window);
    and share whose last observation is more than 500 steps back."""
    T, D = M.shape
    ends = np.arange(L - 1, T, stride)
    c = np.cumsum(np.vstack([np.zeros((1, D)), (M > 0)]), axis=0)          # observed count prefix sums
    n_obs = c[ends + 1] - c[ends + 1 - L]                                   # (N, D) observed per channel per window
    full_missing = (n_obs == 0)
    st = staleness(M)
    pos_in_window = np.arange(L)[None, :, None]
    widx = ends[:, None] - (L - 1) + np.arange(L)[None, :]
    miss = M[widx] == 0
    stale = st[widx]
    before = miss & (stale > pos_in_window)                                 # last observation earlier than the window start
    return {"windows": int(len(ends)),
            "frac_windows_any_channel_fully_missing": float(full_missing.any(axis=1).mean()),
            "frac_windows_half_channels_fully_missing": float((full_missing.mean(axis=1) >= 0.5).mean()),
            "frac_missing_entries_last_obs_before_window": float(before.sum() / max(miss.sum(), 1)),
            "frac_missing_entries_stale_gt_500": float((miss & (stale > 500)).sum() / max(miss.sum(), 1))}


def drift_stats(Zfit, Zte, lo_q=0.001, hi_q=0.999):
    """DIAGNOSIS ONLY (uses test VALUES, never labels, never feeds training): how far test values leave the range seen in fit.
    Per channel: share of test entries outside the fit [lo_q, hi_q] quantile range, and the longest consecutive stretch outside it."""
    lo, hi = np.quantile(Zfit, lo_q, axis=0), np.quantile(Zfit, hi_q, axis=0)
    out = (Zte < lo[None, :]) | (Zte > hi[None, :])
    longest = []
    for j in range(Zte.shape[1]):
        v = np.r_[0, out[:, j].astype(np.int8), 0]; d = np.diff(v)
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        longest.append(int((e - s).max()) if len(s) else 0)
    share = out.mean(axis=0)
    return {"max_abs_z_fit": float(np.abs(Zfit).max()), "max_abs_z_test": float(np.abs(Zte).max()),
            "frac_test_entries_outside_fit_range": float(out.mean()),
            "n_channels_outside_gt_5pct": int((share > 0.05).sum()),
            "longest_outside_stretch": int(max(longest)), "n_channels_stretch_gt_500": int((np.array(longest) > 500).sum())}


def _longest_true_run(v):
    d = np.diff(np.r_[0, v.astype(np.int8), 0]); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return int((e - s).max()) if len(s) else 0


def channel_link(Zfit, Zte, M_test, rate=0.3, beta=2.0, hi=0.99, lo_q=0.001, hi_q=0.999):
    """Per-channel link between value drift and MNAR outages (DIAGNOSIS ONLY; uses test values, never labels, feeds no training).
    out_stretch : longest consecutive run of test values outside the channel's own fit [lo_q, hi_q] range
    p_stretch_*  : longest consecutive run with MNAR missing probability > hi (intercept solved on that series, split calibration)
    run_max_test : longest realised missing run of the channel in the supplied test mask M_test
    fit_mad_z    : median |z - median| of the channel in fit (a robust scale; << 1 means spike-like / near-constant in fit)."""
    from scipy.special import expit
    from ..gaps import generators as g
    D = Zte.shape[1]
    lo, up = np.quantile(Zfit, lo_q, axis=0), np.quantile(Zfit, hi_q, axis=0)
    out = (Zte < lo[None, :]) | (Zte > up[None, :])
    pt = expit(g.fit_mnar(Zte, rate, beta)["alphas"][None, :] + beta * Zte)
    pf = expit(g.fit_mnar(Zfit, rate, beta)["alphas"][None, :] + beta * Zfit)
    return {"channel": np.arange(D),
            "max_abs_z_fit": np.abs(Zfit).max(axis=0), "max_abs_z_test": np.abs(Zte).max(axis=0),
            "fit_mad_z": np.median(np.abs(Zfit - np.median(Zfit, axis=0)), axis=0),
            "out_share": out.mean(axis=0),
            "out_stretch": np.array([_longest_true_run(out[:, j]) for j in range(D)]),
            "p_stretch_test": np.array([_longest_true_run(pt[:, j] > hi) for j in range(D)]),
            "p_stretch_fit": np.array([_longest_true_run(pf[:, j] > hi) for j in range(D)]),
            "run_max_test": np.array([_longest_true_run(M_test[:, j] == 0) for j in range(D)])}
