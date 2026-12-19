import numpy as np
import pytest
from maskaudit.h2.calibration import SupportCalibrator
from maskaudit.h2.train_masks import SCHEMES, sample_masks
from maskaudit.h2.windows import coverage, make_windows, window_scores


def test_windows_and_end_index():
    Z = np.arange(30, dtype=float).reshape(10, 3)
    w, ends = make_windows(Z, length=4, stride=1)
    assert w.shape == (7, 4, 3) and ends[0] == 3 and ends[-1] == 9
    assert np.array_equal(w[2], Z[2:6]) and np.array_equal(w[-1][-1], Z[ends[-1]])


def test_window_mean_vs_last_rules_and_support():
    err = np.zeros((2, 5, 2)); err[0, -1, :] = 4.0; err[1, 0, :] = 4.0     # anomaly at the end vs the start of the window
    ones = np.ones_like(err)
    wm, last = window_scores(err, ones, "window_mean"), window_scores(err, ones, "last")
    assert np.allclose(wm, [0.8, 0.8]) and np.allclose(last, [4.0, 0.0])    # last reacts to the onset, window-mean dilutes it
    mask = np.ones_like(err); mask[0, -1, 0] = 0
    assert np.isclose(window_scores(err, mask, "last")[0], 4.0)            # observed-only support drops the missing entry
    assert window_scores(err, np.zeros_like(err), "last").tolist() == [0.0, 0.0]
    assert np.allclose(coverage(mask, "last"), [0.5, 1.0]) and np.isclose(coverage(mask)[0], 0.9)


def test_calibrator_removes_coverage_trend_and_uses_validation_only():
    rng = np.random.default_rng(0)
    cov = rng.uniform(0.4, 1.0, 5000); base = 1.0 + 3.0 * (1 - cov)       # error grows as coverage falls
    s = base * rng.lognormal(0, 0.1, 5000)
    cal = SupportCalibrator(5).fit(s, cov); z = cal.transform(s, cov)
    lo, hi = z[cov < 0.55], z[cov > 0.9]
    assert abs(np.median(lo) - np.median(hi)) < 0.3 < abs(np.median(s[cov < 0.55]) - np.median(s[cov > 0.9]))
    assert np.isfinite(cal.transform(s[:3], np.array([0.0, 1.0, 2.0]))).all()    # out-of-range coverage -> nearest bin


def test_calibrator_clean_validation_degenerate_coverage():
    cal = SupportCalibrator(5).fit(np.random.default_rng(0).random(100), np.ones(100))
    assert np.isfinite(cal.transform(np.array([0.5]), np.array([0.7]))).all()


def test_training_mask_schemes():
    rng = np.random.default_rng(0); Zw = rng.standard_normal((200, 100, 6)).astype(np.float32)
    assert (sample_masks("clean", Zw, rng) == 1).all()
    for sch in ("mcar30", "block30", "mnar30"):
        m = sample_masks(sch, Zw, rng)
        assert m.shape == Zw.shape and abs((1 - m).mean() - 0.3) < 0.03, sch
    mi = sample_masks("mixture", Zw, rng); rate = (1 - mi).mean(axis=(1, 2))
    assert 0.2 < rate.mean() < 0.3 and rate.max() < 0.75 and (rate < 0.05).any() and set(np.unique(mi)) <= {0.0, 1.0}
    m1 = sample_masks("mixture", Zw, np.random.default_rng(5)); m2 = sample_masks("mixture", Zw, np.random.default_rng(5))
    assert np.array_equal(m1, m2)                                           # reproducible from the seed
    assert set(SCHEMES) == {"clean", "mcar30", "block30", "mnar30", "mixture"}


def test_mnar_training_mask_depends_on_values():
    rng = np.random.default_rng(1); Zw = rng.standard_normal((300, 100, 6)).astype(np.float32)
    m = sample_masks("mnar30", Zw, rng); hi = Zw > 1.0
    assert (1 - m[hi]).mean() > (1 - m[~hi]).mean() + 0.15
