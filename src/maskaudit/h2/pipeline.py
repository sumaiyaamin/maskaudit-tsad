"""H2 evaluation pipeline (numpy only; model-agnostic). A model enters only through ``err_fn(x, m) -> (B, L, D)`` squared
reconstruction errors, so everything here is unit-testable without torch.

DATA SEPARATION (see RUNNER_H2.md)
  fit rows  : first 80% of the normal training series minus a one-window gap -> model training windows ONLY
  val rows  : last 20% of the training series (normal) -> calibration + thresholds ONLY (never trained on)
  test rows : the test series; used for scoring/metrics only. Labels y touch only metric functions and the label-linked
              event masks (test-only stress masks, as in the baselines); never any fit, calibration or threshold.
Scaler, channel selection, driver channel and gap-factory intercepts come from fit rows / training data only.
"""
import hashlib, zlib

import numpy as np

from .. import fill, metrics as mt, thresholds
from ..data.split import apply_scaler, fit_scaler, train_val_split
from ..gaps import generators as g
from ..run import EVENT_RATES, FAMILY, GapFactory, select_channels
from .calibration import SupportCalibrator
from .windows import coverage

L_DEFAULT = 100
RULES = ("window_mean", "last")             # window_mean = PRE-REGISTERED PRIMARY; last = sensitivity
SUPPORTS = ("observed", "all")
EVAL_MACHINES = ["machine-1-4", "machine-1-5", "machine-1-6", "machine-1-7", "machine-2-1", "machine-2-2",
                 "machine-2-8", "machine-2-9", "machine-3-3", "machine-3-6"]
DEBUG_MACHINE = "machine-1-1"
TEST_GRID = (("none", 0.0), ("mcar", 0.3), ("block", 0.3), ("mar", 0.3), ("mnar", 0.3))
EVENT_SCENARIOS = ("event_leak", "event_mild")
CAL_RATES = (0.0, 0.15, 0.3, 0.45, 0.6)      # calibration masks: MCAR/block alternating, rate 0-60%
TRAIN_TO_TEST = {"clean": "none", "mcar30": "mcar", "block30": "block", "mnar30": "mnar"}


def all_smd_machines():
    return [f"machine-1-{i}" for i in range(1, 9)] + [f"machine-2-{i}" for i in range(1, 10)] + \
           [f"machine-3-{i}" for i in range(1, 12)]


def draw_eval_machines():
    """The fixed, pre-registered draw; asserted equal to EVAL_MACHINES (never redone)."""
    pool = [m for m in all_smd_machines() if m != DEBUG_MACHINE]
    idx = np.random.default_rng(20261218).choice(len(pool), 10, replace=False)
    return [pool[i] for i in sorted(idx)]       # listed in machine order (same set as the protocol)


def relation(train_scheme, test_mech):
    """matched / shifted / mixture, for the H2 contrasts (analysis labels only; no effect on fitting)."""
    if train_scheme == "mixture":
        return "mixture"
    return "matched" if TRAIN_TO_TEST.get(train_scheme) == test_mech else "shifted"


def scenario_seed(mech, rate, seed):
    """Identical to scripts/run_baselines masks (same test masks as the baselines for the same machine/seed)."""
    return seed * 1009 + int(rate * 100) * 31 + zlib.crc32(mech.encode()) % 997


def prepare_machine(Xtr, Xte, window=L_DEFAULT):
    """Same preprocessing as run_machine, TRAINING data only for every fitted quantity."""
    keep = select_channels(Xtr)
    if not keep.any():
        raise ValueError("every channel is constant in training data")
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    mu, sd = fit_scaler(Xtr); Ztr = apply_scaler(Xtr, mu, sd); Zte = apply_scaler(Xte, mu, sd)
    D = Zte.shape[1]; init = np.zeros(D)
    Mn_tr = np.isfinite(Ztr).astype(np.float32); Mn_te = np.isfinite(Zte).astype(np.float32)
    Ztr = fill.causal_ffill(np.nan_to_num(Ztr), Mn_tr, init)
    Zte = fill.causal_ffill(np.nan_to_num(Zte), Mn_te, init)
    Zfit, Zval = train_val_split(Ztr, 0.2, window)
    Mn_fit, Mn_val = train_val_split(Mn_tr, 0.2, window)
    return dict(keep=keep, Zfit=Zfit, Zval=Zval, Mn_fit=Mn_fit, Mn_val=Mn_val, Zte=Zte, Mn_te=Mn_te, init=init,
                n_channels=len(keep), n_dropped=int((~keep).sum()))


def mask_sha(M):
    """Exact hash of a binary mask (used to verify that test masks are identical across models, schemes and flags)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(M) > 0.5, dtype=np.uint8).tobytes()).hexdigest()[:20]


def window_ends(T, L, stride):
    return np.arange(L - 1, T, stride)


def score_series(err_fn, Zf, M, ends, L=L_DEFAULT, batch=256):
    """Window scores for every (rule, support) plus coverage per rule, windows built on the fly.
    Zf = filled values (series-level causal fill), M = TRUE mask. Score is assigned to the window's last timestep."""
    from .windows import window_scores
    out = {(r, s): [] for r in RULES for s in SUPPORTS}; cov = {r: [] for r in RULES}
    off = np.arange(L)
    for i in range(0, len(ends), batch):
        idx = ends[i:i + batch, None] - (L - 1) + off[None, :]
        x, m = Zf[idx].astype(np.float32), M[idx].astype(np.float32)
        err = err_fn(x, m)
        for r in RULES:
            cov[r].append(coverage(m, r))
            for s in SUPPORTS:
                out[(r, s)].append(window_scores(err, m if s == "observed" else np.ones_like(m), r))
    return {k: np.concatenate(v) for k, v in out.items()}, {r: np.concatenate(v) for r, v in cov.items()}


def calibration_masks(Z, Mn, seed):
    """Fixed label-free masks for the calibrator (same for every model/flag): alternating MCAR/block at 0-60%."""
    masks = []
    for j, rate in enumerate(CAL_RATES):
        rng = np.random.default_rng(seed + 7919 * (j + 1))
        m = np.ones(Z.shape, np.float32) if rate == 0 else (g.mcar if j % 2 else g.block)(Z.shape[0], Z.shape[1], rate, rng)
        masks.append(m * Mn)
    return masks


def evaluate_model(err_fn, prep, train_scheme, flag, model_name, machine, seed, y=None, L=L_DEFAULT,
                   scenarios=None, q=0.99, with_events=True, val_stride=1, cal_stride=10, batch=256):
    """All H2 scoring variants for ONE trained model.  Variants per scenario:
         window rule (primary window_mean / sensitivity last) x support (observed/all) x calibrated (raw/calibrated)
         x threshold mode (clean frozen / matched recalibrated).
       y=None (debug mode): no label is read; rows carry only score summaries (finite checks, ranges)."""
    Zval, Mn_val, Zte, Mn_te, init = prep["Zval"], prep["Mn_val"], prep["Zte"], prep["Mn_te"], prep["init"]
    gf = GapFactory(prep["Zfit"], calibrate="split")
    cal_seed = zlib.crc32(machine.encode())
    # ---- calibrators: normal VALIDATION windows under label-free calibration masks; one per (rule, support) ----
    pooled = {k: [] for k in ((r, s) for r in RULES for s in SUPPORTS)}; pooled_cov = {r: [] for r in RULES}
    for m in calibration_masks(Zval, Mn_val, cal_seed):
        sc, cv = score_series(err_fn, fill.causal_ffill(Zval, m, init), m, window_ends(len(Zval), L, cal_stride), L, batch)
        for k in pooled: pooled[k].append(sc[k])
        for r in RULES: pooled_cov[r].append(cv[r])
    cals = {(r, s): SupportCalibrator(5).fit(np.concatenate(pooled[(r, s)]), np.concatenate(pooled_cov[r]))
            for r in RULES for s in SUPPORTS}
    v_ends = window_ends(len(Zval), L, val_stride)
    scen = list(scenarios if scenarios is not None else TEST_GRID)
    if with_events and y is not None:
        scen += [(e, 0.0) for e in EVENT_SCENARIOS]
    t_ends = window_ends(len(Zte), L, 1)
    y_end = None if y is None else np.asarray(y)[t_ends]
    rows = []
    for mech, rate in scen:
        sid = scenario_seed(mech, rate, seed)
        Mte_syn = gf.make(mech, Zte, rate, np.random.default_rng(sid), labels=y)
        Mte = Mte_syn * Mn_te
        is_event = mech in EVENT_RATES
        # Event scenarios: the test mask is label-linked, so NOTHING derived from it (not even its realised missing rate) may reach a threshold.
        # Their "matched" threshold is therefore the clean (frozen) one: identical values, same grid shape. Other scenarios: matched validation mask
        # with the test scenario's mechanism and nominal rate (label-free).
        Mvm = Mn_val if is_event else gf.make(mech, Zval, rate, np.random.default_rng(sid + 1)) * Mn_val
        s_te, c_te = score_series(err_fn, fill.causal_ffill(Zte, Mte, init), Mte, t_ends, L, batch)
        s_vc, c_vc = score_series(err_fn, fill.causal_ffill(Zval, Mn_val, init), Mn_val, v_ends, L, batch)
        s_vm, c_vm = (s_vc, c_vc) if is_event else score_series(err_fn, fill.causal_ffill(Zval, Mvm, init), Mvm, v_ends, L, batch)
        base = dict(machine=machine, model=model_name, train_scheme=train_scheme, flag=flag, seed=seed, test_mech=mech,
                    rate=rate, relation=relation(train_scheme, mech), family=FAMILY[mech],
                    synthetic_missing=float(1 - Mte_syn.mean()), missing=float(1 - Mte.mean()),
                    test_mask_sha=mask_sha(Mte), val_mask_sha=mask_sha(Mvm),
                    n_scored=len(t_ends), n_channels=prep["n_channels"], n_channels_dropped=prep["n_dropped"],
                    prevalence=np.nan if y is None else mt.prevalence(y_end))
        for r in RULES:
            for s in SUPPORTS:
                cal = cals[(r, s)]
                variants = {False: (s_te[(r, s)], s_vc[(r, s)], s_vm[(r, s)]),
                            True: (cal.transform(s_te[(r, s)], c_te[r]), cal.transform(s_vc[(r, s)], c_vc[r]),
                                   cal.transform(s_vm[(r, s)], c_vm[r]))}
                for calibrated, (ste, svc, svm) in variants.items():
                    for mode, sv in (("clean", svc), ("matched", svm)):
                        thr = thresholds.quantile_threshold(sv, q)
                        row = dict(base, window_rule=r, support=s, calibrated=calibrated, thr_mode=mode, threshold=float(thr),
                                   score_min=float(ste.min()), score_max=float(ste.max()),
                                   finite=bool(np.isfinite(ste).all()))
                        if y is not None:
                            rec, dl = mt.event_recall_and_delay(y_end, ste, thr)
                            row.update(pr_auc=mt.pr_auc(y_end, ste), roc_auc=mt.roc_auc(y_end, ste),
                                       fa_per_1k=mt.false_alarms_per_1k(y_end, ste, thr), event_recall=rec, delay=dl)
                        rows.append(row)
    return rows
