"""Series-level training data for the four non-mixture schemes (numpy only; no torch).

For each epoch one mask is drawn over the WHOLE fit series with the same generators and the same label-free split calibration
as the test scenarios (GapFactory(calibrate="split"), intercepts solved on the fit series), then filled with the SAME causal
fill used at test time (fill.causal_ffill, training-mean start). Training windows are cut from the filled series, so a window's
fill history is the full series history; the model only ever receives the window's L steps.
Only fit rows are used. Validation and test rows are never touched.
"""
import hashlib
import zlib

import numpy as np

from .. import fill
from ..run import GapFactory

SCHEME_TO_MECH = {"mcar30": "mcar", "block30": "block", "mnar30": "mnar"}
SERIES_SCHEMES = ("clean",) + tuple(SCHEME_TO_MECH)
KNOWN_SCHEMES = SERIES_SCHEMES + ("mixture",)     # mixture is a recognised scheme whose series-level form is not implemented yet


def check_scheme(scheme):
    """Unknown name -> ValueError; recognised but not yet implemented (mixture) -> NotImplementedError."""
    if scheme not in KNOWN_SCHEMES:
        raise ValueError(f"unknown training scheme {scheme!r}; known: {KNOWN_SCHEMES}")
    if scheme not in SERIES_SCHEMES:
        raise NotImplementedError(f"scheme {scheme!r} is recognised but not implemented yet (awaits approval); available: {SERIES_SCHEMES}")
TRAIN_RATE = 0.30


def run_seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def mask_seed(machine, scheme, seed, epoch):
    """Independent of model and mask flag: LSTM-AE and SCCA-AD, flag actual and allobs, all see the same masks."""
    return run_seed("mask", machine, scheme, seed, epoch)


def hide_seed(machine, scheme, seed, epoch):
    return run_seed("hide", machine, scheme, seed, epoch)          # also independent of model and flag


def init_seed(machine, model_name, scheme, seed):
    return run_seed("init", machine, model_name, scheme, seed)     # independent of the flag: identical initial weights


def batch_seed(machine, model_name, scheme, seed, epoch):
    return run_seed("batch", machine, model_name, scheme, seed, epoch)   # window order; independent of the flag


def draw_series_mask(scheme, gf, Zfit, Mn_fit, rng):
    """TRUE mask over the fit series for one epoch: synthetic mask AND native mask (1 = observed)."""
    if scheme == "clean":
        return Mn_fit.astype(np.float32).copy()
    check_scheme(scheme)
    return gf.make(SCHEME_TO_MECH[scheme], Zfit, TRAIN_RATE, rng) * Mn_fit


def draw_extra_hiding(M, rate, rng):
    """u = 1 on a random `rate` share of OBSERVED entries (series level, once per epoch); 0 elsewhere."""
    return ((rng.random(M.shape) < rate) & (M > 0)).astype(np.float32)


def fill_inputs(Zfit, M_in, init):
    """The one fill used everywhere: causal last-observed value, training-mean start (same function as test time)."""
    return fill.causal_ffill(Zfit, M_in, init)


def prepare_epoch(prep, scheme, gf, machine, seed, epoch, hide_rate=0.0, gamma=1.0):
    """Arrays for one epoch (all (T_fit, D)):
       m_true : the training mask (used for the loss weights; native NaN entries are 0)
       m_in   : mask the model sees = m_true minus extra-hidden entries (SCCA-AD only; hide_rate = 0 for LSTM-AE)
       x_in   : value input = causal fill under m_in
       target : the true fit values; weight : m_true * (1 + gamma * u)."""
    Z, Mn, init = prep["Zfit"], prep["Mn_fit"], prep["init"]
    m_true = draw_series_mask(scheme, gf, Z, Mn, np.random.default_rng(mask_seed(machine, scheme, seed, epoch)))
    u = draw_extra_hiding(m_true, hide_rate, np.random.default_rng(hide_seed(machine, scheme, seed, epoch))) if hide_rate > 0 \
        else np.zeros_like(m_true)
    m_in = m_true * (1.0 - u)
    return dict(m_true=m_true, m_in=m_in, x_in=fill_inputs(Z, m_in, init), target=Z, weight=m_true * (1.0 + gamma * u), u=u)


def make_gap_factory(prep):
    return GapFactory(prep["Zfit"], calibrate="split")


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]
