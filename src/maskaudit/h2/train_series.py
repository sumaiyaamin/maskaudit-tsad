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
KNOWN_SCHEMES = SERIES_SCHEMES + ("mixture",)     # mixture: per-pass tiled masks (prepare_epoch_mixture)
MIX_MECHS = ("mcar", "block", "mnar")
MIX_MAX_RATE = 0.5
TRAIN_RATE = 0.30                                 # series-level mcar30 / block30 / mnar30


def check_scheme(scheme):
    """Unknown name -> ValueError."""
    if scheme not in KNOWN_SCHEMES:
        raise ValueError(f"unknown training scheme {scheme!r}; known: {KNOWN_SCHEMES}")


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
    if scheme == "mixture":
        raise ValueError("mixture has no single series mask; it is drawn per pass by prepare_epoch_mixture")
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


# ----------------------------------------------------------------------------------------------------------------------
# Mixture scheme (approved specification). Per pass: tile the fit series into non-overlapping L-step tiles with a pass offset;
# every tile (full, head or tail) independently draws mechanism ~ uniform{mcar, block, mnar} and rate ~ U(0, 0.5); the tile masks are
# concatenated into ONE series mask, filled with the same causal fill as test time; only FULL tiles are scored/trained on.
# ----------------------------------------------------------------------------------------------------------------------
from scipy.special import expit as _sigmoid  # noqa: E402
from ..gaps import generators as _g  # noqa: E402


def pass_seed(machine, seed, epoch, k):
    """Independent of model and flag; distinct for every machine/seed/epoch/pass."""
    return run_seed("pass", machine, "mixture", seed, epoch, k)


def pass_hide_seed(machine, seed, epoch, k):
    return run_seed("pass-hide", machine, "mixture", seed, epoch, k)


def fit_mnar_fast(Z, rate, beta=2.0):
    """Vectorised over channels; the same bisection (80 steps on [-40, 40]) as gaps.generators.fit_mnar, so alphas agree to float
    precision. Needed because mixture solves the intercepts for every MNAR tile of every pass."""
    D = Z.shape[1]; score = beta * Z
    lo, hi = np.full(D, -40.0), np.full(D, 40.0)
    for _ in range(80):
        mid = (lo + hi) / 2
        low = _sigmoid(mid[None, :] + score).mean(axis=0) < rate
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return {"alphas": (lo + hi) / 2, "beta": beta}


def tile_layout(T, offset, L):
    """[(start, end, kind)] with kind head (rows before the first full tile), full (exactly L rows) or tail (leftover rows)."""
    tiles = []
    if offset > 0:
        tiles.append((0, min(offset, T), "head"))
    s = offset
    while s + L <= T:
        tiles.append((s, s + L, "full")); s += L
    if s < T:
        tiles.append((s, T, "tail"))
    return tiles


def _tile_mask(mech, Zt, rate, rng):
    n, D = Zt.shape
    if mech == "mcar":
        return _g.mcar(n, D, rate, rng)
    if mech == "block":
        return _g.block(n, D, rate, rng, 10)                         # fresh chain, stationary start (state ~ Bernoulli(rate))
    return _g.apply_mnar(Zt, fit_mnar_fast(Zt, rate, 2.0), rng)      # intercepts solved on THIS tile's rows (fit values only)


def draw_mixture_mask(Zfit, Mn_fit, rng, offset, L):
    """One pass: returns (true mask over the whole fit series, specs). Every tile, including partial head/tail tiles, draws its
    own mechanism and rate; the rate is the target probability (a very short tile need not realise it)."""
    T, D = Zfit.shape
    tiles = tile_layout(T, offset, L)
    mech_idx = rng.integers(len(MIX_MECHS), size=len(tiles)); rates = rng.uniform(0.0, MIX_MAX_RATE, size=len(tiles))
    M = np.empty((T, D), np.float32); specs = []
    for (a, b, kind), mi, r in zip(tiles, mech_idx, rates):
        M[a:b] = _tile_mask(MIX_MECHS[mi], Zfit[a:b], float(r), rng)
        specs.append(dict(start=a, end=b, kind=kind, mech=MIX_MECHS[mi], rate=float(r)))
    return M * Mn_fit, specs


def prepare_epoch_mixture(prep, machine, seed, epoch, L=100, stride=10, hide_rate=0.0, gamma=1.0):
    """All scored windows of one epoch: L // stride independent passes (offsets 0, stride, 2 stride, ...). Each pass draws its own
    series mask (and extra hiding) and runs its own causal fill; nothing is shared between passes. Only full tiles are returned.
    Returns arrays (N, L, D): x_in, m_in, target, weight, u, plus per-window pass/start and a digest of all masks."""
    if L % stride:
        raise ValueError("stride must divide the window length so that the passes cover every stride-sized window start once")
    Z, Mn, init = prep["Zfit"], prep["Mn_fit"], prep["init"]
    off = np.arange(L)
    out = {k: [] for k in ("x_in", "m_in", "target", "weight", "u")}; starts, passes, digs, all_specs = [], [], [], []
    for k, offset in enumerate(range(0, L, stride)):
        M, specs = draw_mixture_mask(Z, Mn, np.random.default_rng(pass_seed(machine, seed, epoch, k)), offset, L)
        u = draw_extra_hiding(M, hide_rate, np.random.default_rng(pass_hide_seed(machine, seed, epoch, k))) if hide_rate > 0 \
            else np.zeros_like(M)
        m_in = M * (1.0 - u)
        x_in = fill_inputs(Z, m_in, init)
        w = M * (1.0 + gamma * u)
        full = [sp for sp in specs if sp["kind"] == "full"]
        ends = np.array([sp["end"] - 1 for sp in full], dtype=int)
        idx = ends[:, None] - (L - 1) + off[None, :]
        for name, arr in (("x_in", x_in), ("m_in", m_in), ("target", Z), ("weight", w), ("u", u)):
            out[name].append(arr[idx].astype(np.float32))
        starts += [sp["start"] for sp in full]; passes += [k] * len(full); digs.append(digest(M, u)); all_specs.append(specs)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res.update(starts=np.array(starts), passes=np.array(passes), digest=digest(np.array([int(d, 16) % (2**31) for d in digs])),
               specs=all_specs)
    return res
